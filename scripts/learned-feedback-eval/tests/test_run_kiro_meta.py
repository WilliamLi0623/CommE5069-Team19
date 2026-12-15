"""Tests of run_kiro_meta.py and summarize_claude.py --amendment-commit (no network, no cluster)."""
import contextlib
import csv
import io
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
EVAL_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_DIR))

import run_kiro_meta as rk  # noqa: E402
import summarize_claude as sc  # noqa: E402
from newtasks_bed import BED_SEEDS  # noqa: E402
from summarize_gen2 import SHA  # noqa: E402

ORIG_COMMIT = "a" * 40
AMEND_COMMIT = "b" * 40

API_SETTINGS = dict(
    model="claude-opus-5-5", effort="medium", thinking="adaptive", max_tokens=8192,
    sampling_parameters="none", fallbacks="none", prompt_caching="ephemeral", sdk="anthropic 2.20.0",
    registered_evaluator_sha12="098bf0e319d6", wrapper_sha12="2589ba16aaf7",
)
KIRO_SETTINGS = dict(
    model="claude-opus-5-5", kiro_model="claude-opus-5.5", effort="medium",
    thinking="adaptive (alwaysOn via kiro-cli)", max_tokens=8192, sampling_parameters="none sent",
    fallbacks="none", prompt_caching="managed by kiro-cli", sdk="kiro-cli",
    registered_evaluator_sha12="098bf0e319d6", wrapper_sha12="fedcba987654",
    agent_config="llf-eval-opus55 (no tools, registered SYSTEM prompt)",
)


class KiroCallerTest(unittest.TestCase):
    def test_stdio_bridge_roundtrip_refusal_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Task instruction: x\n\nAction:"}]
            resp_lines = "\n".join([
                "KIRO_RESP " + json.dumps({"ok": True, "text": "[0.1, 0.2, 0.3, 0.0]", "stop_reason": "end_turn", "kiro_credits": 0.12, "session_id": "s1", "turn_ms": 1200}),
                "KIRO_RESP " + json.dumps({"ok": True, "text": "refused msg", "stop_reason": "refusal", "kiro_credits": 0.05, "session_id": "s2", "turn_ms": 900}),
                "KIRO_RESP " + json.dumps({"ok": False, "fatal": False, "error": "rate limited"}),
                "KIRO_RESP " + json.dumps({"ok": False, "fatal": True, "error": "credits exhausted"}),
            ]) + "\n"
            bin_io = io.StringIO(resp_lines)
            bout_io = io.StringIO()
            c = rk.StdioKiroCaller("claude-opus-5.5", "medium", tmp, False, bin_io, bout_io)
            c.episode_tag = "ep1"

            txt, ptok, ctok = c("kiro-cli://local", "claude-opus-5-5", msgs)
            self.assertEqual((txt, ptok, ctok), ("[0.1, 0.2, 0.3, 0.0]", 0, 0))
            req_line = bout_io.getvalue().splitlines()[0]
            self.assertTrue(req_line.startswith(rk.REQ_PREFIX))
            req = json.loads(req_line[len(rk.REQ_PREFIX):])
            self.assertEqual((req["model"], req["effort"], req["fake"]), ("claude-opus-5.5", "medium", False))

            txt2, _, _ = c("kiro-cli://local", "claude-opus-5-5", msgs)
            self.assertEqual(txt2, "")

            with self.assertRaises(rk.EpisodeFailed):
                c("kiro-cli://local", "claude-opus-5-5", msgs)

            with self.assertRaises(SystemExit) as e:
                c("kiro-cli://local", "claude-opus-5-5", msgs)
            self.assertEqual(e.exception.code, rk.EXIT_FATAL_API)

            rows = [json.loads(l) for l in c.ledger_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["backend"], "kiro-cli")
            self.assertAlmostEqual(rows[0]["kiro_credits"], 0.12)
            self.assertEqual(rows[0]["cost_usd"], 0.0)

    def test_wrap_run_episode_writes_kiro_cost_and_meta(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_io = io.StringIO("KIRO_RESP " + json.dumps({"ok": True, "text": "[0.0, 0.5, 0.1, 1.0]", "stop_reason": "end_turn", "kiro_credits": 0.25}) + "\n")
            bout_io = io.StringIO()
            c = rk.StdioKiroCaller("claude-opus-5.5", "medium", tmp, False, bin_io, bout_io)
            base = mock.Mock()

            def ok_inner(env, env_name, run_dir, seed, run_idx, args, prog, prog_path, prog_sha, level):
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "meta.json").write_text(json.dumps({"seed": seed}), encoding="utf-8")
                c("kiro-cli://local", "claude-opus-5-5", [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}])
                return 1.0, True, 1, 0, 0, 0.1

            base.run_episode = ok_inner
            wrapped = rk.wrap_run_episode(base, c, KIRO_SETTINGS)
            run_dir = pathlib.Path(tmp) / "ep"
            wrapped(None, "handle-pull", run_dir, 401, 1, mock.Mock(runs_root=tmp), None, None, "sha", "facts")
            cost = json.loads((run_dir / "cost.json").read_text(encoding="utf-8"))
            meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual((cost["backend"], cost["cost_usd"], cost["kiro_credits"]), ("kiro-cli", 0.0, 0.25))
            self.assertEqual((meta["backend"], meta["claude"]["kiro_model"]), ("kiro-cli", "claude-opus-5.5"))


class AmendedSummarizeTest(unittest.TestCase):
    def _build_mixed(self, tmp, with_success=True):
        ledger_rows = []
        for name, arm in sc.ARMS:
            for ti, task in enumerate(sc.STAY_TASKS):
                for k, seed in enumerate(BED_SEEDS, 1):
                    is_kiro = (arm == "gen0" and ti >= 25 and k > 10) or (arm == "gen1" and ti == 26 and k > 12)
                    bk = "kiro-cli" if is_kiro else "anthropic"
                    cm = AMEND_COMMIT if is_kiro else ORIG_COMMIT
                    cfg = KIRO_SETTINGS if is_kiro else API_SETTINGS
                    run = pathlib.Path(tmp) / f"{sc.TAG}-{arm}" / "facts" / f"llf-metaworld-{task}-v2" / f"run_{k:02d}"
                    run.mkdir(parents=True)
                    summary = dict(run=k, seed=seed, steps=2, invalid_replies=0, finished_normally=True)
                    if with_success:
                        summary["success"] = (arm == "gen1") or (k <= 5)
                    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
                    (run / "meta.json").write_text(json.dumps(dict(
                        env=f"llf-metaworld-{task}-v2", run=k, seed=seed,
                        feedback_program_sha=SHA[name], code_commit=cm, backend=bk, model=sc.TAG,
                        feedback_level="facts", eval_style="team", instruction_source="program", max_steps=30,
                        history_len="all", claude=cfg)), encoding="utf-8")
                    (run / "cost.json").write_text(json.dumps(dict(
                        backend=bk, calls=2, cost_usd=0.0 if is_kiro else 0.02,
                        kiro_credits=0.1 if is_kiro else 0.0,
                        stop_reasons={"end_turn": 2}, fake=False,
                        input_tokens=0 if is_kiro else 10, cache_creation_input_tokens=0 if is_kiro else 50,
                        cache_read_input_tokens=0 if is_kiro else 200, output_tokens=0 if is_kiro else 20)),
                        encoding="utf-8")
                    (run / "steps.jsonl").write_text(
                        json.dumps({"t": 0, "raw_reply": None}) + "\n"
                        + json.dumps({"t": 1, "raw_reply": "[0.1, 0.6, 0.2, 0.0]"}) + "\n"
                        + json.dumps({"t": 2, "raw_reply": "[0.1, 0.6, 0.2, 0.0]"}) + "\n",
                        encoding="utf-8")
                    for _ in range(2):
                        ledger_rows.append(json.dumps({
                            "backend": bk, "cost_usd": 0.0 if is_kiro else 0.01,
                            "kiro_credits": 0.05 if is_kiro else 0.0,
                            "stop_reason": "end_turn", "fake": False,
                        }))
        ld = pathlib.Path(tmp) / "ledger"
        ld.mkdir()
        (ld / "all.jsonl").write_text("\n".join(ledger_rows) + "\n", encoding="utf-8")

    def test_amended_precheck_and_sensitivity_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._build_mixed(tmp, with_success=False)
            argv = ["summarize_claude.py", "--runs", tmp, "--expect-commit", ORIG_COMMIT, "--precheck"]
            out = io.StringIO()
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
                with self.assertRaises(SystemExit) as e:
                    sc.main()
            self.assertEqual(e.exception.code, 1)  # refused without --amendment-commit

            argv_ok = ["summarize_claude.py", "--runs", tmp, "--expect-commit", ORIG_COMMIT,
                       "--amendment-commit", AMEND_COMMIT, "--precheck"]
            out2 = io.StringIO()
            with mock.patch.object(sys, "argv", argv_ok), contextlib.redirect_stdout(out2):
                sc.main()
            self.assertIn("backend `kiro-cli`", out2.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            self._build_mixed(tmp, with_success=True)
            out_dir = pathlib.Path(tmp) / "out"
            argv = ["summarize_claude.py", "--runs", tmp, "--expect-commit", ORIG_COMMIT,
                    "--amendment-commit", AMEND_COMMIT, "--seeds", "20", "--out", str(out_dir)]
            buf = io.StringIO()
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(buf):
                sc.main()
            txt = buf.getvalue()
            self.assertIn("Pure direct-API sensitivity checks", txt)
            self.assertIn("pure_api_tasks_25", txt)
            self.assertIn("matched_pure_api_pairs_520", txt)
            with (out_dir / "claude_opus55_sensitivity.csv").open(encoding="utf-8") as f:
                srows = list(csv.DictReader(f))
            self.assertEqual([r["subset"] for r in srows],
                             ["pure_api_tasks_25", "matched_pure_api_pairs_520", "mixed_backend_tasks_2"])


if __name__ == "__main__":
    unittest.main()
