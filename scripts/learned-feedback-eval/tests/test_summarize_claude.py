"""Tests of summarize_claude.py on small synthetic run trees (no cluster, no network)."""
import contextlib
import csv
import io
import json
import pathlib
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
EVAL_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_DIR))

import summarize_claude as sc  # noqa: E402
from newtasks_bed import BED_SEEDS  # noqa: E402
from summarize_gen2 import SHA  # noqa: E402

COMMIT = "a" * 40
SETTINGS = dict(model="claude-opus-5-5", effort="medium", thinking="adaptive", max_tokens=8192,
                sampling_parameters="none", fallbacks="none", prompt_caching="ephemeral", sdk="anthropic 1.0.0",
                registered_evaluator_sha12="098bf0e319d6", wrapper_sha12="0123456789ab")


def build(root, n_seeds, success, with_success=True):
    """A complete tree for both arms; success(arm, task_index, seed_index) decides each episode."""
    for name, arm in sc.ARMS:
        for ti, task in enumerate(sc.STAY_TASKS):
            for k, seed in enumerate(BED_SEEDS[:n_seeds], 1):
                run = pathlib.Path(root) / f"{sc.TAG}-{arm}" / "facts" / f"llf-metaworld-{task}-v2" / f"run_{k:02d}"
                run.mkdir(parents=True)
                summary = dict(run=k, seed=seed, steps=2, invalid_replies=0, finished_normally=True)
                if with_success:
                    summary["success"] = bool(success(arm, ti, k))
                (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
                (run / "meta.json").write_text(json.dumps(dict(
                    env=f"llf-metaworld-{task}-v2", run=k, seed=seed,
                    feedback_program_sha=SHA[name], code_commit=COMMIT, backend="anthropic", model=sc.TAG,
                    feedback_level="facts", eval_style="team", instruction_source="program", max_steps=30,
                    history_len="all", claude=SETTINGS)), encoding="utf-8")
                (run / "cost.json").write_text(json.dumps(dict(
                    calls=2, cost_usd=0.01, fake=False, stop_reasons={"end_turn": 2}, input_tokens=10,
                    cache_creation_input_tokens=200, cache_read_input_tokens=900, output_tokens=40)), encoding="utf-8")
                (run / "steps.jsonl").write_text(
                    json.dumps(dict(t=0, raw_reply=None)) + "\n"
                    + "".join(json.dumps(dict(t=t, raw_reply="[0.1, 0.6, 0.2, 0.0]")) + "\n" for t in (1, 2)),
                    encoding="utf-8")
    ledger = pathlib.Path(root) / "ledger"
    ledger.mkdir()
    # Keep ledger total >= kept cost (2 * 27 * n_seeds * 0.01 = 10.80 for n_seeds=20) + 0.50 failed attempt
    kept_calls = 2 * len(sc.STAY_TASKS) * n_seeds * 2
    kept_cost = round(2 * len(sc.STAY_TASKS) * n_seeds * 0.01, 2)
    rows = [json.dumps(dict(cost_usd=round(kept_cost / kept_calls, 6), stop_reason="end_turn", fake=False))
            for _ in range(kept_calls)]
    rows.append(json.dumps(dict(cost_usd=0.5, stop_reason="end_turn", fake=False)))
    rows.append(json.dumps(dict(cost_usd=9.0, stop_reason="end_turn", fake=True)))
    (ledger / "node-1.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")


def run_main(root, *extra):
    argv = ["summarize_claude.py", "--runs", str(root), "--expect-commit", COMMIT, *extra]
    out = io.StringIO()
    code = 0
    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
        try:
            sc.main()
        except SystemExit as e:
            code = e.code
    return code, out.getvalue()


class FullRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        # Gen-1 solves every episode; Gen-0 solves the first seed of each task only
        build(cls.tmp, 20, lambda arm, ti, k: arm == "gen1" or k == 1)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def edit(self, arm, name, change):
        path = (pathlib.Path(self.tmp) / f"{sc.TAG}-{arm}" / "facts" / "llf-metaworld-sweep-v2" / "run_03" / name)
        original = path.read_text(encoding="utf-8")
        data = json.loads(original)
        change(data)
        path.write_text(json.dumps(data), encoding="utf-8")
        self.addCleanup(path.write_text, original, encoding="utf-8")

    def test_counts_tests_and_reading(self):
        code, out = run_main(self.tmp, "--seeds", "20")
        self.assertEqual(code, 0, out)
        self.assertIn("| **all** | 27 tasks | 27/540 | 540/540 | +513 | 513 | 0 |", out)
        self.assertIn("| push plan | sweep | 1/20 | 20/20 | +19 | 19 | 0 |", out)
        self.assertIn("T1 (task level, primary): sum of d_t +513, sign-flip p = 0.0000", out)
        self.assertIn("T2 (layout level): 20 layouts, sum of differences +513", out)
        self.assertIn("reading: **established: on these 27 tasks Gen-1 solved 540 of 540", out)
        self.assertIn("| Gen-0 | 540 | 1080 | 0 | 0.0000 | 1080 | 5400 | 108000 | 486000 | 21600 | 5.40 | end_turn 1080 |", out)
        self.assertIn("ledger: 2161 real calls, 11.30 USD in total (0.50 USD of it in episodes that failed", out)

    def test_mixed_20seed_csv_and_non_established_reading(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 10 tasks +1 (on k=1), 6 tasks -1 (on k=1), 11 tasks 0 -> sum_d = +4, T1 not significant
            def succ(arm, ti, k):
                if k != 1:
                    return False
                if ti < 10:
                    return arm == "gen1"
                if ti < 16:
                    return arm == "gen0"
                return False

            build(tmp, 20, succ)
            out_dir = pathlib.Path(tmp) / "out"
            code, out = run_main(tmp, "--seeds", "20", "--out", str(out_dir))
            self.assertEqual(code, 0, out)
            self.assertIn("T1 (task level, primary): sum of d_t +4, sign-flip p =", out)
            self.assertIn("T2 (layout level): 20 layouts, sum of differences +4, sign-flip p =", out)
            self.assertIn("T3 (McNemar): 540 pairs, 10 only Gen-1 solved, 6 only Gen-0 solved, p =", out)
            self.assertIn("| Plan group | Tasks |", out)
            tests_rows = list(csv.DictReader((out_dir / "claude_opus55_tests.csv").open(encoding="utf-8")))
            self.assertEqual(len(tests_rows), 1)
            self.assertEqual(tests_rows[0]["sum_d"], "4")
            self.assertEqual(tests_rows[0]["reading"], "no difference shown")
            usage_rows = list(csv.DictReader((out_dir / "claude_opus55_usage.csv").open(encoding="utf-8")))
            self.assertEqual(usage_rows[0]["cost_usd"], "5.40")
            per_task = list(csv.DictReader((out_dir / "claude_opus55_per_task.csv").open(encoding="utf-8")))
            self.assertEqual(len(per_task), 27)

    def test_precheck_prints_no_result(self):
        code, out = run_main(self.tmp, "--precheck")
        self.assertEqual(code, 0, out)
        self.assertIn("Checks before reading", out)
        for word in ("Gen-1 against Gen-0", "T1", "reading:", "540/540"):
            self.assertNotIn(word, out)

    def test_defects_stop_before_any_count(self):
        cases = [
            ("gen0", "meta.json", lambda m: m.update(code_commit="b" * 40), "code commit"),
            ("gen1", "meta.json", lambda m: m.update(feedback_program_sha=SHA["Gen-0"]), "program hash"),
            ("gen1", "meta.json", lambda m: m.update(backend="vllm"), "backend vllm"),
            ("gen0", "summary.json", lambda s: s.update(finished_normally=False), "not finished"),
            ("gen0", "summary.json", lambda s: s.update(seed=402), "seed 402"),
            ("gen1", "cost.json", lambda c: c.update(fake=True), "fake client"),
            ("gen1", "cost.json", lambda c: c.update(calls=1), "1 calls for 2 steps"),
            ("gen0", "meta.json", lambda m: m["claude"].update(effort="high"), "claude.effort"),
            ("gen0", "meta.json", lambda m: m.pop("claude"), "no request settings in meta.json"),
            ("gen0", "summary.json", lambda s: s.update(steps=0), "invalid steps"),
            ("gen0", "meta.json", lambda m: m.update(model="other"), "model other"),
        ]
        for arm, name, change, expected in cases:
            with self.subTest(expected):
                self.edit(arm, name, change)
                code, out = run_main(self.tmp, "--seeds", "20")
                self.doCleanups()
                self.assertEqual(code, 1)
                self.assertIn("PROBLEMS", out)
                self.assertIn(expected, out)
                self.assertNotIn("/540", out)
                self.assertNotIn("sign-flip", out)

        # Extra task folder and extra arm folder must also fail before any count
        extra_task = pathlib.Path(self.tmp) / f"{sc.TAG}-gen0" / "facts" / "llf-metaworld-extra-v2"
        extra_task.mkdir()
        try:
            code, out = run_main(self.tmp, "--seeds", "20")
            self.assertEqual(code, 1)
            self.assertIn("outside the STAY list", out)
        finally:
            shutil.rmtree(extra_task)

        extra_arm = pathlib.Path(self.tmp) / f"{sc.TAG}-gen2"
        extra_arm.mkdir()
        try:
            code, out = run_main(self.tmp, "--seeds", "20")
            self.assertEqual(code, 1)
            self.assertIn("unexpected folders", out)
        finally:
            shutil.rmtree(extra_arm)

    def test_twenty_seed_tree_is_refused_as_a_five_seed_run(self):
        code, out = run_main(self.tmp, "--seeds", "5")
        self.assertEqual(code, 1)
        self.assertIn("expected run_01..run_05", out)

    def test_commit_must_be_full(self):
        with mock.patch.object(sys, "argv", ["x", "--runs", self.tmp, "--expect-commit", "abc123"]):
            with self.assertRaises(SystemExit):
                sc.main()


class FiveSeedTest(unittest.TestCase):
    def test_fallback_is_descriptive_and_precheck_needs_no_success_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            build(tmp, 1, None, with_success=False)
            code, out = run_main(tmp, "--seeds", "1", "--precheck")
            self.assertEqual(code, 0, out)   # pilot precheck works with --seeds 1 and no success field
        with tempfile.TemporaryDirectory() as tmp:
            build(tmp, 5, lambda arm, ti, k: arm == "gen1" and ti % 2 == 0)
            code, out = run_main(tmp, "--seeds", "5", "--out", str(pathlib.Path(tmp) / "out"))
            self.assertEqual(code, 0, out)
            self.assertIn("| **all** | 27 tasks | 0/135 | 70/135 | +70 | 70 | 0 |", out)
            self.assertIn("descriptive only: 5 of the 20 registered seeds", out)
            for word in ("sign-flip", "McNemar", "established"):
                self.assertNotIn(word, out)
            with (pathlib.Path(tmp) / "out" / "claude_opus55_tests.csv").open(encoding="utf-8") as f:
                trow = list(csv.DictReader(f))[0]
            self.assertEqual(trow["reading"], "descriptive only")
            self.assertEqual((trow["p_t1"], trow["sum_layout_differences"], trow["p_t2"], trow["p_t3_mcnemar"]),
                             ("", "", "", ""))
            self.assertEqual((trow["only_gen1"], trow["only_gen0"]), ("70", "0"))
            code, out = run_main(tmp, "--seeds", "20")
            self.assertEqual(code, 1)        # a five-seed tree is not a finished registered run


if __name__ == "__main__":
    unittest.main()
