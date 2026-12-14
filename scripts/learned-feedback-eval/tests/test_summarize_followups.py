"""Tests of summarize_followups.py on synthetic run trees."""
import contextlib
import csv
import io
import json
import pathlib
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
EVAL_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_DIR))

import summarize_followups as sf  # noqa: E402
from newtasks_bed import BED_SEEDS  # noqa: E402
from summarize_gen2 import SHA  # noqa: E402

COMMIT = "e" * 40


def make_arm(root, level, tasks, seeds, sha, commit, style, succ_fn, with_success=True,
             reply="[0.1, 0.6, 0.2, 0.0]", prompt_prefix="P"):
    for ti, t in enumerate(tasks):
        for si, sd in enumerate(seeds, 1):
            d = pathlib.Path(root) / level / f"llf-metaworld-{t}-v2" / f"run_{si:02d}"
            d.mkdir(parents=True, exist_ok=True)
            s = dict(run=si, seed=sd, steps=2, invalid_replies=0, finished_normally=True,
                     prompt_tokens=100, completion_tokens=20, wall_s=1.0)
            if with_success:
                s["success"] = bool(succ_fn(t, ti, sd, si))
            (d / "summary.json").write_text(json.dumps(s), encoding="utf-8")
            (d / "meta.json").write_text(json.dumps(dict(
                env=f"llf-metaworld-{t}-v2", seed=sd, feedback_program_sha=sha, code_commit=commit,
                eval_style=style, feedback_level=level, vllm_version="0.34.0",
                template_kwargs={"enable_thinking": False},
            )), encoding="utf-8")
            rows = [
                {"t": 0, "prompt": None, "raw_reply": None},
                {"t": 1, "prompt": f"{prompt_prefix}:{t}:{sd}:1", "raw_reply": reply},
                {"t": 2, "prompt": f"{prompt_prefix}:{t}:{sd}:2", "raw_reply": reply},
            ]
            (d / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def build_all(tmp, with_success=True, fc_succ_g4=None, fc_succ_g1=None, fc_g4_reply="[0.1, 0.6, 0.2, 0.0]",
              fc_g4_prompt="P"):
    runs = pathlib.Path(tmp) / "runs_followups"
    distill = pathlib.Path(tmp) / "runs_distill_matched"
    facts = pathlib.Path(tmp) / "runs_newtasks"
    sft = pathlib.Path(tmp) / "ckpt"

    make_arm(facts / "qwen3.8-27b-gen1", "facts", sf.STAY_TASKS, BED_SEEDS, SHA["Gen-1"], "0" * 40, "team",
             lambda t, ti, sd, si: si <= 12, with_success=with_success)

    for tag in ("gemma-4-e4b", "qwen3.5-9b"):
        make_arm(distill / f"{tag}-m32-stay27", "none", sf.STAY_TASKS, BED_SEEDS, None, "1" * 40, "multiturn_sft",
                 lambda t, ti, sd, si: si <= 14, with_success=with_success)
        make_arm(distill / f"{tag}-none-stay27", "none", sf.STAY_TASKS, BED_SEEDS, None, "1" * 40, "team",
                 lambda t, ti, sd, si: si <= 5, with_success=with_success)
        make_arm(facts / f"{tag}-gen1", "facts", sf.STAY_TASKS, BED_SEEDS, SHA["Gen-1"], "2" * 40, "team",
                 lambda t, ti, sd, si: si <= 8, with_success=with_success)

        make_arm(runs / f"{tag}-m32-gen1facts", "facts", sf.STAY_TASKS, BED_SEEDS, SHA["Gen-1"], COMMIT, "multiturn_sft",
                 lambda t, ti, sd, si: si <= 14, with_success=with_success)
        make_arm(runs / f"{tag}-t27b-stay27", "none", sf.STAY_TASKS, BED_SEEDS, None, COMMIT, "multiturn_sft",
                 lambda t, ti, sd, si: si <= 10 if ti < 10 else si <= 14, with_success=with_success)

        g1_fn = fc_succ_g1 or (lambda t, ti, sd, si: si <= 5)
        g4_fn = fc_succ_g4 or (lambda t, ti, sd, si: (si <= 15 if t in sf.GEN4_CHANGED[tag] else si <= 5))
        make_arm(runs / f"{tag}-gen1-fresh", "facts", sf.STAY_TASKS, sf.FRESH_SEEDS, SHA["Gen-1"], COMMIT, "team",
                 g1_fn, with_success=with_success)
        make_arm(runs / f"{tag}-gen4-fresh", "facts", sf.STAY_TASKS, sf.FRESH_SEEDS, sf.GEN4_SHA[tag], COMMIT, "team",
                 g4_fn, with_success=with_success, reply=fc_g4_reply, prompt_prefix=fc_g4_prompt)

        sd_dir = sft / f"{tag}-teacher27b-lora"
        sd_dir.mkdir(parents=True, exist_ok=True)
        (sd_dir / "sft_info.json").write_text(json.dumps({"eval_loss_before": 0.6, "eval_loss_after": 0.05}),
                                              encoding="utf-8")
    return runs, distill, facts, sft


def run_cli(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = sf.main(args)
    return rc, buf.getvalue()


class SummarizeFollowupsTest(unittest.TestCase):
    def test_constants_and_same_text_counts(self):
        self.assertEqual(len(sf.STAY_TASKS), 27)
        self.assertEqual(len(sf.FRESH_SEEDS), 20)
        self.assertEqual(len(sf.GEN4_SAME_TEXT["gemma-4-e4b"]), 21)
        self.assertEqual(len(sf.GEN4_SAME_TEXT["qwen3.5-9b"]), 14)

    def test_precheck_needs_no_success_and_rejects_defects(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs, distill, facts, sft = build_all(tmp, with_success=False)
            base_args = [
                "--runs", str(runs), "--distill-runs", str(distill), "--facts-runs", str(facts),
                "--sft-info-dir", str(sft), "--expect-commit", COMMIT, "--precheck",
            ]
            rc, out = run_cli(base_args)
            self.assertEqual(rc, 0, out)
            self.assertIn("pre-read check passed", out)
            self.assertNotIn("established", out)

            # Inject <think> tag in one reply -> refused
            sp = runs / "gemma-4-e4b-gen4-fresh" / "facts" / "llf-metaworld-reach-wall-v2" / "run_01" / "steps.jsonl"
            orig = sp.read_text(encoding="utf-8")
            sp.write_text(orig.replace("[0.1, 0.6, 0.2, 0.0]", "<think>x</think>[0.1, 0.6, 0.2, 0.0]"),
                          encoding="utf-8")
            rc2, out2 = run_cli(base_args)
            self.assertEqual(rc2, 1)
            self.assertIn("<think>", out2)
            sp.write_text(orig, encoding="utf-8")

            # Inject non-decreasing val loss -> refused
            ip = sft / "qwen3.5-9b-teacher27b-lora" / "sft_info.json"
            ip.write_text(json.dumps({"eval_loss_before": 0.4, "eval_loss_after": 0.5}), encoding="utf-8")
            rc3, out3 = run_cli(base_args)
            self.assertEqual(rc3, 1)
            self.assertIn("validation loss", out3)

    def test_full_analysis_and_fc_repeatability_and_holm_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Make gemma same-text fail >2% repeatability while qwen stays repeatable and established;
            # m=2 Holm family must still be retained for qwen.
            def g4_succ(t, ti, sd, si):
                if t == "reach-wall":  # same-text for both models, make gemma/qwen differ? wait: separate per model below
                    return si <= 5
                return si <= 15 if t in sf.GEN4_CHANGED["qwen3.5-9b"] else si <= 5

            runs, distill, facts, sft = build_all(tmp, fc_succ_g4=g4_succ)
            # Flip 10 of 20 reach-wall episodes in gemma gen4-fresh -> 10/420 = 2.38% > 2%
            for si in range(1, 11):
                p = runs / "gemma-4-e4b-gen4-fresh" / "facts" / "llf-metaworld-reach-wall-v2" / f"run_{si:02d}" / "summary.json"
                d = json.loads(p.read_text(encoding="utf-8"))
                d["success"] = not d["success"]
                p.write_text(json.dumps(d), encoding="utf-8")

            out_dir = pathlib.Path(tmp) / "out"
            rc, out = run_cli([
                "--runs", str(runs), "--distill-runs", str(distill), "--facts-runs", str(facts),
                "--sft-info-dir", str(sft), "--expect-commit", COMMIT, "--out", str(out_dir),
            ])
            self.assertEqual(rc, 0, out)
            summary = json.loads((out_dir / "followups_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["models"]["gemma-4-e4b"]["fc"]["reading"].startswith("no reading: same-text pairs not repeatable"), True)
            self.assertEqual(summary["models"]["qwen3.5-9b"]["fc"]["reading"].startswith("established:"), True)

            with (out_dir / "followups_tests.csv").open(encoding="utf-8") as f:
                trows = list(csv.DictReader(f))
            fc_qwen = [r for r in trows if r["model"] == "Qwen3.5-9B" and r["comparison"] == "fc"][0]
            self.assertEqual(fc_qwen["family_size"], "2")  # m=2 Holm retained
            self.assertEqual(fc_qwen["p_t1"], "")
            self.assertTrue((out_dir / "followups_fc_plan_groups.csv").is_file())


if __name__ == "__main__":
    unittest.main()
