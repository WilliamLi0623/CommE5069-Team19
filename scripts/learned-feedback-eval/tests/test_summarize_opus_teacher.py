"""Tests of summarize_opus_teacher.py on synthetic run trees."""
import contextlib
import csv
import io
import json
import pathlib
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
TEST_DIR = pathlib.Path(__file__).resolve().parent
EVAL_DIR = TEST_DIR.parent
sys.path.insert(0, str(TEST_DIR))
sys.path.insert(0, str(EVAL_DIR))

import summarize_opus_teacher as sot  # noqa: E402
from newtasks_bed import BED_SEEDS  # noqa: E402
from summarize_gen2 import SHA  # noqa: E402
from test_summarize_followups import make_arm  # noqa: E402

COMMIT = "a" * 40


def build_all(tmp, with_success=True):
    runs = pathlib.Path(tmp) / "runs_opus_teacher"
    distill = pathlib.Path(tmp) / "runs_distill_matched"
    followups = pathlib.Path(tmp) / "runs_followups"
    facts = pathlib.Path(tmp) / "runs_newtasks"
    api = pathlib.Path(tmp) / "runs_api"
    sft = pathlib.Path(tmp) / "ckpt"

    make_arm(facts / "qwen3.8-27b-gen1", "facts", sot.STAY_TASKS, BED_SEEDS, SHA["Gen-1"], "0" * 40, "team",
             lambda t, ti, sd, si: si <= 12, with_success=with_success)
    make_arm(api / "claude-opus-5-5-gen1", "facts", sot.STAY_TASKS, BED_SEEDS, SHA["Gen-1"], "0" * 40, "team",
             lambda t, ti, sd, si: si <= 18, with_success=with_success)
    make_arm(api / "claude-opus-5-5-gen0", "facts", sot.STAY_TASKS, BED_SEEDS, SHA["Gen-0"], "0" * 40, "team",
             lambda t, ti, sd, si: si <= 17, with_success=with_success)

    for tag in ("gemma-4-e4b", "qwen3.5-9b"):
        make_arm(distill / f"{tag}-m32-stay27", "none", sot.STAY_TASKS, BED_SEEDS, None, "1" * 40, "multiturn_sft",
                 lambda t, ti, sd, si: si <= 8, with_success=with_success)
        make_arm(followups / f"{tag}-t27b-stay27", "none", sot.STAY_TASKS, BED_SEEDS, None, "2" * 40, "multiturn_sft",
                 lambda t, ti, sd, si: si <= 6, with_success=with_success)
        make_arm(distill / f"{tag}-none-stay27", "none", sot.STAY_TASKS, BED_SEEDS, None, "1" * 40, "team",
                 lambda t, ti, sd, si: si <= 3, with_success=with_success)
        make_arm(facts / f"{tag}-gen1", "facts", sot.STAY_TASKS, BED_SEEDS, SHA["Gen-1"], "3" * 40, "team",
                 lambda t, ti, sd, si: si <= 8, with_success=with_success)
        make_arm(runs / f"{tag}-opus55-stay27", "none", sot.STAY_TASKS, BED_SEEDS, None, COMMIT, "multiturn_sft",
                 lambda t, ti, sd, si: si <= 15, with_success=with_success)

        sd_dir = sft / f"{tag}-opus55-lora"
        sd_dir.mkdir(parents=True, exist_ok=True)
        (sd_dir / "sft_info.json").write_text(json.dumps({"val_loss_before": 0.5, "val_loss_after": 0.06}),
                                              encoding="utf-8")
    return runs, distill, followups, facts, api, sft


def run_cli(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = sot.main(args)
    return rc, buf.getvalue()


def _set_vllm(root, ver):
    for mp in (root / "none").glob("*/run_*/meta.json"):
        m = json.loads(mp.read_text(encoding="utf-8"))
        m["vllm_version"] = ver
        mp.write_text(json.dumps(m), encoding="utf-8")


def build_large(tmp, with_success=True):
    runs = pathlib.Path(tmp) / "runs_opus_teacher"
    facts = pathlib.Path(tmp) / "runs_newtasks"
    api = pathlib.Path(tmp) / "runs_api"
    sft = pathlib.Path(tmp) / "ckpt"

    for tag in ("qwen3.8-27b", "qwen4-35b"):
        a_none = runs / f"{tag}-none-stay27"
        a_m32 = runs / f"{tag}-m32-stay27"
        a_op = runs / f"{tag}-opus55-stay27"
        make_arm(a_none, "none", sot.STAY_TASKS, BED_SEEDS, None, COMMIT, "team",
                 lambda t, ti, sd, si: si <= 4, with_success=with_success)
        make_arm(a_m32, "none", sot.STAY_TASKS, BED_SEEDS, None, COMMIT, "multiturn_sft",
                 lambda t, ti, sd, si: si <= 8, with_success=with_success)
        make_arm(a_op, "none", sot.STAY_TASKS, BED_SEEDS, None, COMMIT, "multiturn_sft",
                 lambda t, ti, sd, si: si <= 16, with_success=with_success)
        if tag == "qwen4-35b":
            for arm in (a_none, a_m32, a_op):
                _set_vllm(arm, "0.35.0rc1.dev290")
        for ck in (f"{tag}-m32-lora", f"{tag}-opus55-lora"):
            d = sft / ck
            d.mkdir(parents=True, exist_ok=True)
            (d / "sft_info.json").write_text(json.dumps({"val_loss_before": 0.4, "val_loss_after": 0.05}),
                                            encoding="utf-8")
    return runs, facts, api, sft


class SummarizeOpusTeacherTest(unittest.TestCase):
    def test_precheck_without_success_and_rejects_bad_sha_or_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs, distill, followups, facts, api, sft = build_all(tmp, with_success=False)
            base_args = [
                "--runs", str(runs), "--distill-runs", str(distill), "--followup-runs", str(followups),
                "--facts-runs", str(facts), "--api-runs", str(api),
                "--sft-info-dir", str(sft), "--expect-commit", COMMIT, "--precheck",
            ]
            rc, out = run_cli(base_args)
            self.assertEqual(rc, 0, out)
            self.assertIn("Opus-teacher pre-read check passed", out)
            self.assertNotIn("established", out)

            ip = sft / "gemma-4-e4b-opus55-lora" / "sft_info.json"
            ip.write_text(json.dumps({"val_loss_before": 0.3, "val_loss_after": 0.4}), encoding="utf-8")
            rc2, out2 = run_cli(base_args)
            self.assertEqual(rc2, 1)
            self.assertIn("validation loss", out2)

    def test_full_analysis_outputs_all_files_and_readings(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs, distill, followups, facts, api, sft = build_all(tmp, with_success=True)
            out_dir = pathlib.Path(tmp) / "out"
            rc, out = run_cli([
                "--runs", str(runs), "--distill-runs", str(distill), "--followup-runs", str(followups),
                "--facts-runs", str(facts), "--api-runs", str(api),
                "--sft-info-dir", str(sft), "--expect-commit", COMMIT, "--out", str(out_dir),
            ])
            self.assertEqual(rc, 0, out)
            for fn in sot.OUT_FILES:
                self.assertTrue((out_dir / fn).is_file(), fn)
            with (out_dir / "opus_teacher_tests.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 6)
            for r in rows:
                self.assertEqual(r["reading"].startswith("established:"), True)

    def test_large_family_precheck_and_full_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs, facts, api, sft = build_large(tmp, with_success=True)
            out_dir = pathlib.Path(tmp) / "out_large"
            rc_pre, out_pre = run_cli([
                "--family", "large", "--runs", str(runs), "--facts-runs", str(facts),
                "--api-runs", str(api), "--sft-info-dir", str(sft), "--expect-commit", COMMIT, "--precheck",
            ])
            self.assertEqual(rc_pre, 0, out_pre)
            rc, out = run_cli([
                "--family", "large", "--runs", str(runs), "--facts-runs", str(facts),
                "--api-runs", str(api), "--sft-info-dir", str(sft), "--expect-commit", COMMIT, "--out", str(out_dir),
            ])
            self.assertEqual(rc, 0, out)
            for fn in sot.LARGE_OUT_FILES:
                self.assertTrue((out_dir / fn).is_file(), fn)
            with (out_dir / "opus_teacher_large_tests.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4)
            for r in rows:
                self.assertTrue(r["reading"].startswith("established:"), r)


if __name__ == "__main__":
    unittest.main()
