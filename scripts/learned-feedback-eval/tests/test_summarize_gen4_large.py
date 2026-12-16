"""Tests of summarize_gen4_large.py on synthetic run trees."""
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

import summarize_gen4_large as sgl  # noqa: E402
from summarize_gen2 import SHA  # noqa: E402
from test_summarize_followups import make_arm  # noqa: E402

COMMIT = "b" * 40


def _set_vllm(root, ver):
    for mp in (root / "facts").glob("*/run_*/meta.json"):
        m = json.loads(mp.read_text(encoding="utf-8"))
        m["vllm_version"] = ver
        mp.write_text(json.dumps(m), encoding="utf-8")


def build_all(tmp, with_success=True):
    runs = pathlib.Path(tmp) / "runs_gen4_large"
    make_arm(
        runs / "qwen3.8-27b-gen1-fresh", "facts", sgl.STAY_TASKS, sgl.FRESH_SEEDS,
        SHA["Gen-1"], COMMIT, "team", lambda t, ti, sd, si: si <= 8, with_success=with_success,
    )
    make_arm(
        runs / "qwen3.8-27b-gen4-fresh", "facts", sgl.STAY_TASKS, sgl.FRESH_SEEDS,
        sgl.GEN4_SHA["qwen3.8-27b"], COMMIT, "team",
        lambda t, ti, sd, si: (si <= 15 if t in sgl.GEN4_CHANGED["qwen3.8-27b"] else si <= 8),
        with_success=with_success,
    )
    for rep in (1, 2, 3):
        g1 = runs / f"qwen4-35b-gen1-fresh-r{rep}"
        g4 = runs / f"qwen4-35b-gen4-fresh-r{rep}"
        make_arm(
            g1, "facts", sgl.STAY_TASKS, sgl.FRESH_SEEDS,
            SHA["Gen-1"], COMMIT, "team", lambda t, ti, sd, si: si <= 8, with_success=with_success,
        )
        _set_vllm(g1, "0.35.0rc1.dev290")
        make_arm(
            g4, "facts", sgl.STAY_TASKS, sgl.FRESH_SEEDS,
            sgl.GEN4_SHA["qwen4-35b"], COMMIT, "team",
            lambda t, ti, sd, si: (si <= 15 if t in sgl.GEN4_CHANGED["qwen4-35b"] else si <= 8),
            with_success=with_success,
        )
        _set_vllm(g4, "0.35.0rc1.dev290")
    return runs


def run_cli(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = sgl.main(args)
    return rc, buf.getvalue()


class SummarizeGen4LargeTest(unittest.TestCase):
    def test_precheck_without_success_and_commit_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = build_all(tmp, with_success=False)
            rc, out = run_cli(["--runs", str(runs), "--expect-commit", COMMIT, "--precheck"])
            self.assertEqual(rc, 0, out)
            self.assertIn("Gen-4 large-model pre-read check passed", out)
            self.assertNotIn("established", out)

            rc_bad, out_bad = run_cli(["--runs", str(runs), "--expect-commit", "c" * 40, "--precheck"])
            self.assertEqual(rc_bad, 1)
            self.assertIn("PROBLEMS", out_bad)

    def test_full_analysis_outputs_all_files_and_readings(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = build_all(tmp, with_success=True)
            out_dir = pathlib.Path(tmp) / "out"
            rc, out = run_cli(["--runs", str(runs), "--expect-commit", COMMIT, "--out", str(out_dir)])
            self.assertEqual(rc, 0, out)
            for fn in sgl.OUT_FILES:
                self.assertTrue((out_dir / fn).is_file(), fn)
            with (out_dir / "gen4_large_tests.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            for r in rows:
                self.assertTrue(r["reading"].startswith("established:"), r)


if __name__ == "__main__":
    unittest.main()
