"""Tests of summarize_qwen4_replicates.py on synthetic run trees."""
import contextlib
import csv
import io
import json
import pathlib
import sys
import tempfile
from unittest import mock

sys.dont_write_bytecode = True
EVAL_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_DIR))

import summarize_qwen4_replicates as qr  # noqa: E402
from newtasks_bed import BED_SEEDS  # noqa: E402

SEEDS = list(BED_SEEDS)
STAY = qr.STAY_TASKS
R1_C = "a" * 40
C = "b" * 40
EX_A = [("p1", "Action: [0.1, 0.2, 0.3, 1.0]"), ("p2", "Action: [0.0, 0.0, 0.0, -1.0]")]
EX_B = [("p1", "Action: [0.4, 0.5, 0.6, -1.0]"), ("p2", "Action: [0.0, 0.0, 0.0, -1.0]")]


def base_outcomes(k=4):
    return {t: {s: i < k for i, s in enumerate(SEEDS)} for t in STAY}


def write_arm(root, outcomes, sha, commit, steps_by_pair=None, skip=None, inv_by_pair=None):
    for t in STAY:
        d = pathlib.Path(root) / "facts" / f"llf-metaworld-{t}-v2"
        d.mkdir(parents=True, exist_ok=True)
        for i, s in enumerate(SEEDS, 1):
            if skip == (t, s):
                continue
            r = d / f"run_{i:02d}"
            r.mkdir(parents=True, exist_ok=True)
            ex = (steps_by_pair or {}).get((t, s), EX_A)
            (r / "summary.json").write_text(json.dumps({
                "seed": s,
                "success": outcomes[t][s],
                "finished_normally": True,
                "steps": len(ex),
                "invalid_replies": (inv_by_pair or {}).get((t, s), 0),
            }), encoding="utf-8")
            (r / "meta.json").write_text(json.dumps({
                "feedback_program_sha": sha,
                "code_commit": commit,
            }), encoding="utf-8")
            rows = [{"t": 0, "prompt": None, "raw_reply": None}]
            rows += [{"t": idx, "prompt": p, "raw_reply": a} for idx, (p, a) in enumerate(ex, 1)]
            (r / "steps.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")


def make_tree(tmp, overrides=None, kw=None):
    for arm_name, suf, sha in qr.ARMS:
        for rep in qr.REPS:
            o = dict(base_outcomes(4))
            if overrides and (arm_name, rep) in overrides:
                o.update(overrides[(arm_name, rep)])
            commit = R1_C if rep == 1 else C
            extra = dict((kw or {}).get((arm_name, rep), {}))
            write_arm(qr.root_for(pathlib.Path(tmp), suf, rep), o, extra.pop("sha", sha), extra.pop("commit", commit), **extra)


def run_cli(tmp, out=None):
    argv = ["summarize_qwen4_replicates.py", "--runs", str(tmp), "--expect-r1-commit", R1_C, "--expect-commit", C]
    if out is not None:
        argv += ["--out", str(out)]
    buf, err, code = io.StringIO(), io.StringIO(), 0
    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        try:
            qr.main()
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
    return code, buf.getvalue() + err.getvalue()


def test_established_q1_and_same_text_reply_first():
    ov = {}
    for rep in qr.REPS:
        g1 = base_outcomes(12)
        g3 = base_outcomes(12)
        ov[("Gen-1", rep)] = g1
        ov[("Gen-3", rep)] = g3
    kw = {("Gen-3", 2): {"steps_by_pair": {("reach-wall", SEEDS[0]): EX_B}}}
    with tempfile.TemporaryDirectory() as tmp:
        make_tree(tmp, overrides=ov, kw=kw)
        out = pathlib.Path(tmp) / "out"
        code, txt = run_cli(tmp, out=out)
        assert code == 0, txt
        sj = json.loads((out / "qwen4_replicates_summary.json").read_text(encoding="utf-8"))
        assert sj["outcome"] == "complete"
        assert sj["same_text_pairs_with_prompt_first"] == 0
        assert sj["q1_gen1_vs_gen0"]["reading"].startswith("established:")
        assert sj["q2_gen3_vs_gen1"]["reading"].startswith("floor rule:")
        assert sj["within_arm_same_text_reply_first"]["Gen-3"]["reply_first_counts"] == [1, 0, 1]
        for fname in qr.OUT_FILES:
            assert (out / fname).exists()


def test_same_text_prompt_defect_fails():
    bad_ex = [("DIFF_PROMPT", "Action: [0.1, 0.2, 0.3, 1.0]")]
    with tempfile.TemporaryDirectory() as tmp:
        make_tree(tmp, kw={("Gen-3", 1): {"steps_by_pair": {("reach-wall", SEEDS[0]): bad_ex}}})
        out = pathlib.Path(tmp) / "out"
        code, _ = run_cli(tmp, out=out)
        assert code == 1
        sj = json.loads((out / "qwen4_replicates_summary.json").read_text(encoding="utf-8"))
        assert sj["outcome"] == "not made"
        assert sj["same_text_pairs_with_prompt_first"] > 0


def test_incomplete_fails():
    with tempfile.TemporaryDirectory() as tmp:
        make_tree(tmp, kw={("Gen-0", 3): {"skip": (STAY[0], SEEDS[0])}})
        out = pathlib.Path(tmp) / "out"
        code, _ = run_cli(tmp, out=out)
        assert code == 1


def main():
    tests = [test_established_q1_and_same_text_reply_first, test_same_text_prompt_defect_fails, test_incomplete_fails]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"0 failed of {len(tests)}")


if __name__ == "__main__":
    main()
