"""Tests of summarize_newtasks_larger.py on synthetic run trees.

Run with pytest or: python tests/test_summarize_newtasks_larger.py
"""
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

import summarize_newtasks_larger as g  # noqa: E402
from newtasks_bed import BED_SEEDS  # noqa: E402

SEEDS = list(BED_SEEDS)
STAY = g.STAY_TASKS
COMMIT = "c" * 40
SAME_EX = [("p1", "Action: [0.1, 0.2, 0.3, 1.0]"), ("p2", "Action: [0.0, 0.0, 0.0, -1.0]")]


def base_outcomes(k=4):
    return {t: {s: i < k for i, s in enumerate(SEEDS)} for t in STAY}


def write_arm(root, runs, sha, steps=None, skip=None, commit=COMMIT, invalid=None, no_steps=()):
    for task, by_seed in runs.items():
        d = pathlib.Path(root) / "facts" / f"llf-metaworld-{task}-v2"
        d.mkdir(parents=True, exist_ok=True)
        for i, seed in enumerate(sorted(by_seed), 1):
            if skip == (task, seed):
                continue
            r = d / f"run_{i:02d}"
            r.mkdir(parents=True, exist_ok=True)
            ex = (steps or {}).get((task, seed), SAME_EX)
            n_steps = 1 if isinstance(ex, str) else len(ex)
            (r / "summary.json").write_text(json.dumps({
                "seed": seed,
                "success": by_seed[seed],
                "finished_normally": True,
                "steps": n_steps,
                "invalid_replies": (invalid or {}).get((task, seed), 0),
            }), encoding="utf-8")
            (r / "meta.json").write_text(json.dumps({
                "feedback_program_sha": sha,
                "code_commit": commit,
            }), encoding="utf-8")
            if (task, seed) in no_steps:
                continue
            rows = [{"t": 0, "prompt": None, "raw_reply": None}]
            if isinstance(ex, str):
                rows.append([ex])
            else:
                rows += [{"t": t, "prompt": p, "raw_reply": a} for t, (p, a) in enumerate(ex, 1)]
            (r / "steps.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")


def make_tree(tmp, outcomes_by_tag=None, arm_kw=None):
    default = {"gen0": base_outcomes(2), "gen1": base_outcomes(4), "gen3": base_outcomes(4)}
    shas = {"gen0": g.SHA["Gen-0"], "gen1": g.SHA["Gen-1"], "gen3": g.GEN3_SHA}
    for _, tag in g.MODELS:
        o = dict(default, **((outcomes_by_tag or {}).get(tag) or {}))
        for arm in ("gen0", "gen1", "gen3"):
            kw = dict(((arm_kw or {}).get((tag, arm))) or {})
            write_arm(pathlib.Path(tmp) / f"{tag}-{arm}", o[arm], kw.pop("sha", shas[arm]), **kw)


def run_cli(tmp, out=None, models="qwen3.8-27b,qwen4-35b", expect_commit=COMMIT, extra=()):
    argv = ["summarize_newtasks_larger.py", "--runs", str(tmp), "--models", models, "--expect-commit", expect_commit]
    if out is not None:
        argv += ["--out", str(out)]
    argv += list(extra)
    buf, err, code = io.StringIO(), io.StringIO(), 0
    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        try:
            g.main()
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
    return code, buf.getvalue() + err.getvalue()


def test_partition_and_cli_validation():
    assert len(STAY) == 27 and len(g.SAME_TEXT_TASKS) == 10 and len(g.POSITION_TASKS) == 17
    with tempfile.TemporaryDirectory() as tmp:
        make_tree(tmp)
        code, _ = run_cli(tmp, models="unknown")
        assert code != 0
        code, _ = run_cli(tmp, expect_commit="badsha")
        assert code != 0
        code, out = run_cli(tmp, extra=("--tasks", "reach-wall"))
        assert code != 0 and "STAY tasks" in out


def test_complete_balanced_and_outputs():
    # Balanced 6 nonzero tasks in Q1 and Q2 so p=1.0 -> "no difference shown"
    g0 = base_outcomes(4)
    g1 = base_outcomes(4)
    for t in g.POSITION_TASKS[:3]:
        g1[t] = {s: i < 6 for i, s in enumerate(SEEDS)}
    for t in g.POSITION_TASKS[3:6]:
        g1[t] = {s: i < 2 for i, s in enumerate(SEEDS)}
    g3 = dict(g1)
    for t in g.POSITION_TASKS[6:9]:
        g3[t] = {s: i < 6 for i, s in enumerate(SEEDS)}
    for t in g.POSITION_TASKS[9:12]:
        g3[t] = {s: i < 2 for i, s in enumerate(SEEDS)}
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outdir:
        make_tree(tmp, outcomes_by_tag={
            "qwen3.8-27b": {"gen0": g0, "gen1": g1, "gen3": g3},
            "qwen4-35b": {"gen0": g0, "gen1": g1, "gen3": g3},
        })
        code, out = run_cli(tmp, out=outdir)
        assert code == 0, out
        js = json.loads((pathlib.Path(outdir) / "newtasks_larger_summary.json").read_text(encoding="utf-8"))
        assert js["outcome"] == "complete" and js["same_text_pairs_with_prompt_first"] == 0
        for tag in ("qwen3.8-27b", "qwen4-35b"):
            assert js["models"][tag]["q1_gen1_vs_gen0"]["reading"] == "no difference shown"
            assert js["models"][tag]["q2_gen3_vs_gen1"]["reading"] == "no difference shown"
            assert js["models"][tag]["same_text_reply_first_pairs"] == 0
        with open(pathlib.Path(outdir) / "newtasks_larger_tests.csv", encoding="utf-8") as f:
            assert len(list(csv.DictReader(f))) == 4
        with open(pathlib.Path(outdir) / "newtasks_larger_replies.csv", encoding="utf-8") as f:
            assert len(list(csv.DictReader(f))) == 6


def test_established_holm_and_floor():
    g0 = base_outcomes(3)
    g1 = {t: {s: (i < 12 if t in g.POSITION_TASKS[:8] else i < 3) for i, s in enumerate(SEEDS)} for t in STAY}
    g3 = {t: {s: (i < 16 if t in g.POSITION_TASKS[8:16] else (i < 12 if t in g.POSITION_TASKS[:8] else i < 3))
              for i, s in enumerate(SEEDS)} for t in STAY}
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outdir:
        make_tree(tmp, outcomes_by_tag={
            "qwen3.8-27b": {"gen0": g0, "gen1": g1, "gen3": g3},
            "qwen4-35b": {"gen0": g0, "gen1": g0, "gen3": g0},
        })
        code, out = run_cli(tmp, out=outdir)
        assert code == 0, out
        js = json.loads((pathlib.Path(outdir) / "newtasks_larger_summary.json").read_text(encoding="utf-8"))
        q27 = js["models"]["qwen3.8-27b"]
        assert q27["q1_gen1_vs_gen0"]["reading"].startswith("established:")
        assert q27["q2_gen3_vs_gen1"]["reading"].startswith("established:")
        assert q27["q1_gen1_vs_gen0"]["p_t1_holm"] == min(1.0, 2 * q27["q1_gen1_vs_gen0"]["p_t1"])
        assert q27["q2_gen3_vs_gen1"]["p_t1_holm"] == min(1.0, 2 * q27["q2_gen3_vs_gen1"]["p_t1"])
        assert js["models"]["qwen4-35b"]["q2_gen3_vs_gen1"]["reading"].startswith("floor rule:")


def test_commit_check_all_three_arms_and_stale_cleanup():
    for arm in ("gen0", "gen1", "gen3"):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outdir:
            for fn in g.OUT_FILES:
                (pathlib.Path(outdir) / fn).write_text("stale", encoding="utf-8")
            make_tree(tmp, arm_kw={("qwen4-35b", arm): {"commit": "d" * 40}})
            code, out = run_cli(tmp, out=outdir)
            assert code == 1 and "Outcome: NOT MADE" in out
            js = json.loads((pathlib.Path(outdir) / "newtasks_larger_summary.json").read_text(encoding="utf-8"))
            assert js["outcome"] == "not made"
            for fn in g.OUT_FILES[1:]:
                assert not (pathlib.Path(outdir) / fn).exists()


def test_same_text_prompt_defect_vs_reply_first():
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outdir:
        make_tree(tmp, arm_kw={("qwen4-35b", "gen3"): {
            "steps": {("reach-wall", SEEDS[0]): [("changed_prompt", SAME_EX[0][1]), SAME_EX[1]]}
        }})
        code, out = run_cli(tmp, out=outdir)
        assert code == 1 and "**DEFECT**" in out
        js = json.loads((pathlib.Path(outdir) / "newtasks_larger_summary.json").read_text(encoding="utf-8"))
        assert js["outcome"] == "not made" and js["same_text_pairs_with_prompt_first"] == 1

    # Reply differs first is allowed and recorded in same_text_reply_first_pairs
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outdir:
        make_tree(tmp, arm_kw={("qwen4-35b", "gen3"): {
            "steps": {("reach-wall", SEEDS[0]): [(SAME_EX[0][0], "Action: [-0.2, 0, 0, 1]"), SAME_EX[1]]}
        }})
        code, out = run_cli(tmp, out=outdir)
        assert code == 0 and "**DEFECT**" not in out
        js = json.loads((pathlib.Path(outdir) / "newtasks_larger_summary.json").read_text(encoding="utf-8"))
        assert js["models"]["qwen4-35b"]["same_text_reply_first_pairs"] == 1
        assert js["models"]["qwen3.8-27b"]["same_text_reply_first_pairs"] == 0


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"ok   {fn.__name__}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
    print(f"{failed} failed of {len(tests)}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
