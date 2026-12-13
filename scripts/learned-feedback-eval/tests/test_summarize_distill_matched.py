"""Tests of summarize_distill_matched.py on synthetic run trees."""
import contextlib
import io
import json
import pathlib
import sys
import tempfile
from unittest import mock

sys.dont_write_bytecode = True
EVAL_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_DIR))

import summarize_distill_matched as dm  # noqa: E402
from newtasks_bed import BED_SEEDS  # noqa: E402
from summarize_gen2 import DEV_SEEDS, SHA  # noqa: E402

C = "d" * 40


def write_tree(root, level, tasks, seeds, k_solved, sha, commit, eval_style, skip=None):
    for t in tasks:
        d = pathlib.Path(root) / level / f"llf-metaworld-{t}-v2"
        d.mkdir(parents=True, exist_ok=True)
        for i, s in enumerate(seeds, 1):
            if skip == (t, s):
                continue
            r = d / f"run_{i:02d}"
            r.mkdir(parents=True, exist_ok=True)
            (r / "summary.json").write_text(json.dumps({
                "seed": s,
                "success": i <= k_solved,
                "finished_normally": True,
                "steps": 5,
                "invalid_replies": 0,
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "wall_s": 1.5,
            }), encoding="utf-8")
            (r / "meta.json").write_text(json.dumps({
                "feedback_program_sha": sha,
                "code_commit": commit,
                "eval_style": eval_style,
            }), encoding="utf-8")
            rows = [{"t": 0, "prompt": None, "raw_reply": None},
                    {"t": 1, "prompt": "p", "raw_reply": "Action: [0.0, 0.0, 0.0, 1.0]"}]
            (r / "steps.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")


def make_env(tmp, skip_u8=None):
    runs = pathlib.Path(tmp) / "runs_dm"
    facts = pathlib.Path(tmp) / "runs_facts"
    for _, tag in dm.MODELS:
        write_tree(runs / f"{tag}-m32-stay27", "none", dm.STAY_TASKS, BED_SEEDS, 15, None, C, "multiturn_sft")
        write_tree(runs / f"{tag}-u8-stay27", "none", dm.STAY_TASKS, BED_SEEDS, 4, None, C, "multiturn_sft", skip=skip_u8)
        write_tree(runs / f"{tag}-none-stay27", "none", dm.STAY_TASKS, BED_SEEDS, 2, None, C, "team")
        write_tree(runs / f"{tag}-m32-orig8", "none", dm.ORIG8, DEV_SEEDS, 15, None, C, "multiturn_sft")

        write_tree(facts / f"{tag}-gen0", "facts", dm.STAY_TASKS, BED_SEEDS, 5, SHA["Gen-0"], C, "team")
        write_tree(facts / f"{tag}-gen1", "facts", dm.STAY_TASKS, BED_SEEDS, 6, SHA["Gen-1"], C, "team")
        write_tree(facts / f"{tag}-gen3", "facts", dm.STAY_TASKS, BED_SEEDS, 6, dm.GEN3_SHA, C, "team")
    return runs, facts


def run_cli(runs, facts, out=None):
    argv = [
        "summarize_distill_matched.py", "--runs", str(runs), "--facts-runs", str(facts),
        "--models", "gemma-4-e4b,qwen3.5-9b", "--expect-commit", C,
    ]
    if out is not None:
        argv += ["--out", str(out)]
    buf, err, code = io.StringIO(), io.StringIO(), 0
    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        try:
            dm.main()
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
    return code, buf.getvalue() + err.getvalue()


def test_complete_established_and_outputs():
    with tempfile.TemporaryDirectory() as tmp:
        runs, facts = make_env(tmp)
        out = pathlib.Path(tmp) / "out"
        code, txt = run_cli(runs, facts, out=out)
        assert code == 0, txt
        sj = json.loads((out / "distill_matched_summary.json").read_text(encoding="utf-8"))
        assert sj["outcome"] == "complete"
        for _, tag in dm.MODELS:
            m = sj["models"][tag]
            assert m["stay27_totals"]["m32"] == 27 * 15
            assert m["stay27_totals"]["u8"] == 27 * 4
            assert m["stay27_covered24"]["m32"] == 24 * 15
            assert m["orig8_m32_total"] == 8 * 15
            assert m["orig8_m32_seen2"] == 2 * 15
            assert m["orig8_m32_unseen6"] == 6 * 15
            assert m["dq1_m32_vs_u8"]["reading"].startswith("established:")
            assert m["dq2_m32_vs_gen1"]["reading"].startswith("established:")
        for fname in dm.OUT_FILES:
            assert (out / fname).exists()


def test_incomplete_fails():
    with tempfile.TemporaryDirectory() as tmp:
        runs, facts = make_env(tmp, skip_u8=(dm.STAY_TASKS[0], BED_SEEDS[0]))
        out = pathlib.Path(tmp) / "out"
        code, _ = run_cli(runs, facts, out=out)
        assert code == 1
        sj = json.loads((out / "distill_matched_summary.json").read_text(encoding="utf-8"))
        assert sj["outcome"] == "not made"


def main():
    tests = [test_complete_established_and_outputs, test_incomplete_fails]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"0 failed of {len(tests)}")


if __name__ == "__main__":
    main()
