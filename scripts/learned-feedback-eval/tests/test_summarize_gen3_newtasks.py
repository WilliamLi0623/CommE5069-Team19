"""Tests of summarize_gen3_newtasks.py on synthetic run trees.

Run with pytest or: python tests/test_summarize_gen3_newtasks.py
Nothing is written outside temporary directories.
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

import summarize_gen3_newtasks as g  # noqa: E402
from newtasks_bed import BED_SEEDS  # noqa: E402

STAY_TASKS = g.STAY_TASKS

SEEDS = list(BED_SEEDS)
COMMIT = "a" * 40
SAME_EX = [("p1", "Action: [0.1, 0.2, 0.3, 1.0]"), ("p2", "Action: [0.0, 0.0, 0.0, -1.0]")]


def base_outcomes(solved_per_task=4):
    return {t: {s: i < solved_per_task for i, s in enumerate(SEEDS)} for t in STAY_TASKS}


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


def make_tree(tmp, g3_by_tag=None, g1_by_tag=None, with_gen3=True, qwen_kw=None, gemma_kw=None):
    g0 = base_outcomes(2)
    g1_default = base_outcomes(4)
    for _, tag in g.MODELS:
        g1 = (g1_by_tag or {}).get(tag, g1_default)
        write_arm(pathlib.Path(tmp) / f"{tag}-gen0", g0, g.SHA["Gen-0"])
        write_arm(pathlib.Path(tmp) / f"{tag}-gen1", g1, g.SHA["Gen-1"])
        if with_gen3:
            kw = dict((qwen_kw if tag == "qwen3.5-9b" else gemma_kw) or {})
            g3 = (g3_by_tag or {}).get(tag, g1)
            write_arm(pathlib.Path(tmp) / f"{tag}-gen3", g3, kw.pop("sha", g.GEN3_SHA), **kw)
    refs = {
        tag: {
            "Gen-0": sum(sum(g0[t].values()) for t in STAY_TASKS),
            "Gen-1": sum(sum(((g1_by_tag or {}).get(tag, g1_default))[t].values()) for t in STAY_TASKS),
        }
        for _, tag in g.MODELS
    }
    return refs


def run_cli(tmp, refs, out=None, models="qwen3.5-9b,gemma-4-e4b", extra=("--expect-commit", COMMIT)):
    argv = ["summarize_gen3_newtasks.py", "--runs", str(tmp)]
    if models is not None:
        argv += ["--models", models]
    if out is not None:
        argv += ["--out", str(out)]
    argv += list(extra)
    buf, err, code = io.StringIO(), io.StringIO(), 0
    with mock.patch.object(g, "REF_COUNTS", refs), mock.patch.object(sys, "argv", argv), \
            contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        try:
            g.main()
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
    return code, buf.getvalue() + err.getvalue()


def test_task_partition():
    assert len(STAY_TASKS) == 27
    assert len(g.SAME_TEXT_TASKS) == 10
    assert len(g.POSITION_TASKS) == 17
    assert set(g.SAME_TEXT_TASKS) | set(g.POSITION_TASKS) == set(STAY_TASKS)
    assert not (set(g.SAME_TEXT_TASKS) & set(g.POSITION_TASKS))


def test_references_only_pass_and_mismatch():
    with tempfile.TemporaryDirectory() as tmp:
        refs = make_tree(tmp, with_gen3=False)
        code, out = run_cli(tmp, refs, models=None, extra=("--references-only",))
        assert code == 0 and "References reproduced." in out
        bad_refs = {k: dict(v) for k, v in refs.items()}
        bad_refs["qwen3.5-9b"]["Gen-1"] += 1
        code, out = run_cli(tmp, bad_refs, models=None, extra=("--references-only",))
        assert code == 1 and "reference mismatch" in out


def test_cli_validation():
    with tempfile.TemporaryDirectory() as tmp:
        refs = make_tree(tmp)
        code, _ = run_cli(tmp, refs, models=None, extra=("--expect-commit", COMMIT))
        assert code != 0
        code, _ = run_cli(tmp, refs, extra=())
        assert code != 0
        code, _ = run_cli(tmp, refs, extra=("--expect-commit", "abc"))
        assert code != 0
        code, out = run_cli(tmp, refs, extra=("--expect-commit", COMMIT, "--tasks", "reach-wall+bin-picking"))
        assert code != 0 and "STAY tasks" in out


def test_equal_arms_no_difference_and_outputs():
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outdir:
        refs = make_tree(tmp)
        code, out = run_cli(tmp, refs, out=outdir)
        assert code == 0, out
        assert "Same-text tasks whose first difference is in the prompt: 0" in out
        js = json.loads((pathlib.Path(outdir) / "gen3_newtasks_summary.json").read_text(encoding="utf-8"))
        assert js["outcome"] == "complete"
        assert js["same_text_pairs_with_prompt_first"] == 0
        for tag in ("qwen3.5-9b", "gemma-4-e4b"):
            assert js["models"][tag]["reading"].startswith("floor rule: only 0 tasks have d_t != 0")
            assert js["models"][tag]["gen3"] == js["models"][tag]["gen1"] == 108
            assert js["models"][tag]["gen0"] == 54
        with open(pathlib.Path(outdir) / "gen3_newtasks_per_task.csv", encoding="utf-8") as f:
            assert len(list(csv.DictReader(f))) == 54
        with open(pathlib.Path(outdir) / "gen3_newtasks_episodes.csv", encoding="utf-8") as f:
            erows = list(csv.DictReader(f))
            assert len(erows) == 54
            assert all(int(r["identical"]) == 20 for r in erows)
        with open(pathlib.Path(outdir) / "gen3_newtasks_replies.csv", encoding="utf-8") as f:
            assert len(list(csv.DictReader(f))) == 6


def test_incomplete_wrong_hash_wrong_commit_and_stale_cleanup():
    cases = [
        ("incomplete", dict(skip=("push-back", SEEDS[0])), COMMIT),
        ("wrong_hash", dict(sha="deadbeef1234"), COMMIT),
        ("wrong_commit", {}, "b" * 40),
        ("missing_steps", dict(no_steps={("door-close", SEEDS[0])}), COMMIT),
        ("non_dict_steps", dict(steps={("door-close", SEEDS[0]): "badline"}), COMMIT),
        ("empty_prompts", dict(steps={("door-close", SEEDS[0]): []}), COMMIT),
    ]
    for name, qkw, expect_c in cases:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outdir:
            for fn in g.OUT_FILES:
                (pathlib.Path(outdir) / fn).write_text("stale", encoding="utf-8")
            refs = make_tree(tmp, qwen_kw=qkw)
            code, out = run_cli(tmp, refs, out=outdir, extra=("--expect-commit", expect_c))
            assert code == 1, (name, out)
            js = json.loads((pathlib.Path(outdir) / "gen3_newtasks_summary.json").read_text(encoding="utf-8"))
            assert js["outcome"] == "not made", name
            for fn in g.OUT_FILES[1:]:
                assert not (pathlib.Path(outdir) / fn).exists(), (name, fn)


def test_same_text_prompt_defect_vs_reply_first():
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outdir:
        qkw = dict(steps={("reach-wall", SEEDS[0]): [("changed_prompt", SAME_EX[0][1]), SAME_EX[1]]})
        refs = make_tree(tmp, qwen_kw=qkw)
        code, out = run_cli(tmp, refs, out=outdir)
        assert code == 1 and "**DEFECT**" in out
        js = json.loads((pathlib.Path(outdir) / "gen3_newtasks_summary.json").read_text(encoding="utf-8"))
        assert js["outcome"] == "not made" and js["same_text_pairs_with_prompt_first"] == 1
        assert js["models"]["qwen3.5-9b"]["p_t1"] is None

    # Reply differs first on a same-text task is allowed (run-to-run variation)
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outdir:
        qkw = dict(steps={("reach-wall", SEEDS[0]): [(SAME_EX[0][0], "Action: [-0.1, 0, 0, 1]"), SAME_EX[1]]})
        refs = make_tree(tmp, qwen_kw=qkw)
        code, out = run_cli(tmp, refs, out=outdir)
        assert code == 0 and "**DEFECT**" not in out
        with open(pathlib.Path(outdir) / "gen3_newtasks_episodes.csv", encoding="utf-8") as f:
            rw = [r for r in csv.DictReader(f) if r["model"] == "Qwen3.5-9B" and r["task"] == "reach-wall"][0]
            assert int(rw["reply_first"]) == 1 and int(rw["prompt_first"]) == 0


def test_reading_rules_and_holm():
    # Established more on Qwen, balanced nonzero >= 6 -> no difference shown on Gemma
    g1_q = base_outcomes(4)
    g3_q = {t: {s: (i < 12 if t in g.POSITION_TASKS[:8] else i < 4) for i, s in enumerate(SEEDS)} for t in STAY_TASKS}
    g3_g = base_outcomes(4)
    for t in g.POSITION_TASKS[:3]:
        g3_g[t] = {s: i < 6 for i, s in enumerate(SEEDS)}
    for t in g.POSITION_TASKS[3:6]:
        g3_g[t] = {s: i < 2 for i, s in enumerate(SEEDS)}
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outdir:
        refs = make_tree(tmp, g3_by_tag={"qwen3.5-9b": g3_q, "gemma-4-e4b": g3_g}, g1_by_tag={"qwen3.5-9b": g1_q})
        code, out = run_cli(tmp, refs, out=outdir)
        assert code == 0, out
        js = json.loads((pathlib.Path(outdir) / "gen3_newtasks_summary.json").read_text(encoding="utf-8"))
        q = js["models"]["qwen3.5-9b"]
        gm = js["models"]["gemma-4-e4b"]
        assert q["reading"].startswith("established: on these 27 tasks") and "solved more." in q["reading"]
        assert q["p_t1_holm"] == min(1.0, 2 * q["p_t1"])
        assert gm["reading"] == "no difference shown"

    # Floor rule (< 6 tasks nonzero) takes precedence over > 5% invalid replies
    g3_floor = base_outcomes(4)
    for t in g.POSITION_TASKS[:3]:
        g3_floor[t] = {s: i < 18 for i, s in enumerate(SEEDS)}
    inv = {("reach-wall", SEEDS[0]): 60}
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outdir:
        refs = make_tree(tmp, g3_by_tag={"qwen3.5-9b": g3_floor}, qwen_kw=dict(invalid=inv))
        code, _ = run_cli(tmp, refs, out=outdir, models="qwen3.5-9b")
        assert code == 0
        js = json.loads((pathlib.Path(outdir) / "gen3_newtasks_summary.json").read_text(encoding="utf-8"))
        r = js["models"]["qwen3.5-9b"]["reading"]
        assert r.startswith("floor rule:") and "invalid replies are also above 5%" in r

    # Single-model family Holm == raw; > 5% invalid without floor rule triggers invalid-reply reading
    g3_inv = {t: {s: i < 10 for i, s in enumerate(SEEDS)} for t in STAY_TASKS}
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outdir:
        refs = make_tree(tmp, g3_by_tag={"qwen3.5-9b": g3_inv}, qwen_kw=dict(invalid=inv))
        code, _ = run_cli(tmp, refs, out=outdir, models="qwen3.5-9b")
        assert code == 0
        js = json.loads((pathlib.Path(outdir) / "gen3_newtasks_summary.json").read_text(encoding="utf-8"))
        q = js["models"]["qwen3.5-9b"]
        assert q["p_t1_holm"] == q["p_t1"]
        assert q["reading"].startswith("invalid replies above 5%")


def test_established_fewer_and_not_established_cases():
    # Established fewer
    g1_q = base_outcomes(12)
    g3_q = {t: {s: (i < 4 if t in g.POSITION_TASKS[:8] else i < 12) for i, s in enumerate(SEEDS)} for t in STAY_TASKS}
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outdir:
        refs = make_tree(tmp, g3_by_tag={"qwen3.5-9b": g3_q}, g1_by_tag={"qwen3.5-9b": g1_q})
        code, _ = run_cli(tmp, refs, out=outdir, models="qwen3.5-9b")
        assert code == 0
        js = json.loads((pathlib.Path(outdir) / "gen3_newtasks_summary.json").read_text(encoding="utf-8"))
        assert "the Gen-3 text solved fewer." in js["models"]["qwen3.5-9b"]["reading"]

    # Unit checks directly on reading() for not-established edge cases
    base = dict(inv_gen3=0.0, inv_gen1=0.0, nonzero=8, up=4, down=4, x=200, y=180, pairs=540,
                sum_d=20, sum_l=20, only_gen3=40, only_gen1=20, p1=0.08, p1_holm=0.08,
                p2=0.01, p2_holm=0.01, p3=0.01)
    assert g.reading(base, 27) == "not established"
    assert g.reading(dict(base, p1=0.03, p1_holm=0.06), 27) == "not established"
    assert g.reading(dict(base, p1=0.01, p1_holm=0.02, p3=0.06), 27) == "not established"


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
