"""Tests of summarize_gen3_gate.py on small made-up run trees. Run with pytest, or:
python tests/test_summarize_gen3_gate.py (no pytest needed).

The trees hold summary.json, meta.json and steps.jsonl with the fields the script reads. The registered reference
values belong to the real stored runs, so each test replaces them by the values of its own tree. Nothing is written
outside temporary folders.
"""
import collections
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

import summarize_gen3_gate as g  # noqa: E402
from fresh_layout_seeds import layout_index  # noqa: E402

SEEDS = list(range(101, 131))
QWEN, GEMMA = g.MODELS[0][0], g.MODELS[1][0]
SAME = [("p1", "r1"), ("p2", "r2")]
COMMIT = "a" * 40
BY_LAYOUT = collections.defaultdict(list)
for _s in SEEDS:
    BY_LAYOUT[layout_index(_s)].append(_s)
BIG = max(BY_LAYOUT.values(), key=len)                       # the five-seed layout
BIG_SOLVED = [s for s in BIG if s <= 115]                    # its seeds that Gen-1 solves in these trees
BIG_UNSOLVED = [s for s in BIG if s > 115]
SINGLE_SOLVED = [v[0] for v in BY_LAYOUT.values() if len(v) == 1 and v[0] <= 115]
SINGLE_UNSOLVED = [v[0] for v in BY_LAYOUT.values() if len(v) == 1 and v[0] > 115]


def outcomes(limit):
    """Every task: the seeds up to `limit` are solved."""
    return {t: {s: s <= limit for s in SEEDS} for t in g.TASKS}


def changed(base, changes):
    """Copy of the outcomes with {(task, seed): success} replaced."""
    runs = {t: dict(v) for t, v in base.items()}
    for (task, seed), ok in changes.items():
        runs[task][seed] = ok
    return runs


def write_root(root, runs, sha, steps=None, skip=None, commit=COMMIT, invalid=None, no_steps=()):
    for task, by_seed in runs.items():
        d = pathlib.Path(root) / "facts" / f"llf-metaworld-{task}-v2"
        for i, seed in enumerate(sorted(by_seed), 1):
            if skip == (task, seed):
                continue
            r = d / f"run_{i:02d}"
            r.mkdir(parents=True)
            ex = (steps or {}).get((task, seed), SAME)
            (r / "summary.json").write_text(json.dumps(
                {"seed": seed, "success": by_seed[seed], "finished_normally": True, "steps": len(ex),
                 "invalid_replies": (invalid or {}).get((task, seed), 0)}), encoding="utf-8")
            (r / "meta.json").write_text(json.dumps({"feedback_program_sha": sha, "code_commit": commit}),
                                         encoding="utf-8")
            if (task, seed) in no_steps:
                continue
            rows = [{"t": 0, "prompt": None, "raw_reply": None}]
            if isinstance(ex, str):                                  # a line that is valid JSON but not an object
                rows.append([ex])
            else:
                rows += [{"t": t, "prompt": p, "raw_reply": a} for t, (p, a) in enumerate(ex, 1)]
            (r / "steps.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")


def make_tree(tmp, gen3=None, with_gen3=True, **qwen_gen3):
    """gen3: {model label: outcomes}; default is Gen-1's outcomes for both models. Keyword arguments (steps, skip,
    sha, commit, invalid, no_steps) apply to the Qwen Gen-3 root; gemma_<name> applies to the Gemma Gen-3 root."""
    g0, g1 = outcomes(110), outcomes(115)
    gemma_gen3 = {k[6:]: qwen_gen3.pop(k) for k in list(qwen_gen3) if k.startswith("gemma_")}
    for label, base, tag in g.MODELS:
        write_root(pathlib.Path(tmp) / base, g0, g.SHA["Gen-0"])
        write_root(pathlib.Path(tmp) / f"{tag}-gen1", g1, g.SHA["Gen-1"])
        if with_gen3:
            kw = dict(qwen_gen3 if label == QWEN else gemma_gen3)
            write_root(pathlib.Path(tmp) / f"{tag}-gen3", (gen3 or {}).get(label, g1), kw.pop("sha", g.GEN3_SHA), **kw)
    sel = lambda runs: 2 * sum(g.by_layout(runs[t]) for t in g.TASKS)   # noqa: E731
    refs = dict(REF_SELECTION={"Gen-0": round(sel(g0), 1), "Gen-1": round(sel(g1), 1)},
                REF_QWEN_STICK={"Gen-0": g.by_layout(g0["stick-push"]), "Gen-1": g.by_layout(g1["stick-push"])},
                REF_RAW={"Gen-0": 2 * 9 * 10, "Gen-1": 2 * 9 * 15})
    return g1, refs


def run_main(tmp, refs, out=None, extra=("--expect-commit", COMMIT)):
    argv = ["summarize_gen3_gate.py", "--runs", str(tmp)] + (["--out", str(out)] if out else []) + list(extra)
    buf, code = io.StringIO(), 0
    with mock.patch.multiple(g, **refs), mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(buf), \
            contextlib.redirect_stderr(io.StringIO()):
        try:
            g.main()
        except SystemExit as e:
            code = e.code
    return code, buf.getvalue()


def gate_line(text):
    return [line for line in text.splitlines() if line.startswith("- Gate:")][0]


def read_json(out):
    return json.loads((pathlib.Path(out) / "gen3_gate.json").read_text(encoding="utf-8"))


def read_csv(out, name):
    with open(pathlib.Path(out) / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_made_up_seeds_cover_the_cases():
    assert len(BIG) == 5 and BIG_SOLVED and BIG_UNSOLVED and SINGLE_SOLVED and SINGLE_UNSOLVED


def test_first_difference():
    a = [("p1", "r1"), ("p2", "r2")]
    assert g.first_difference(a, list(a)) == "same"
    assert g.first_difference([], []) == "same"
    assert g.first_difference(a, [("p1", "r1"), ("x", "r2")]) == "prompt"
    assert g.first_difference(a, [("p1", "x"), ("y", "r2")]) == "reply"       # the earlier difference decides
    assert g.first_difference(a, [("x", "y"), ("p2", "r2")]) == "prompt"      # prompt is looked at before reply
    assert g.first_difference(a, a[:1]) == "length"
    assert g.first_difference(a, a + [("p3", "r3")]) == "length"


def test_exchanges_skip_rows_without_prompt():
    with tempfile.TemporaryDirectory() as tmp:
        write_root(tmp, {"reach": {101: True}}, "x", {("reach", 101): [("p1", "r1"), ("p2", None)]})
        run = g.run_dirs(tmp, "reach")[101]
        assert g.exchanges(run) == [("p1", "r1"), ("p2", None)]


def test_equal_scores_pass_and_files():
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
        g1, refs = make_tree(tmp)
        code, text = run_main(tmp, refs, out)
        assert code == 0, text
        assert "References reproduced." in text
        assert "**passed** (raw-count version" in gate_line(text) and "-> passed)" in gate_line(text)
        assert "Same-text tasks whose first difference is in the prompt: 0" in text and "DEFECT" not in text
        assert "NOT INTERPRETABLE" not in text
        d = read_json(out)
        assert d["outcome"] == "passed" and d["g1_and_g2_hold"] is True and d["g1_and_g2_hold_by_raw_version"] is True
        assert d["eligible_for_further_evaluation"] is True
        assert d["two_cell_counts"].startswith(f"{QWEN} button-press-topdown 15/30")
        assert d["gen3_sha"] == g.GEN3_SHA and d["expect_commit"] == COMMIT and d["interpretable"] is True
        assert d["same_text_pairs_with_prompt_first"] == 0
        assert d["cells_above_equal_below"] == {"position": [0, 10, 0], "same text": [0, 8, 0]}
        assert d["invalid_replies"] == {QWEN: {"invalid": 0, "steps": 540}, GEMMA: {"invalid": 0, "steps": 540}}
        assert abs(d["selection_scores"]["Gen-3"] - d["selection_scores"]["Gen-1"]) < 1e-9
        assert len(read_csv(out, "gen3_dev.csv")) == 2 * 9 * 3
        ep = read_csv(out, "gen3_vs_gen1_episodes.csv")
        assert len(ep) == 18 and all(r["identical"] == "30" and r["solved_gen3_only"] == "0" for r in ep)
        assert collections.Counter(r["group"] for r in ep) == {"position": 10, "same text": 8}
        assert {r["task"] for r in ep if r["group"] == "position"} == set(g.POSITION_TASKS)


def test_stick_push_condition_fails_alone():
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
        # Qwen: one stick-push success fewer, three more on reach, so the selection score is higher
        q = changed(outcomes(115), {("stick-push", 101): False, ("reach", 116): True, ("reach", 117): True,
                                    ("reach", 118): True})
        g1, refs = make_tree(tmp, gen3={QWEN: q})
        code, text = run_main(tmp, refs, out)
        assert code == 0, text
        assert "**FAILED**" in gate_line(text) and "-> FAILED)" in gate_line(text)
        d = read_json(out)
        assert d["outcome"] == "failed" and d["g1_and_g2_hold"] is False
        assert d["eligible_for_further_evaluation"] is False
        assert d["selection_scores"]["Gen-3"] > d["selection_scores"]["Gen-1"]


def test_gemma_stick_push_is_not_a_condition():
    with tempfile.TemporaryDirectory() as tmp:
        gm = changed(outcomes(115), {("stick-push", 101): False, ("reach", 116): True, ("reach", 117): True,
                                     ("reach", 118): True})
        g1, refs = make_tree(tmp, gen3={GEMMA: gm})
        code, text = run_main(tmp, refs)
        assert code == 0 and "**passed**" in gate_line(text), gate_line(text)


def test_selection_condition_fails_alone():
    with tempfile.TemporaryDirectory() as tmp:
        gm = changed(outcomes(115), {("reach", 101): False})    # Gemma loses one episode; Qwen stick-push unchanged
        g1, refs = make_tree(tmp, gen3={GEMMA: gm})
        code, text = run_main(tmp, refs)
        assert code == 0 and "**FAILED**" in gate_line(text) and "-> FAILED)" in gate_line(text)


def test_layout_version_decides_when_raw_version_differs():
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
        # raw count equal, layout score lower: a one-seed layout lost, one seed of the five-seed layout gained
        gm = changed(outcomes(115), {("reach", SINGLE_SOLVED[0]): False, ("reach", BIG_UNSOLVED[0]): True})
        g1, refs = make_tree(tmp, gen3={GEMMA: gm})
        code, text = run_main(tmp, refs, out)
        assert code == 0 and "**FAILED**" in gate_line(text) and "-> passed)" in gate_line(text), gate_line(text)
        d = read_json(out)
        assert d["outcome"] == "failed" and d["g1_and_g2_hold"] is False and d["g1_and_g2_hold_by_raw_version"] is True


def test_gate_boundary_by_the_smallest_step():
    up, down = BIG_UNSOLVED[0], BIG_SOLVED[0]                   # one seed of the five-seed layout: 0.2 of a layout
    cases = [({GEMMA: changed(outcomes(115), {("push", up): True})}, "passed"),             # G1 +0.2
             ({GEMMA: changed(outcomes(115), {("push", down): False})}, "failed"),          # G1 -0.2
             ({QWEN: changed(outcomes(115), {("stick-push", up): True})}, "passed"),        # G2 +0.2
             ({QWEN: changed(outcomes(115), {("stick-push", down): False, ("reach", SINGLE_UNSOLVED[0]): True})},
              "failed")]                                                                    # G2 -0.2, G1 +0.8
    for gen3, want in cases:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
            g1, refs = make_tree(tmp, gen3=gen3)
            code, text = run_main(tmp, refs, out)
            assert code == 0 and read_json(out)["outcome"] == want, (want, gate_line(text))


def test_incomplete_run_makes_no_gate():
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
        g1, refs = make_tree(tmp, skip=("push", 107))
        code, text = run_main(tmp, refs, out)
        assert code == 1 and "Gate: NOT MADE" in text and "- Gate:" not in text and "### Gate" not in text
        d = read_json(out)
        assert d["outcome"] == "not made" and d["g1_and_g2_hold"] is None
        assert d["eligible_for_further_evaluation"] is False
        assert not (pathlib.Path(out) / "gen3_dev.csv").exists()


def test_wrong_program_hash_makes_no_gate():
    with tempfile.TemporaryDirectory() as tmp:
        g1, refs = make_tree(tmp, sha=g.SHA["Gen-1"])
        code, text = run_main(tmp, refs)
        assert code == 1 and "Gate: NOT MADE" in text and "program hash" in text and "- Gate:" not in text


def test_wrong_code_commit_makes_no_gate():
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
        g1, refs = make_tree(tmp, gemma_commit="b" * 40)
        code, text = run_main(tmp, refs, out)
        assert code == 1 and "Gate: NOT MADE" in text and "- Gate:" not in text
        assert f"{GEMMA} Gen-3: 270 episodes record code_commit {'b' * 40}" in text
        assert read_json(out)["outcome"] == "not made"


def test_expect_commit_is_required():
    with tempfile.TemporaryDirectory() as tmp:
        g1, refs = make_tree(tmp)
        code, text = run_main(tmp, refs, extra=())
        assert code == 2 and "Gate" not in text


def test_missing_or_empty_steps_make_no_gate():
    for kw, want in ((dict(no_steps={("drawer-open", 105)}), "drawer-open seed 105: steps.jsonl not readable"),
                     (dict(steps={("reach", 109): "not an object"}), "reach seed 109: steps.jsonl not readable"),
                     (dict(steps={("push", 106): []}), "push seed 106: no step with a prompt")):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
            g1, refs = make_tree(tmp, **kw)
            code, text = run_main(tmp, refs, out)
            assert code == 1 and want in text and "Gate: NOT MADE" in text and "- Gate:" not in text, text[-600:]
            assert read_json(out)["outcome"] == "not made"


def test_files_of_an_earlier_call_do_not_stay():
    names = ("gen3_gate.json", "gen3_dev.csv", "gen3_vs_gen1_episodes.csv")
    cases = [(dict(skip=("push", 107)), None, ["gen3_gate.json"]),          # not made early: only the json, rewritten
             ({}, "REF_RAW", []),                                           # reference mismatch: nothing stays
             (dict(steps={("push", 106): [("p1", "r1")], ("push", 107): "not an object"}), None, ["gen3_gate.json"])]
    for kw, break_ref, stay in cases:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
            g1, refs = make_tree(tmp, **kw)
            code, text = run_main(tmp, refs, out) if not kw and not break_ref else (0, "")
            for n in names:
                (pathlib.Path(out) / n).write_text('{"outcome": "passed"}', encoding="utf-8")
            if break_ref:
                refs[break_ref] = {"Gen-0": 1, "Gen-1": 2}
            code, text = run_main(tmp, refs, out)
            assert code == 1, (kw, text[-300:])
            assert sorted(n for n in names if (pathlib.Path(out) / n).exists()) == stay, kw
            if stay:
                assert read_json(out)["outcome"] == "not made"


def test_reference_mismatch_stops():
    for key, wrong in (("REF_RAW", {"Gen-0": 180, "Gen-1": 271}),
                       ("REF_SELECTION", None),
                       ("REF_QWEN_STICK", None)):
        with tempfile.TemporaryDirectory() as tmp:
            g1, refs = make_tree(tmp)
            if key == "REF_SELECTION":
                wrong = dict(refs[key], **{"Gen-1": refs[key]["Gen-1"] + 0.1})
            elif key == "REF_QWEN_STICK":
                wrong = dict(refs[key], **{"Gen-1": refs[key]["Gen-1"] + 0.2})
            refs[key] = wrong
            code, text = run_main(tmp, refs)
            assert code == 1 and "FAIL: the stored runs do not give the registered reference values for Gen-1" in text, key
            assert "- Gate:" not in text and "Gate: NOT MADE" not in text


def test_references_only_needs_no_gen3_run():
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
        g1, refs = make_tree(tmp, with_gen3=False)
        code, text = run_main(tmp, refs, out, extra=["--references-only"])
        assert code == 0 and "References reproduced." in text and "Gate" not in text
        assert not (pathlib.Path(out) / "gen3_gate.json").exists()
        code, text = run_main(tmp, refs)                       # without the flag the missing runs are a problem
        assert code == 1 and "Gate: NOT MADE" in text


def test_episode_comparison_counts():
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
        steps = {("drawer-open", 101): [("other prompt", "r1"), ("p2", "r2")],        # position task: prompt first
                 ("drawer-open", 102): [("p1", "other reply"), ("p2", "r2")],         # position task: reply first
                 ("push", 102): [("p1", "other reply"), ("p2b", "r2")],               # same-text task: reply first
                 ("push", 104): [("p1", "r1"), ("p2", "other reply")],                # same-text task: reply first
                 ("push", 103): [("p1", "r1")]}                                       # length only
        q = changed(outcomes(115), {("push", 102): False, ("push", 116): True, ("push", 117): True})
        g1, refs = make_tree(tmp, gen3={QWEN: q}, steps=steps)
        code, text = run_main(tmp, refs, out)
        assert code == 0, text
        ep = {(r["model"], r["task"]): r for r in read_csv(out, "gen3_vs_gen1_episodes.csv")}
        do = ep[(QWEN, "drawer-open")]
        assert (do["prompt_first"], do["reply_first"], do["identical"]) == ("1", "1", "28")
        push = ep[(QWEN, "push")]
        assert (push["prompt_first"], push["reply_first"], push["length_only"], push["identical"]) == ("0", "2", "1", "27")
        assert (push["solved_gen3_only"], push["solved_gen1_only"]) == ("2", "1")
        assert ep[(GEMMA, "push")]["identical"] == "30"
        assert "Same-text tasks whose first difference is in the prompt: 0" in text and "DEFECT" not in text
        assert f"- {QWEN}, same text tasks (120 pairs): identical 117, prompt first 0, reply first 2, length only 1; " \
               f"solved under Gen-3 only 2, under Gen-1 only 1" in text
        assert f"- {QWEN}, position tasks (150 pairs): identical 148, prompt first 1, reply first 1, length only 0; " \
               f"solved under Gen-3 only 0, under Gen-1 only 0" in text


def test_prompt_difference_on_a_same_text_task_makes_no_gate():
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
        steps = {("reach", 104): [("other prompt", "r1")],                           # same-text task: prompt first
                 ("push", 102): [("p1", "other reply"), ("p2", "r2")],               # two reply-first pairs
                 ("push", 105): [("p1", "other reply"), ("p2", "r2")]}
        g1, refs = make_tree(tmp, gemma_steps=steps)
        code, text = run_main(tmp, refs, out)
        assert code == 1, text
        assert "Same-text tasks whose first difference is in the prompt: 1 " in text and "**DEFECT**" in text
        assert "- Gate: **NOT MADE**: 1 episode pairs" in text and "passed" not in gate_line(text)
        d = read_json(out)
        assert d["outcome"] == "not made" and d["g1_and_g2_hold"] is None and d["g1_and_g2_hold_by_raw_version"] is None
        assert d["eligible_for_further_evaluation"] is False and d["same_text_pairs_with_prompt_first"] == 1


def test_invalid_replies_above_the_limit():
    for n_bad, ok in ((27, True), (28, False)):                # 540 steps per run; 5% is 27
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
            invalid = {("reach", s): 1 for s in SEEDS[:n_bad]}
            g1, refs = make_tree(tmp, gemma_invalid=invalid)
            code, text = run_main(tmp, refs, out)
            assert code == 0 and ("NOT INTERPRETABLE" not in text) == ok, n_bad
            assert ("**passed**" in gate_line(text)) == ok and ("treated as FAILED" in gate_line(text)) == (not ok)
            assert f"- Invalid replies, {GEMMA} Gen-3 run: {n_bad} of 540 steps" in text
            assert f"- Invalid replies, {QWEN} Gen-3 run: 0 of 540 steps" in text
            d = read_json(out)
            assert d["interpretable"] is ok and d["g1_and_g2_hold"] is True
            assert d["outcome"] == ("passed" if ok else "not interpretable (treated as failed)")
            assert d["eligible_for_further_evaluation"] is ok
            assert d["invalid_replies"][GEMMA] == {"invalid": n_bad, "steps": 540}
    # a run that fails G1 and has too many invalid replies is not interpretable as well, and never "passed"
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
        gm = changed(outcomes(115), {("reach", 101): False})
        g1, refs = make_tree(tmp, gen3={GEMMA: gm}, invalid={("reach", s): 2 for s in SEEDS})
        code, text = run_main(tmp, refs, out)
        d = read_json(out)
        assert code == 0 and d["outcome"] == "not interpretable (treated as failed)" and d["g1_and_g2_hold"] is False
        assert "passed" not in gate_line(text) and "not both hold" in gate_line(text)


def test_two_cell_reading():
    both = "the position line alone reproduces at least half of candidate b's gain on both cells (design seeds)"
    neither = "the position line alone does not reproduce half of candidate b's gain on either cell"
    lose = lambda task, n: {(task, s): False for s in SEEDS[:n]}          # noqa: E731  15 solved minus n
    cases = [({}, {}, both),                                                           # 15/30 and 15/30
             (lose("button-press-topdown", 1), lose("drawer-close", 5), both),         # 14/30 and 10/30: equal counts
             (lose("button-press-topdown", 2), {}, "mixed: at least half"),            # 13/30 and 15/30
             ({}, lose("drawer-close", 6), "mixed: at least half"),                    # 15/30 and 9/30
             (lose("button-press-topdown", 2), lose("drawer-close", 6), neither)]      # 13/30 and 9/30
    for q_ch, g_ch, want in cases:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
            g1, refs = make_tree(tmp, gen3={QWEN: changed(outcomes(115), q_ch), GEMMA: changed(outcomes(115), g_ch)})
            code, text = run_main(tmp, refs, out)
            assert code == 0 and "Reading fixed beforehand: " + want in text, (want, text[-400:])
            assert read_json(out)["two_cell_reading"].startswith(want)
    # the cells are Qwen button-press-topdown and Gemma drawer-close, not the other way round
    with tempfile.TemporaryDirectory() as tmp:
        g1, refs = make_tree(tmp, gen3={GEMMA: changed(outcomes(115), lose("button-press-topdown", 9)),
                                        QWEN: changed(outcomes(115), lose("drawer-close", 9))})
        code, text = run_main(tmp, refs)
        assert "Reading fixed beforehand: " + both in text
        assert f"{QWEN} button-press-topdown 15/30 (halfway count 14); {GEMMA} drawer-close 15/30 (halfway count 10)" in text


def test_largest_cell_and_cell_counts():
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
        base = outcomes(115)
        q = changed(base, {("drawer-open", s): True for s in SINGLE_UNSOLVED[:3]})        # +3.0 on one position cell
        gm = changed(base, {("push", BIG_SOLVED[0]): False})                              # -0.2 on one same-text cell
        g1, refs = make_tree(tmp, gen3={QWEN: q, GEMMA: gm})
        code, text = run_main(tmp, refs, out)
        assert code == 0, text
        assert f"- {QWEN}, Gen-3 minus Gen-1 over the nine tasks: +3.00; without the cell with the largest absolute " \
               f"difference (drawer-open, +3.00): +0.00" in text
        assert f"- {GEMMA}, Gen-3 minus Gen-1 over the nine tasks: -0.20; without the cell with the largest absolute " \
               f"difference (push, -0.20): +0.00" in text or "(push, -0.20): -0.00" in text
        assert f"- Gen-3 minus Gen-1 over both models: +2.80; without the cell with the largest absolute difference " \
               f"({QWEN} drawer-open, +3.00): -0.20" in text
        assert "- Model-task cells, position tasks (10 cells): Gen-3 above Gen-1 in 1, equal in 9, below in 0" in text
        assert "- Model-task cells, same text tasks (8 cells): Gen-3 above Gen-1 in 0, equal in 7, below in 1" in text
        assert read_json(out)["cells_above_equal_below"] == {"position": [1, 9, 0], "same text": [0, 7, 1]}


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:      # noqa: BLE001
                failed += 1
                print("FAIL", name, repr(e)[:400])
    print(f"{failed} failed")
    raise SystemExit(1 if failed else 0)
