"""summarize_parser_sensitivity.py on synthetic run trees (nine tasks x 32 fresh seeds per arm)."""
import json
import pathlib
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from fake_runs import ARITH, write_arm  # noqa: E402
from summarize_gen2 import FRESH_SEEDS, TASKS, mcnemar, sign_flip  # noqa: E402
import summarize_parser_sensitivity as sps  # noqa: E402

TAG = "gemma-4-e4b"


def solved0(task, seed):
    return (TASKS.index(task) + seed) % 4 == 0


def solved1(task, seed):
    # Gen-0 with a few episodes flipped either way, so that the two arms do not differ much
    return solved0(task, seed) != ((TASKS.index(task) * 7 + seed) % 23 == 0)


def solved1_rerun(task, seed):
    # of the 12 corrected episodes a few more are solved after the correction; all other episodes as stored
    return (seed % 4 == 1 or solved1(task, seed)) if (task, seed) in ARITH else solved1(task, seed)


def all_twelve_solved(task, seed):
    return True if (task, seed) in ARITH else solved1(task, seed)


def build(tmp_path, p0_replies=None, p1_replies=None, p1_solved=solved1_rerun, stored1_replies=None):
    stored, rerun = tmp_path / "runs_fresh32", tmp_path / "runs_fresh32_parserfix"
    write_arm(stored, f"{TAG}-gen0", "Gen-0", solved=solved0)
    write_arm(stored, f"{TAG}-gen1", "Gen-1", solved=solved1, replies=stored1_replies)
    write_arm(rerun, f"{TAG}-gen0", "Gen-0", arithmetic=True, solved=solved0, replies=p0_replies)
    write_arm(rerun, f"{TAG}-gen1", "Gen-1", arithmetic=True, solved=p1_solved, replies=p1_replies)
    return stored, rerun


def as_dict(fn):
    return {t: {s: fn(t, s) for s in FRESH_SEEDS} for t in TASKS}


def test_identical_rerun_outside_the_12_gives_k_zero(tmp_path):
    stored, rerun = build(tmp_path)
    r = sps.analyse(stored, rerun, TAG)
    assert r["problems"] == []
    d = r["determinism"]
    assert (d["checked"], d["identical"], d["k"], d["k0"], d["k1"], d["success_differs"]) == (564, 564, 0, 0, 0, 0)
    text = sps.render(r)
    assert "Of 564 Gemma-4-E4B-it episodes with no arithmetic reply, 564 reproduced action for action" in text
    assert "The registered result stands (" in text


def test_the_12_episodes_are_reported_before_and_after(tmp_path):
    stored, rerun = build(tmp_path)
    r = sps.analyse(stored, rerun, TAG)
    assert len(r["twelve"]) == 12
    before = sum(solved1(t, s) for t, s in ARITH)
    assert sum(e["success_before"] for e in r["twelve"]) == before
    after = sum(solved1_rerun(t, s) for t, s in ARITH)
    assert after > before
    assert sum(e["success_after"] for e in r["twelve"]) == after
    assert all(e["first_action_before"] != e["first_action_after"] for e in r["twelve"])
    assert f"{after} of them are solved after the correction ({before} before)" in sps.render(r)


def test_pair_tests_use_the_functions_of_amendment_1(tmp_path):
    stored, rerun = build(tmp_path)
    r = sps.analyse(stored, rerun, TAG)
    p1, p0, s0 = as_dict(solved1_rerun), as_dict(solved0), as_dict(solved0)
    pairs, only_new, only_old, p = mcnemar(p1, p0)
    layouts, diff, p_flip = sign_flip(p1, p0)
    got = r["p1_vs_p0"]
    assert (got["pairs"], got["only_new"], got["only_old"], got["p_mcnemar"]) == (pairs, only_new, only_old, p)
    assert (got["layouts"], got["sum_layout_differences"], got["p_sign_flip"]) == (layouts, diff, p_flip)
    assert got["successes_new"] == sum(map(sum, (v.values() for v in p1.values())))
    assert r["p1_vs_stored_gen0"]["p_mcnemar"] == mcnemar(p1, s0)[3]
    reg = r["registered"]
    assert reg["p_mcnemar"] == mcnemar(as_dict(solved1), as_dict(solved0))[3]
    assert reg["gen1"] == sum(solved1(t, s) for t in TASKS for s in FRESH_SEEDS)


def test_no_difference_reading_when_both_tests_are_at_or_above_five_percent(tmp_path):
    stored, rerun = build(tmp_path)
    r = sps.analyse(stored, rerun, TAG)
    assert r["p1_vs_p0"]["p_mcnemar"] >= 0.05 and r["p1_vs_p0"]["p_sign_flip"] >= 0.05
    assert "no difference is shown, as in the registered result" in sps.render(r)


def test_a_mcnemar_result_below_five_percent_with_k_zero_is_reported_as_a_problem_without_a_reading(tmp_path):
    # the registration's bound rules this out on the real data, so the script refuses to phrase it
    def far_better(task, seed):
        return True
    stored, rerun = build(tmp_path, p1_solved=far_better)
    r = sps.analyse(stored, rerun, TAG)
    assert r["determinism"]["k"] == 0 and r["p1_vs_p0"]["p_mcnemar"] < 0.05
    assert any("contradicts the bound" in p for p in r["problems"])
    assert "## Reading" not in sps.render(r)


def test_a_differing_episode_without_arithmetic_gives_the_k_above_zero_reading(tmp_path):
    def p0_replies(task, seed, replies):
        if (task, seed) == ("push", 204):
            replies[1] = "[0.9, 0.9, 0.9, 1]"
        return replies
    stored, rerun = build(tmp_path, p0_replies=p0_replies)
    r = sps.analyse(stored, rerun, TAG)
    d = r["determinism"]
    assert (d["k"], d["k0"], d["k1"], d["identical"]) == (1, 1, 0, 563)
    assert d["differing"] == [dict(arm="P-0", task="push", seed=204, first_differing_step=2,
                                   success_differs=False)]
    text = sps.render(r)
    assert "The pipeline is not deterministic at temperature 0: 1 of 564 episodes (1 of 288 under Gen-0, " \
           "0 of 276 under Gen-1)" in text
    assert "comes from the parser" not in text


def test_a_new_arithmetic_reply_outside_the_12_is_listed_separately(tmp_path):
    def p1_replies(task, seed, replies):
        if (task, seed) == ("push", 204):
            replies[2] = "[0.1, 0.2, 0.3 - 0.1, 1]"
        return replies
    stored, rerun = build(tmp_path, p1_replies=p1_replies)
    r = sps.analyse(stored, rerun, TAG)
    assert r["new_parse_changed"] == [dict(arm="P-1", task="push", seed=204, steps=[3])]
    assert r["determinism"]["k1"] == 1
    assert len(r["twelve"]) == 12


def test_a_reply_outside_the_grammar_in_the_rerun_is_listed(tmp_path):
    def p1_replies(task, seed, replies):
        if (task, seed) == ("push", 204):
            replies[2] = "[0.1 0.2 0.3 -1]"
        return replies
    stored, rerun = build(tmp_path, p1_replies=p1_replies)
    r = sps.analyse(stored, rerun, TAG)
    assert [(o["arm"], o["task"], o["seed"], o["step"]) for o in r["outside_grammar"]] == [("P-1", "push", 204, 3)]
    assert "1 replies in the re-run contain an operator form outside the grammar" in sps.render(r)


def test_an_arm_with_another_program_hash_is_not_analysed(tmp_path):
    stored, rerun = build(tmp_path)
    f = rerun / f"{TAG}-gen1/facts/llf-metaworld-push-v2/run_03/meta.json"
    meta = json.loads(f.read_text())
    meta["feedback_program_sha"] = "000000000000"
    f.write_text(json.dumps(meta))
    r = sps.analyse(stored, rerun, TAG)
    assert any("program hash" in p for p in r["problems"])
    assert "p1_vs_p0" not in r
    out = subprocess.run([sys.executable, str(HERE / "summarize_parser_sensitivity.py"), "--stored", str(stored),
                          "--rerun", str(rerun)], capture_output=True, text=True)
    assert out.returncode == 1
    assert "PROBLEMS" in out.stdout and "McNemar" not in out.stdout


def test_a_rerun_without_the_flag_is_a_problem_unless_it_is_a_dry_run(tmp_path):
    stored, _ = build(tmp_path)
    r = sps.analyse(stored, stored, TAG)
    assert any("parse_arithmetic" in p for p in r["problems"])
    r = sps.analyse(stored, stored, TAG, dry_run=True)
    assert r["problems"] == []
    assert r["determinism"]["k"] == 0
    # with the stored runs on both sides the 12 episodes are identical too, and the tests are the registered ones
    assert r["p1_vs_p0"]["p_mcnemar"] == r["registered"]["p_mcnemar"]
    assert r["p1_vs_p0"]["p_sign_flip"] == r["registered"]["p_sign_flip"]


def test_stored_arithmetic_set_other_than_the_registered_12_is_a_problem(tmp_path):
    def stored1_replies(task, seed, replies):
        if (task, seed) == ("reach", 201):
            replies[0] = "[0.1, 0.2, 0.3, 1]"
        return replies
    stored, rerun = build(tmp_path, stored1_replies=stored1_replies)
    r = sps.analyse(stored, rerun, TAG)
    assert any("registered 12" in p for p in r["problems"])


def test_main_prints_the_tables_and_exits_zero(tmp_path):
    stored, rerun = build(tmp_path)
    out = subprocess.run([sys.executable, str(HERE / "summarize_parser_sensitivity.py"), "--stored", str(stored),
                          "--rerun", str(rerun), "--out", str(tmp_path / "out")], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "## 1. Determinism check" in out.stdout and "## 3. Pair comparison" in out.stdout
    saved = json.loads((tmp_path / "out" / "parser_sensitivity.json").read_text())
    assert saved["determinism"]["k"] == 0
