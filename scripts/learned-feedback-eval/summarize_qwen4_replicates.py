"""summarize_qwen4_replicates.py - 3-replicate evaluation of Qwen4-35B-A3B-FP8 on the 27 STAY tasks.

Reads stored r1 runs (<runs>/qwen4-35b-gen{0,1,3}, --expect-r1-commit) and new replicates r2, r3
(<runs>/qwen4-35b-gen{0,1,3}-r{2,3}, --expect-commit) across all 27 external STAY tasks x 20 BED layouts.

    python summarize_qwen4_replicates.py --runs runs_newtasks --expect-commit <40-hex> [--out q4rep_out]
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import pathlib
import re
import sys

from newtasks_bed import BED_GROUPS, BED_SEEDS, GATE_FAIL, FROZEN_SNAPSHOT, plan_of
from summarize_gen2 import SHA, holm, load, mcnemar
from summarize_models import scan

STAY_TASKS = [t for ts in BED_GROUPS.values() for t in ts if t != "dial-turn"]
SAME_TEXT_TASKS = [
    "reach-wall", "bin-picking", "shelf-place", "pick-out-of-hole", "peg-insert-side",
    "push-back", "sweep", "sweep-into", "plate-slide-back", "plate-slide-back-side",
]
POSITION_TASKS = [t for t in STAY_TASKS if t not in SAME_TEXT_TASKS]
GEN3_SHA = "3450d61bfd17"
R1_DEFAULT_COMMIT = "38015030d08ef0f5e74e76c69eea65cbc621d193"
ARMS = [("Gen-0", "gen0", SHA["Gen-0"]), ("Gen-1", "gen1", SHA["Gen-1"]), ("Gen-3", "gen3", GEN3_SHA)]
REPS = [1, 2, 3]
ALPHA = 0.05
MIN_NONZERO = 6
MAX_INVALID = 0.05
KINDS = ["same", "prompt", "reply", "length"]
OUT_FILES = [
    "qwen4_replicates_summary.json",
    "qwen4_replicates_per_task.csv",
    "qwen4_replicates_tests.csv",
    "qwen4_replicates_determinism.csv",
    "qwen4_replicates_replies.csv",
]


def sign(x: int) -> int:
    return (x > 0) - (x < 0)


def flip_p(diffs: list[int]) -> tuple[int, float]:
    observed = sum(diffs)
    dist = {0: 1}
    for d in diffs:
        if d:
            nxt = collections.Counter()
            for tot, cnt in dist.items():
                nxt[tot + d] += cnt
                nxt[tot - d] += cnt
            dist = nxt
    hits = sum(c for tot, c in dist.items() if abs(tot) >= abs(observed))
    return observed, hits / sum(dist.values())


def root_for(runs: pathlib.Path, suf: str, rep: int) -> pathlib.Path:
    return runs / (f"qwen4-35b-{suf}" if rep == 1 else f"qwen4-35b-{suf}-r{rep}")


def commit_problems(root: pathlib.Path, tag: str, expect: str, tasks: list[str], problems: list[str]) -> None:
    other = collections.Counter()
    for task in tasks:
        tdir = root / "facts" / f"llf-metaworld-{task}-v2"
        for run in sorted(tdir.glob("run_*")):
            try:
                got = json.loads((run / "meta.json").read_text(encoding="utf-8")).get("code_commit")
            except (OSError, ValueError):
                got = "unreadable"
            if got != expect:
                other[str(got)] += 1
    for got, n in sorted(other.items()):
        problems.append(f"{tag}: {n} episodes record code_commit {got}, expected {expect}")


def run_dirs(root: pathlib.Path, task: str) -> dict[int, pathlib.Path]:
    out = {}
    for run in sorted((root / "facts" / f"llf-metaworld-{task}-v2").glob("run_*")):
        s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        out[s["seed"]] = run
    return out


def exchanges(run: pathlib.Path) -> list[tuple[str, str | None]]:
    out = []
    with (run / "steps.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("prompt") is not None:
                out.append((r["prompt"], r.get("raw_reply")))
    return out


def first_difference(a, b) -> str:
    for (pa, ra), (pb, rb) in zip(a, b):
        if pa != pb:
            return "prompt"
        if ra != rb:
            return "reply"
    return "same" if len(a) == len(b) else "length"


def not_made(reasons: list[str], out: pathlib.Path | None):
    print("## PROBLEMS\n")
    for r in reasons:
        print("- " + r)
    print("\nOutcome: NOT MADE.")
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "qwen4_replicates_summary.json").write_text(
            json.dumps({"outcome": "not made", "reasons": reasons[:50]}, indent=2), encoding="utf-8"
        )
    raise SystemExit(1)


def compare_arms(reps_new: dict[int, dict], reps_old: dict[int, dict],
                 inv_new: float, inv_old: float, tasks: list[str]):
    # Scaled sum over 3 replicates (3 * mean difference)
    dt_scaled = {}
    for t in tasks:
        dt_scaled[t] = sum(
            int(reps_new[r][t][s]) - int(reps_old[r][t][s])
            for r in REPS for s in BED_SEEDS
        )
    dl_scaled = {}
    for s in BED_SEEDS:
        dl_scaled[s] = sum(
            int(reps_new[r][t][s]) - int(reps_old[r][t][s])
            for r in REPS for t in tasks
        )
    sum_d_scaled, p1 = flip_p([dt_scaled[t] for t in tasks])
    sum_l_scaled, p2 = flip_p([dl_scaled[s] for s in BED_SEEDS])

    # Per-(task, seed) majority vote across the 3 replicates (>= 2/3)
    maj_new = {t: {s: sum(int(reps_new[r][t][s]) for r in REPS) >= 2 for s in BED_SEEDS} for t in tasks}
    maj_old = {t: {s: sum(int(reps_old[r][t][s]) for r in REPS) >= 2 for s in BED_SEEDS} for t in tasks}
    pairs, maj_only_new, maj_only_old, p3 = mcnemar(maj_new, maj_old, tasks)

    # Pooled episode totals and matched-replicate discordant counts (1620 pairs)
    pooled_new = sum(reps_new[r][t][s] for r in REPS for t in tasks for s in BED_SEEDS)
    pooled_old = sum(reps_old[r][t][s] for r in REPS for t in tasks for s in BED_SEEDS)
    pooled_only_new = sum(1 for r in REPS for t in tasks for s in BED_SEEDS if reps_new[r][t][s] and not reps_old[r][t][s])
    pooled_only_old = sum(1 for r in REPS for t in tasks for s in BED_SEEDS if reps_old[r][t][s] and not reps_new[r][t][s])

    return {
        "dt_scaled": dt_scaled,
        "dl_scaled": dl_scaled,
        "sum_d_scaled": sum_d_scaled,
        "mean_sum_d": sum_d_scaled / len(REPS),
        "p1": p1,
        "sum_l_scaled": sum_l_scaled,
        "mean_sum_l": sum_l_scaled / len(REPS),
        "p2": p2,
        "pairs": pairs,
        "maj_new_solved": sum(maj_new[t][s] for t in tasks for s in BED_SEEDS),
        "maj_old_solved": sum(maj_old[t][s] for t in tasks for s in BED_SEEDS),
        "maj_only_new": maj_only_new,
        "maj_only_old": maj_only_old,
        "p3": p3,
        "pooled_new": pooled_new,
        "pooled_old": pooled_old,
        "pooled_only_new": pooled_only_new,
        "pooled_only_old": pooled_only_old,
        "nonzero": sum(1 for v in dt_scaled.values() if v != 0),
        "up": sum(1 for v in dt_scaled.values() if v > 0),
        "down": sum(1 for v in dt_scaled.values() if v < 0),
        "any_success": sum(1 for t in tasks if any(reps_new[r][t][s] or reps_old[r][t][s] for r in REPS for s in BED_SEEDS)),
        "inv_new": inv_new,
        "inv_old": inv_old,
    }


def reading(comp: dict, new_name: str, old_name: str, n_tasks: int) -> str:
    invalid = max(comp["inv_new"], comp["inv_old"]) > MAX_INVALID
    if comp["nonzero"] < MIN_NONZERO:
        return (f"floor rule: only {comp['nonzero']} tasks have mean d_t != 0 (fewer than {MIN_NONZERO}); the tests "
                "are listed without a reading" + (f" (invalid replies also > {MAX_INVALID:.0%})" if invalid else ""))
    if invalid:
        return f"invalid replies above {MAX_INVALID:.0%} of the steps in an arm: the tests are listed without a reading"
    if all(p >= ALPHA for p in (comp["p1"], comp["p2"], comp["p3"])):
        return "no difference shown"
    concordant = (
        len({sign(comp["sum_d_scaled"]), sign(comp["sum_l_scaled"]), sign(comp["maj_only_new"] - comp["maj_only_old"])}) == 1
        and comp["sum_d_scaled"] != 0
    )
    if max(comp["p1"], comp["p1_holm"], comp["p2"], comp["p2_holm"], comp["p3"]) < ALPHA and concordant:
        more = "more" if comp["sum_d_scaled"] > 0 else "fewer"
        eq = n_tasks - comp["nonzero"]
        return (f"established: across 3 replicates on these {n_tasks} tasks, {new_name} solved a mean of "
                f"{comp['pooled_new'] / 3:.2f}/540 ({comp['maj_new_solved']}/540 majority) against "
                f"{comp['pooled_old'] / 3:.2f}/540 ({comp['maj_old_solved']}/540 majority) for {old_name} "
                f"(T1, T2 below 0.05 raw and after Holm, majority McNemar T3 below 0.05); {new_name} solved {more} "
                f"({comp['up']} tasks up, {comp['down']} down, {eq} equal). This says nothing about other tasks.")
    return "not established"


def sample_sd(vals: list[int]) -> float:
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def analyse(runs: pathlib.Path, expect_r1_commit: str, expect_commit: str, out: pathlib.Path | None):
    problems = []
    data = {}
    roots = {}
    scans = {}

    for arm_name, suf, sha in ARMS:
        data[arm_name] = {}
        roots[arm_name] = {}
        scans[arm_name] = {}
        for rep in REPS:
            rroot = root_for(runs, suf, rep)
            roots[arm_name][rep] = rroot
            data[arm_name][rep] = load(rroot, STAY_TASKS, BED_SEEDS, sha, problems, False)

    if problems or not all(t in data[a][r] for a, _, _ in ARMS for r in REPS for t in STAY_TASKS):
        not_made(problems or ["a run root is incomplete"], out)

    for arm_name, _, _ in ARMS:
        for rep in REPS:
            exp_c = expect_r1_commit if rep == 1 else expect_commit
            commit_problems(roots[arm_name][rep], f"{arm_name}-r{rep}", exp_c, STAY_TASKS, problems)
            scans[arm_name][rep] = scan(roots[arm_name][rep], STAY_TASKS)

    if problems:
        not_made(problems, out)

    # Pre-cache exchanges across all 9 roots for fast determinism matrix
    dir_cache = {a: {r: {t: run_dirs(roots[a][r], t) for t in STAY_TASKS} for r in REPS} for a, _, _ in ARMS}
    ex_cache = {}
    for a, _, _ in ARMS:
        for r in REPS:
            for t in STAY_TASKS:
                for s in BED_SEEDS:
                    try:
                        ex = exchanges(dir_cache[a][r][t][s])
                    except (OSError, ValueError, KeyError) as e:
                        problems.append(f"{a}-r{r} {t} seed {s}: unreadable steps.jsonl ({type(e).__name__})")
                        continue
                    if not ex:
                        problems.append(f"{a}-r{r} {t} seed {s}: empty exchanges")
                    ex_cache[(a, r, t, s)] = ex
    if problems:
        not_made(problems, out)

    det_rows = []
    defect = 0

    def cmp_cached(a1, r1, a2, r2, pair_type):
        nonlocal defect
        for grp, tlist in (("same text", SAME_TEXT_TASKS), ("position", POSITION_TASKS)):
            kc = collections.Counter()
            for t in tlist:
                for s in BED_SEEDS:
                    kc[first_difference(ex_cache[(a1, r1, t, s)], ex_cache[(a2, r2, t, s)])] += 1
            if grp == "same text":
                defect += kc["prompt"]
            det_rows.append([
                pair_type, f"{a1}-r{r1}", f"{a2}-r{r2}", grp, len(tlist) * len(BED_SEEDS),
                kc["same"], kc["prompt"], kc["reply"], kc["length"],
            ])

    # Within-arm replicate determinism (3 arms x 3 pairs)
    for a, _, _ in ARMS:
        for r1, r2 in ((1, 2), (1, 3), (2, 3)):
            cmp_cached(a, r1, a, r2, "within_arm")
    # Cross-arm Gen-3 vs Gen-1 across all 3x3 pairs
    for r3 in REPS:
        for r1 in REPS:
            cmp_cached("Gen-3", r3, "Gen-1", r1, "cross_gen3_vs_gen1")

    # Arm-level invalid rates (pooled across 3 reps)
    arm_inv = {}
    for a, _, _ in ARMS:
        tot_inv = sum(scans[a][r]["invalid"] for r in REPS)
        tot_stp = sum(scans[a][r]["steps"] for r in REPS)
        arm_inv[a] = tot_inv / max(tot_stp, 1)

    q1 = compare_arms(data["Gen-1"], data["Gen-0"], arm_inv["Gen-1"], arm_inv["Gen-0"], STAY_TASKS)
    q2 = compare_arms(data["Gen-3"], data["Gen-1"], arm_inv["Gen-3"], arm_inv["Gen-1"], STAY_TASKS)
    q30 = compare_arms(data["Gen-3"], data["Gen-0"], arm_inv["Gen-3"], arm_inv["Gen-0"], STAY_TASKS)

    h1 = holm([q1["p1"], q2["p1"]])
    h2 = holm([q1["p2"], q2["p2"]])
    q1["p1_holm"], q2["p1_holm"] = h1[0], h1[1]
    q1["p2_holm"], q2["p2_holm"] = h2[0], h2[1]
    q1["reading"] = "not made (defect on same-text task)" if defect else reading(q1, "Gen-1", "Gen-0", len(STAY_TASKS))
    q2["reading"] = "not made (defect on same-text task)" if defect else reading(q2, "Gen-3", "Gen-1", len(STAY_TASKS))

    return data, scans, arm_inv, q1, q2, q30, det_rows, defect


def write_outputs(out: pathlib.Path, data, scans, arm_inv, q1, q2, q30, det_rows, defect: int,
                  expect_r1_commit: str, expect_commit: str) -> None:
    out.mkdir(parents=True, exist_ok=True)

    def write_csv(name, header, body):
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in row] for row in body])

    arm_totals = {}
    for a, _, _ in ARMS:
        reps_tot = [sum(data[a][r][t][s] for t in STAY_TASKS for s in BED_SEEDS) for r in REPS]
        maj_tot = sum(sum(int(data[a][r][t][s]) for r in REPS) >= 2 for t in STAY_TASKS for s in BED_SEEDS)
        all3_tot = sum(all(data[a][r][t][s] for r in REPS) for t in STAY_TASKS for s in BED_SEEDS)
        any3_tot = sum(any(data[a][r][t][s] for r in REPS) for t in STAY_TASKS for s in BED_SEEDS)
        pos_reps = [sum(data[a][r][t][s] for t in POSITION_TASKS for s in BED_SEEDS) for r in REPS]
        same_reps = [sum(data[a][r][t][s] for t in SAME_TEXT_TASKS for s in BED_SEEDS) for r in REPS]
        arm_totals[a] = {
            "replicates": reps_tot,
            "mean": sum(reps_tot) / 3.0,
            "sd": sample_sd(reps_tot),
            "pooled": sum(reps_tot),
            "majority_2of3": maj_tot,
            "all_3_solved": all3_tot,
            "any_of_3_solved": any3_tot,
            "position_17_replicates": pos_reps,
            "position_17_mean": sum(pos_reps) / 3.0,
            "same_text_10_replicates": same_reps,
            "same_text_10_mean": sum(same_reps) / 3.0,
            "invalid_share": arm_inv[a],
        }

    pt_rows = []
    for t in STAY_TASKS:
        grp = "same text" if t in SAME_TEXT_TASKS else "position"
        g0_r = [sum(data["Gen-0"][r][t].values()) for r in REPS]
        g1_r = [sum(data["Gen-1"][r][t].values()) for r in REPS]
        g3_r = [sum(data["Gen-3"][r][t].values()) for r in REPS]
        pt_rows.append([
            plan_of(t), grp, t,
            *g0_r, sum(g0_r) / 3.0,
            *g1_r, sum(g1_r) / 3.0,
            *g3_r, sum(g3_r) / 3.0,
            q1["dt_scaled"][t] / 3.0, q2["dt_scaled"][t] / 3.0, q30["dt_scaled"][t] / 3.0,
        ])
    write_csv(
        "qwen4_replicates_per_task.csv",
        ["plan", "group", "task",
         "gen0_r1", "gen0_r2", "gen0_r3", "gen0_mean",
         "gen1_r1", "gen1_r2", "gen1_r3", "gen1_mean",
         "gen3_r1", "gen3_r2", "gen3_r3", "gen3_mean",
         "mean_dt_1_0", "mean_dt_3_1", "mean_dt_3_0"],
        pt_rows,
    )

    test_rows = []
    for cname, qobj, is_prim in (("Q1_gen1_vs_gen0", q1, True), ("Q2_gen3_vs_gen1", q2, True), ("Desc_gen3_vs_gen0", q30, False)):
        test_rows.append([
            cname, len(STAY_TASKS), 3, qobj["pooled_new"], qobj["pooled_old"],
            qobj["maj_new_solved"], qobj["maj_old_solved"], qobj["nonzero"],
            qobj["mean_sum_d"], "" if defect else qobj["p1"], "" if (defect or not is_prim) else qobj["p1_holm"],
            qobj["mean_sum_l"], "" if defect else qobj["p2"], "" if (defect or not is_prim) else qobj["p2_holm"],
            qobj["maj_only_new"], qobj["maj_only_old"], "" if defect else qobj["p3"],
            qobj["pooled_only_new"], qobj["pooled_only_old"],
            qobj.get("reading", "descriptive only") if is_prim else "descriptive only",
        ])
    write_csv(
        "qwen4_replicates_tests.csv",
        ["comparison", "tasks", "replicates", "pooled_new", "pooled_old", "maj_new", "maj_old",
         "tasks_nonzero", "mean_sum_d", "p_t1", "p_t1_holm2", "mean_sum_l", "p_t2", "p_t2_holm2",
         "maj_only_new", "maj_only_old", "p_t3_maj_mcnemar", "pooled_only_new", "pooled_only_old", "reading"],
        test_rows,
    )

    write_csv(
        "qwen4_replicates_determinism.csv",
        ["pair_type", "arm_a", "arm_b", "group", "pairs", "identical", "prompt_first", "reply_first", "length_only"],
        det_rows,
    )

    rep_rows = []
    for a, _, _ in ARMS:
        for r in REPS:
            c = scans[a][r]
            rep_rows.append([
                a, r, c["replies"], c["no_label"], c["clipped"], c["invalid"], c["steps"],
                c["arith_replies"], len(c["arith_first"]), len(c["arith_any"]), " ".join(sorted(c["commits"])),
            ])
    write_csv(
        "qwen4_replicates_replies.csv",
        ["program", "replicate", "replies", "no_action_label", "clipped", "invalid", "steps",
         "arith_replies", "arith_first_reply_episodes", "arith_any_reply_episodes", "code_commit"],
        rep_rows,
    )

    def qdict(q, prim=True):
        out_q = dict(
            pooled_new=q["pooled_new"], pooled_old=q["pooled_old"],
            mean_new=q["pooled_new"] / 3.0, mean_old=q["pooled_old"] / 3.0,
            maj_new=q["maj_new_solved"], maj_old=q["maj_old_solved"],
            mean_sum_d=q["mean_sum_d"], p_t1=None if defect else q["p1"],
            mean_sum_l=q["mean_sum_l"], p_t2=None if defect else q["p2"],
            maj_only_new=q["maj_only_new"], maj_only_old=q["maj_only_old"],
            p_t3=None if defect else q["p3"],
            pooled_only_new=q["pooled_only_new"], pooled_only_old=q["pooled_only_old"],
            nonzero_tasks=q["nonzero"], up=q["up"], down=q["down"],
        )
        if prim:
            out_q["p_t1_holm2"] = None if defect else q["p1_holm"]
            out_q["p_t2_holm2"] = None if defect else q["p2_holm"]
            out_q["reading"] = q["reading"]
        return out_q

    within_rf = {
        a: [row[7] for row in det_rows if row[0] == "within_arm" and row[1].startswith(a) and row[3] == "same text"]
        for a, _, _ in ARMS
    }
    cross_rf = [row[7] for row in det_rows if row[0] == "cross_gen3_vs_gen1" and row[3] == "same text"]

    summary = {
        "outcome": "not made" if defect else "complete",
        "same_text_pairs_with_prompt_first": defect,
        "expect_r1_commit": expect_r1_commit,
        "expect_commit": expect_commit,
        "arms": arm_totals,
        "q1_gen1_vs_gen0": qdict(q1, True),
        "q2_gen3_vs_gen1": qdict(q2, True),
        "gen3_vs_gen0_raw": qdict(q30, False),
        "within_arm_same_text_reply_first": {
            a: {"pairs_each": 200, "reply_first_counts": v, "mean_pct": 100.0 * sum(v) / (3 * 200)}
            for a, v in within_rf.items()
        },
        "cross_gen3_vs_gen1_same_text_reply_first": {
            "pairs_each": 200, "n_pairs_of_runs": len(cross_rf),
            "reply_first_counts": cross_rf, "mean_pct": 100.0 * sum(cross_rf) / (len(cross_rf) * 200),
        },
    }
    (out / "qwen4_replicates_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="runs_newtasks")
    ap.add_argument("--expect-r1-commit", default=R1_DEFAULT_COMMIT)
    ap.add_argument("--expect-commit", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    for arg_name, val in (("--expect-r1-commit", a.expect_r1_commit), ("--expect-commit", a.expect_commit)):
        if not re.fullmatch(r"[0-9a-f]{40}", val):
            ap.error(f"{arg_name} must be 40 lowercase hex digits")

    out = pathlib.Path(a.out) if a.out else None
    if out is not None:
        for name in OUT_FILES:
            (out / name).unlink(missing_ok=True)

    data, scans, arm_inv, q1, q2, q30, det_rows, defect = analyse(
        pathlib.Path(a.runs), a.expect_r1_commit, a.expect_commit, out
    )
    print("## Qwen4-35B-A3B-FP8 3-replicate evaluation on 27 STAY tasks\n")
    for a_name, _, _ in ARMS:
        tots = [sum(data[a_name][r][t][s] for t in STAY_TASKS for s in BED_SEEDS) for r in REPS]
        print(f"- {a_name}: reps {tots}, mean {sum(tots)/3:.2f}/540 (SD {sample_sd(tots):.2f}), pooled {sum(tots)}/1620")
    print(f"- Q1 (Gen-1 vs Gen-0): mean sum d {q1['mean_sum_d']:+.2f}, T1 p={q1['p1']:.4f} (Holm2 {q1['p1_holm']:.4f}), "
          f"T2 p={q1['p2']:.4f} (Holm2 {q1['p2_holm']:.4f}), Maj T3 {q1['maj_only_new']}/{q1['maj_only_old']} p={q1['p3']:.4f} -> **{q1['reading']}**")
    print(f"- Q2 (Gen-3 vs Gen-1): mean sum d {q2['mean_sum_d']:+.2f}, T1 p={q2['p1']:.4f} (Holm2 {q2['p1_holm']:.4f}), "
          f"T2 p={q2['p2']:.4f} (Holm2 {q2['p2_holm']:.4f}), Maj T3 {q2['maj_only_new']}/{q2['maj_only_old']} p={q2['p3']:.4f} -> **{q2['reading']}**")
    print(f"- Same-text prompt_first defect count: {defect}")
    if out is not None:
        write_outputs(out, data, scans, arm_inv, q1, q2, q30, det_rows, defect, a.expect_r1_commit, a.expect_commit)
    if defect:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
