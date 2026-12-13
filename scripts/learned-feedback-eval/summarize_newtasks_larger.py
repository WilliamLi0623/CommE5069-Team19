"""summarize_newtasks_larger.py - tables and tests of results/learned-feedback-eval/gen2/NEWTASKS-LARGER-MODELS.md.

Gen-0, Gen-1, and Gen-3 across the 27 Meta-World STAY tasks on Qwen3.8-27B-FP8 and Qwen4-35B-A3B-FP8 (20 layouts per
task, 540 paired episodes per arm). All three arms record the registration CODE_COMMIT.

    python summarize_newtasks_larger.py --runs runs_newtasks --models qwen3.8-27b,qwen4-35b \
        --expect-commit <40 hex digits> [--out DIR]

Co-primary questions (per model, never pooled):
  Q1  Gen-1 against Gen-0 across all 27 STAY tasks (T1 task-level primary, T2 layout-level, T3 McNemar; Holm over --models)
  Q2  Gen-3 against Gen-1 across all 27 STAY tasks (T1 task-level primary, T2 layout-level, T3 McNemar; Holm over --models)
Also prints a descriptive 4-comparison Holm adjustment over {Q1, Q2} x {models}.

Same-text guard (Gen-3 vs Gen-1 on the 10 reach/grasp/insert/hold tasks): prompt_first > 0 is a DEFECT
(outcome = "not made", exit 1); reply_first > 0 is allowed and reported as measured run-to-run variation.
"""
import argparse
import collections
import csv
import json
import pathlib
import re
import sys

from newtasks_bed import (BED_GROUPS, BED_SEEDS, FROZEN_SNAPSHOT, GATE_FAIL, plan_of)
from summarize_gen2 import SHA, holm, load, mcnemar
from summarize_models import scan

MODELS = [("Qwen3.8-27B-FP8", "qwen3.8-27b"), ("Qwen4-35B-A3B-FP8", "qwen4-35b")]
GEN3_SHA = "3450d61bfd17"
ALPHA = 0.05
MIN_NONZERO = 6
MAX_INVALID = 0.05
STAY_TASKS = [t for ts in BED_GROUPS.values() for t in ts if t != "dial-turn"]
GATE_FAIL_STICKY = {"pick-out-of-hole", "plate-slide-back", "plate-slide-back-side"}
SAME_TEXT_TASKS = [
    "reach-wall", "bin-picking", "shelf-place", "pick-out-of-hole", "peg-insert-side",
    "push-back", "sweep", "sweep-into", "plate-slide-back", "plate-slide-back-side",
]
POSITION_TASKS = [t for t in STAY_TASKS if t not in SAME_TEXT_TASKS]
KINDS = ["same", "prompt", "reply", "length"]
OUT_FILES = [
    "newtasks_larger_summary.json",
    "newtasks_larger_per_task.csv",
    "newtasks_larger_tests.csv",
    "newtasks_larger_episodes.csv",
    "newtasks_larger_replies.csv",
]


def sign(x):
    return (x > 0) - (x < 0)


def flip_p(diffs):
    """(sum of diffs, exact two-sided sign-flip p): P(|sum of randomly signed diffs| >= |observed sum|)."""
    observed = sum(diffs)
    dist = {0: 1}
    for d in diffs:
        if d:
            nxt = collections.Counter()
            for tot, count in dist.items():
                nxt[tot + d] += count
                nxt[tot - d] += count
            dist = nxt
    hits = sum(c for tot, c in dist.items() if abs(tot) >= abs(observed))
    return observed, hits / sum(dist.values())


def task_diffs(new, old, tasks):
    out = {}
    for t in tasks:
        seeds = set(new[t]) & set(old[t])
        out[t] = sum(new[t][s] for s in seeds) - sum(old[t][s] for s in seeds)
    return out


def layout_diffs(new, old, tasks):
    seeds = sorted(set.intersection(*[set(d[t]) for d in (new, old) for t in tasks]))
    return {s: sum(new[t][s] for t in tasks) - sum(old[t][s] for t in tasks) for s in seeds}


def without_pairs(d, tasks, pairs):
    return {t: {s: ok for s, ok in d[t].items() if (t, s) not in pairs} for t in tasks}


def total(d, tasks):
    return sum(sum(d[t].values()) for t in tasks)


def run_dirs(root, task):
    out = {}
    for run in sorted((pathlib.Path(root) / "facts" / f"llf-metaworld-{task}-v2").glob("run_*")):
        with open(run / "summary.json", encoding="utf-8") as f:
            out[json.load(f)["seed"]] = run
    return out


def exchanges(run):
    out = []
    with open(run / "steps.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if not isinstance(r, dict):
                raise ValueError("a line of steps.jsonl is not an object")
            if r.get("prompt") is not None:
                out.append((r["prompt"], r.get("raw_reply")))
    return out


def first_difference(a, b):
    for (pa, ra), (pb, rb) in zip(a, b):
        if pa != pb:
            return "prompt"
        if ra != rb:
            return "reply"
    return "same" if len(a) == len(b) else "length"


def commit_problems(root, label, arm_name, expect, tasks, problems):
    other = collections.Counter()
    for task in tasks:
        for run in run_dirs(root, task).values():
            try:
                with open(run / "meta.json", encoding="utf-8") as f:
                    got = json.load(f).get("code_commit")
            except (OSError, ValueError):
                got = "unreadable meta.json"
            if got != expect:
                other[str(got)] += 1
    for got, n in sorted(other.items()):
        problems.append(f"{label} {arm_name}: {n} episodes record code_commit {got}, expected {expect}")


def episode_table(models, roots3, roots1, gen3_data, gen1_data, tasks, problems):
    rows = []
    for label, tag in models:
        for task in tasks:
            kinds = collections.Counter()
            d3, d1 = run_dirs(roots3[tag], task), run_dirs(roots1[tag], task)
            for s in BED_SEEDS:
                pair = []
                for name, d in (("Gen-3", d3), ("Gen-1", d1)):
                    try:
                        ex = exchanges(d[s])
                    except (OSError, ValueError, KeyError) as e:
                        problems.append(f"{label} {name} {task} seed {s}: steps.jsonl not readable ({type(e).__name__})")
                        continue
                    if not ex:
                        problems.append(f"{label} {name} {task} seed {s}: no step with a prompt")
                        continue
                    pair.append(ex)
                if len(pair) == 2:
                    kinds[first_difference(pair[0], pair[1])] += 1
            g3, g1 = gen3_data[tag][task], gen1_data[tag][task]
            only3 = sum(1 for s in BED_SEEDS if g3[s] and not g1[s])
            only1 = sum(1 for s in BED_SEEDS if g1[s] and not g3[s])
            group = "same text" if task in SAME_TEXT_TASKS else "position"
            rows.append([label, tag, task, group] + [kinds[k] for k in KINDS] + [only3, only1])
    return rows


def compare_pair(new, old, c_new, c_old, tasks):
    dt = task_diffs(new, old, tasks)
    dl = layout_diffs(new, old, tasks)
    sum_d, p1 = flip_p(list(dt.values()))
    sum_l, p2 = flip_p(list(dl.values()))
    pairs, only_new, only_old, p3 = mcnemar(new, old, tasks)
    drop_f = c_new["arith_first"] | c_old["arith_first"]
    drop_a = c_new["arith_any"] | c_old["arith_any"]
    nf, of = without_pairs(new, tasks, drop_f), without_pairs(old, tasks, drop_f)
    na, oa = without_pairs(new, tasks, drop_a), without_pairs(old, tasks, drop_a)
    return dict(
        dt=dt, dl=dl, sum_d=sum_d, p1=p1, sum_l=sum_l, p2=p2,
        pairs=pairs, only_new=only_new, only_old=only_old, p3=p3,
        x=total(new, tasks), y=total(old, tasks),
        nonzero=sum(1 for v in dt.values() if v),
        up=sum(1 for v in dt.values() if v > 0),
        down=sum(1 for v in dt.values() if v < 0),
        any_success=sum(1 for t in tasks if sum(new[t].values()) + sum(old[t].values())),
        any_new=sum(1 for t in tasks if sum(new[t].values())),
        any_old=sum(1 for t in tasks if sum(old[t].values())),
        inv_new=c_new["invalid"] / max(c_new["steps"], 1),
        inv_old=c_old["invalid"] / max(c_old["steps"], 1),
        dropped_first=len(drop_f), x_df=total(nf, tasks), y_df=total(of, tasks),
        pairs_df=mcnemar(nf, of, tasks)[0],
        dropped_any=len(drop_a), x_da=total(na, tasks), y_da=total(oa, tasks),
        pairs_da=mcnemar(na, oa, tasks)[0],
    )


def reading(comp, new_name, old_name, n_tasks):
    invalid = max(comp["inv_new"], comp["inv_old"]) > MAX_INVALID
    if comp["nonzero"] < MIN_NONZERO:
        return (f"floor rule: only {comp['nonzero']} tasks have d_t != 0 (fewer than {MIN_NONZERO}); the tests are "
                "listed without a reading" + (f" (invalid replies are also above {MAX_INVALID:.0%} of the steps in "
                                              "an arm)" if invalid else ""))
    if invalid:
        return f"invalid replies above {MAX_INVALID:.0%} of the steps in an arm: the tests are listed without a reading"
    if all(p >= ALPHA for p in (comp["p1"], comp["p2"], comp["p3"])):
        return "no difference shown"
    same = len({sign(comp["sum_d"]), sign(comp["sum_l"]), sign(comp["only_new"] - comp["only_old"])}) == 1 and comp["sum_d"] != 0
    if max(comp["p1"], comp["p1_holm"], comp["p2"], comp["p2_holm"], comp["p3"]) < ALPHA and same:
        more = "more" if comp["sum_d"] > 0 else "fewer"
        equal = n_tasks - comp["nonzero"]
        return (f"established: on these {n_tasks} tasks (dial-turn removed in the earlier readiness check) {new_name} solved "
                f"{comp['x']} of {comp['pairs']} episodes against {comp['y']} for {old_name} (T1, T2 below 0.05 raw and "
                f"after Holm, T3 below 0.05); the {new_name} text solved {more}. {new_name} solved more episodes on "
                f"{comp['up']} tasks and fewer on {comp['down']} tasks ({equal} tasks equal). This says nothing about other tasks.")
    return "not established"


def not_made(reasons, out):
    print("## PROBLEMS\n")
    for line in reasons:
        print("- " + line)
    print("\nOutcome: NOT MADE (see the problems above; nothing is decided).")
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "newtasks_larger_summary.json", "w", encoding="utf-8") as f:
            json.dump(dict(outcome="not made", reasons=reasons[:50], gen3_sha=GEN3_SHA), f, indent=2)
    raise SystemExit(1)


def analyse(runs, wanted, tasks, expect_commit, out):
    runs = pathlib.Path(runs)
    problems = []
    arms = {tag: {} for _, tag in wanted}
    roots = {tag: {} for _, tag in wanted}
    sha_map = {"Gen-0": SHA["Gen-0"], "Gen-1": SHA["Gen-1"], "Gen-3": GEN3_SHA}
    suffix_map = {"Gen-0": "gen0", "Gen-1": "gen1", "Gen-3": "gen3"}
    for label, tag in wanted:
        for arm_name, suf in suffix_map.items():
            roots[tag][arm_name] = runs / f"{tag}-{suf}"
            arms[tag][arm_name] = load(roots[tag][arm_name], tasks, BED_SEEDS, sha_map[arm_name], problems, False)

    if problems or not all(t in arms[tag][arm] for _, tag in wanted for arm in suffix_map for t in tasks):
        not_made(problems or ["a run root is incomplete"], out)

    for label, tag in wanted:
        for arm_name in ("Gen-0", "Gen-1", "Gen-3"):
            commit_problems(roots[tag][arm_name], label, arm_name, expect_commit, tasks, problems)

    roots3 = {tag: roots[tag]["Gen-3"] for _, tag in wanted}
    roots1 = {tag: roots[tag]["Gen-1"] for _, tag in wanted}
    gen3_data = {tag: arms[tag]["Gen-3"] for _, tag in wanted}
    gen1_data = {tag: arms[tag]["Gen-1"] for _, tag in wanted}
    ep_rows = episode_table(wanted, roots3, roots1, gen3_data, gen1_data, tasks, problems)
    if problems:
        not_made(problems, out)

    defect = sum(er[5] for er in ep_rows if er[3] == "same text")
    rows = []
    for label, tag in wanted:
        g0, g1, g3 = arms[tag]["Gen-0"], arms[tag]["Gen-1"], arms[tag]["Gen-3"]
        c0 = scan(roots[tag]["Gen-0"], tasks)
        c1 = scan(roots[tag]["Gen-1"], tasks)
        c3 = scan(roots[tag]["Gen-3"], tasks)
        q1 = compare_pair(g1, g0, c1, c0, tasks)
        q2 = compare_pair(g3, g1, c3, c1, tasks)
        q30 = compare_pair(g3, g0, c3, c0, tasks)
        same_reply_first = sum(er[6] for er in ep_rows if er[1] == tag and er[3] == "same text")
        rows.append(dict(
            model=label, tag=tag, gen0=g0, gen1=g1, gen3=g3,
            c0=c0, c1=c1, c3=c3, q1=q1, q2=q2, q30=q30,
            same_reply_first=same_reply_first,
        ))

    # Co-primary Holm separately for Q1 and Q2 over --models; descriptive 4-comparison Holm over {Q1, Q2} x {models}.
    q1_h1, q1_h2 = holm([r["q1"]["p1"] for r in rows]), holm([r["q1"]["p2"] for r in rows])
    q2_h1, q2_h2 = holm([r["q2"]["p1"] for r in rows]), holm([r["q2"]["p2"] for r in rows])
    joint_h1 = holm([r["q1"]["p1"] for r in rows] + [r["q2"]["p1"] for r in rows])
    joint_h2 = holm([r["q1"]["p2"] for r in rows] + [r["q2"]["p2"] for r in rows])
    n_m = len(rows)
    for i, r in enumerate(rows):
        r["q1"]["p1_holm"], r["q1"]["p2_holm"] = q1_h1[i], q1_h2[i]
        r["q2"]["p1_holm"], r["q2"]["p2_holm"] = q2_h1[i], q2_h2[i]
        r["q1"]["p1_holm_joint"], r["q1"]["p2_holm_joint"] = joint_h1[i], joint_h2[i]
        r["q2"]["p1_holm_joint"], r["q2"]["p2_holm_joint"] = joint_h1[n_m + i], joint_h2[n_m + i]
        r["family"] = n_m
        r["q1"]["reading"] = "not made (defect on same-text task)" if defect else reading(r["q1"], "Gen-1", "Gen-0", len(tasks))
        r["q2"]["reading"] = "not made (defect on same-text task)" if defect else reading(r["q2"], "Gen-3", "Gen-1", len(tasks))
    return rows, ep_rows, defect


def report(rows, ep_rows, defect, tasks):
    n_seeds = len(BED_SEEDS)
    print(f"## Larger models on 27 external tasks (facts; {len(tasks)} tasks x {n_seeds} seeds = {len(tasks) * n_seeds} episodes per arm)\n")
    for r in rows:
        print(f"### {r['model']}\n")
        print(f"- Q1 (Gen-1 vs Gen-0): Gen-0 {r['q1']['y']}/{r['q1']['pairs']}, Gen-1 {r['q1']['x']}/{r['q1']['pairs']}, "
              f"{r['q1']['nonzero']} nonzero ({r['q1']['up']} up, {r['q1']['down']} down)")
        print(f"- Q2 (Gen-3 vs Gen-1): Gen-1 {r['q2']['y']}/{r['q2']['pairs']}, Gen-3 {r['q2']['x']}/{r['q2']['pairs']}, "
              f"{r['q2']['nonzero']} nonzero ({r['q2']['up']} up, {r['q2']['down']} down)")
        print("\n(* = fails old gate bench_all_seeds1-100.txt; + = snapshot in mw_results/frozen at f3e39d1. "
              "In bench_all_startpose_sticky.txt, these bed tasks fail the gate: " + ", ".join(sorted(GATE_FAIL_STICKY)) + ".)")
        print("\n| Plan | Task | Group | Gen-0 | Gen-1 | Gen-3 | d_t (1-0) | d_t (3-1) |\n"
              "|---|---|---|---:|---:|---:|---:|---:|")
        for g, ts in BED_GROUPS.items():
            for t in [x for x in ts if x in tasks]:
                grp = "same text" if t in SAME_TEXT_TASKS else "position"
                mark = ("*" if t in GATE_FAIL else "") + ("+" if t in FROZEN_SNAPSHOT else "")
                print(f"| {g} | {t}{mark} | {grp} | {sum(r['gen0'][t].values())}/{n_seeds} | "
                      f"{sum(r['gen1'][t].values())}/{n_seeds} | {sum(r['gen3'][t].values())}/{n_seeds} | "
                      f"{r['q1']['dt'][t]:+d} | {r['q2']['dt'][t]:+d} |")
        print("\n| Plan / Subset | tasks | Gen-0 | Gen-1 | Gen-3 | sum d_t (1-0) | sum d_t (3-1) |\n"
              "|---|---:|---:|---:|---:|---:|---:|")
        for g, ts in BED_GROUPS.items():
            sub = [x for x in ts if x in tasks]
            if sub:
                p = n_seeds * len(sub)
                print(f"| {g} | {len(sub)} | {total(r['gen0'], sub)}/{p} | {total(r['gen1'], sub)}/{p} | "
                      f"{total(r['gen3'], sub)}/{p} | {sum(r['q1']['dt'][t] for t in sub):+d} | "
                      f"{sum(r['q2']['dt'][t] for t in sub):+d} |")
        for grp_name, sub in (("position (17)", POSITION_TASKS), ("same text (10)", SAME_TEXT_TASKS)):
            p = n_seeds * len(sub)
            print(f"| subset: {grp_name} | {len(sub)} | {total(r['gen0'], sub)}/{p} | {total(r['gen1'], sub)}/{p} | "
                  f"{total(r['gen3'], sub)}/{p} | {sum(r['q1']['dt'][t] for t in sub):+d} | "
                  f"{sum(r['q2']['dt'][t] for t in sub):+d} |")
        print(f"| **all** | {len(tasks)} | {r['q1']['y']}/{r['q1']['pairs']} | {r['q1']['x']}/{r['q1']['pairs']} | "
              f"{r['q2']['x']}/{r['q2']['pairs']} | {r['q1']['sum_d']:+d} | {r['q2']['sum_d']:+d} |\n")
        if not defect:
            for qlabel, q in (("Q1 (Gen-1 vs Gen-0)", r["q1"]), ("Q2 (Gen-3 vs Gen-1)", r["q2"])):
                print(f"- {qlabel}: T1 sum {q['sum_d']:+d}, p = {q['p1']:.4f} (Holm {r['family']}: {q['p1_holm']:.4f}; "
                      f"joint {2 * r['family']}: {q['p1_holm_joint']:.4f}); T2 sum {q['sum_l']:+d}, p = {q['p2']:.4f} "
                      f"(Holm {r['family']}: {q['p2_holm']:.4f}; joint {2 * r['family']}: {q['p2_holm_joint']:.4f}); "
                      f"T3 {q['only_new']}/{q['only_old']}, p = {q['p3']:.4f} -> **{q['reading']}**")
            q30 = r["q30"]
            print(f"- Descriptive Gen-3 vs Gen-0: {q30['x']} vs {q30['y']} of {q30['pairs']} "
                  f"(only Gen-3 {q30['only_new']}, only Gen-0 {q30['only_old']}; raw T1 p = {q30['p1']:.4f}, "
                  f"T2 p = {q30['p2']:.4f}, T3 p = {q30['p3']:.4f})")
        for arm_name, c in (("Gen-0", r["c0"]), ("Gen-1", r["c1"]), ("Gen-3", r["c3"])):
            print(f"  - {arm_name}: {c['replies']} replies, {c['no_label']} no-label, {c['clipped']} clipped, "
                  f"{c['invalid']} invalid ({c['invalid'] / max(c['steps'], 1):.4f}), arith {c['arith_replies']} "
                  f"({len(c['arith_first'])} first, {len(c['arith_any'])} any); commit {', '.join(sorted(c['commits']))}")
        print(f"- Same-text reply-first episodes (Gen-3 vs Gen-1): {r['same_reply_first']} of {n_seeds * len(SAME_TEXT_TASKS)}\n")

    print("### Episode comparison: Gen-3 against Gen-1\n")
    for r in rows:
        for grp in ("same text", "position"):
            sub = [er for er in ep_rows if er[1] == r["tag"] and er[3] == grp]
            tot = [sum(er[i] for er in sub) for i in range(4, 10)]
            print(f"- {r['model']}, {grp} ({len(sub)} tasks, {n_seeds * len(sub)} pairs): identical {tot[0]}, "
                  f"prompt first {tot[1]}, reply first {tot[2]}, length only {tot[3]}; "
                  f"solved Gen-3 only {tot[4]}, Gen-1 only {tot[5]}")
    print(f"\n- Same-text tasks whose first difference is in the prompt: {defect}" + ("  **DEFECT**" if defect else ""))


def write_outputs(out, rows, ep_rows, defect, tasks, expect_commit):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def write_csv(name, header, body):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in row] for row in body])

    write_csv(
        "newtasks_larger_per_task.csv",
        ["model", "plan", "group", "task", "gen0_successes", "gen1_successes", "gen3_successes",
         "d_t_1_0", "only_gen1_vs_0", "only_gen0_vs_1", "d_t_3_1", "only_gen3_vs_1", "only_gen1_vs_3", "pairs"],
        [[r["model"], plan_of(t), "same text" if t in SAME_TEXT_TASKS else "position", t,
          sum(r["gen0"][t].values()), sum(r["gen1"][t].values()), sum(r["gen3"][t].values()),
          r["q1"]["dt"][t], *mcnemar(r["gen1"], r["gen0"], [t])[1:3],
          r["q2"]["dt"][t], *mcnemar(r["gen3"], r["gen1"], [t])[1:3], len(BED_SEEDS)]
         for r in rows for t in tasks],
    )
    test_rows = []
    for r in rows:
        for qname, q in (("Q1_gen1_vs_gen0", r["q1"]), ("Q2_gen3_vs_gen1", r["q2"])):
            test_rows.append([
                r["model"], qname, len(tasks), q["pairs"], q["x"], q["y"], q["any_success"], q["nonzero"],
                q["sum_d"], "" if defect else q["p1"], "" if defect else q["p1_holm"],
                "" if defect else q["p1_holm_joint"], len(q["dl"]), q["sum_l"],
                "" if defect else q["p2"], "" if defect else q["p2_holm"],
                "" if defect else q["p2_holm_joint"], q["only_new"], q["only_old"],
                "" if defect else q["p3"], r["family"], q["reading"],
            ])
    write_csv(
        "newtasks_larger_tests.csv",
        ["model", "comparison", "tasks", "pairs", "new_successes", "old_successes", "tasks_any_success",
         "tasks_nonzero", "sum_d", "p_t1", "p_t1_holm", "p_t1_holm_joint", "layouts", "sum_layout_differences",
         "p_t2", "p_t2_holm", "p_t2_holm_joint", "only_new", "only_old", "p_t3_mcnemar", "family_size", "reading"],
        test_rows,
    )
    write_csv(
        "newtasks_larger_episodes.csv",
        ["model", "task", "group", "identical", "prompt_first", "reply_first", "length_only",
         "solved_gen3_only", "solved_gen1_only"],
        [[er[0], er[2], er[3], er[4], er[5], er[6], er[7], er[8], er[9]] for er in ep_rows],
    )
    write_csv(
        "newtasks_larger_replies.csv",
        ["model", "program", "replies", "no_action_label", "clipped", "invalid", "steps",
         "arith_replies", "arith_first_reply_episodes", "arith_any_reply_episodes", "code_commit"],
        [[r["model"], g, c["replies"], c["no_label"], c["clipped"], c["invalid"], c["steps"],
          c["arith_replies"], len(c["arith_first"]), len(c["arith_any"]), " ".join(sorted(c["commits"]))]
         for r in rows for g, c in (("Gen-0", r["c0"]), ("Gen-1", r["c1"]), ("Gen-3", r["c3"]))],
    )

    def qdict(q):
        return dict(
            new=q["x"], old=q["y"], pairs=q["pairs"], sum_d=q["sum_d"],
            p_t1=None if defect else q["p1"], p_t1_holm=None if defect else q["p1_holm"],
            p_t1_holm_joint=None if defect else q["p1_holm_joint"],
            sum_l=q["sum_l"], p_t2=None if defect else q["p2"], p_t2_holm=None if defect else q["p2_holm"],
            p_t2_holm_joint=None if defect else q["p2_holm_joint"],
            only_new=q["only_new"], only_old=q["only_old"], p_t3=None if defect else q["p3"],
            arith_free_first=dict(pairs=q["pairs_df"], new=q["x_df"], old=q["y_df"]),
            arith_free_any=dict(pairs=q["pairs_da"], new=q["x_da"], old=q["y_da"]),
            reading=q["reading"],
        )

    summary = dict(
        outcome="not made" if defect else "complete",
        same_text_pairs_with_prompt_first=defect,
        expect_commit=expect_commit,
        gen3_sha=GEN3_SHA,
        family=[r["tag"] for r in rows],
        models={
            r["tag"]: dict(
                gen0=r["q1"]["y"], gen1=r["q1"]["x"], gen3=r["q2"]["x"],
                q1_gen1_vs_gen0=qdict(r["q1"]),
                q2_gen3_vs_gen1=qdict(r["q2"]),
                gen3_vs_gen0_raw=dict(
                    sum_d=r["q30"]["sum_d"], p_t1=None if defect else r["q30"]["p1"],
                    p_t2=None if defect else r["q30"]["p2"], p_t3=None if defect else r["q30"]["p3"],
                    only_gen3=r["q30"]["only_new"], only_gen0=r["q30"]["only_old"],
                ),
                same_text_reply_first_pairs=r["same_reply_first"],
                position_subset=dict(
                    gen0=total(r["gen0"], POSITION_TASKS),
                    gen1=total(r["gen1"], POSITION_TASKS),
                    gen3=total(r["gen3"], POSITION_TASKS),
                ),
                same_text_subset=dict(
                    gen0=total(r["gen0"], SAME_TEXT_TASKS),
                    gen1=total(r["gen1"], SAME_TEXT_TASKS),
                    gen3=total(r["gen3"], SAME_TEXT_TASKS),
                ),
                invalid_steps={
                    "gen0": [r["c0"]["invalid"], r["c0"]["steps"]],
                    "gen1": [r["c1"]["invalid"], r["c1"]["steps"]],
                    "gen3": [r["c3"]["invalid"], r["c3"]["steps"]],
                },
            )
            for r in rows
        },
    )
    with open(out / "newtasks_larger_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="runs_newtasks")
    ap.add_argument("--models", required=True, help="comma-separated Holm family tags: qwen3.8-27b,qwen4-35b")
    ap.add_argument("--tasks", default=None, help="must equal the 27 STAY tasks if given")
    ap.add_argument("--expect-commit", required=True, help="40-hex CODE_COMMIT recorded in all three arms")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.tasks is not None and re.split(r"[+,]", a.tasks) != STAY_TASKS:
        print("--tasks: only the 27 STAY tasks are accepted, in order: " + "+".join(STAY_TASKS), file=sys.stderr)
        raise SystemExit(2)
    tags = a.models.split(",")
    unknown = [t for t in tags if t not in [tag for _, tag in MODELS]]
    if unknown or len(set(tags)) != len(tags):
        print(f"--models: unknown or repeated tag in {tags}", file=sys.stderr)
        raise SystemExit(2)
    if not re.fullmatch(r"[0-9a-f]{40}", a.expect_commit):
        ap.error("--expect-commit must be 40 lowercase hex digits")

    tasks = list(STAY_TASKS)
    out = pathlib.Path(a.out) if a.out else None
    if out is not None:
        for name in OUT_FILES:
            (out / name).unlink(missing_ok=True)

    wanted = [m for m in MODELS if m[1] in tags]
    print(f"Holm family (--models): {', '.join(tag for _, tag in wanted)}")
    print(f"Tasks ({len(tasks)}, STAY list): {'+'.join(tasks)}\n")
    rows, ep_rows, defect = analyse(a.runs, wanted, tasks, a.expect_commit, out)
    report(rows, ep_rows, defect, tasks)
    if out is not None:
        write_outputs(out, rows, ep_rows, defect, tasks, a.expect_commit)
    if defect:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
