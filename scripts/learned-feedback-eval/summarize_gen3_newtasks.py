"""summarize_gen3_newtasks.py - tables and tests of results/learned-feedback-eval/gen2/GEN3-NEWTASKS.md.

Gen-3 against stored Gen-1 (and descriptively against stored Gen-0) on the 27 Meta-World STAY tasks of
EXTENSION-NEWTASKS.md, 20 layouts per task (540 paired episodes per model and arm).

    python summarize_gen3_newtasks.py --runs runs_newtasks --models qwen3.5-9b,gemma-4-e4b \
        --expect-commit <40 hex digits> [--out DIR]
    python summarize_gen3_newtasks.py --runs runs_newtasks --references-only

Primary comparison (per model, never pooled): Gen-3 vs. stored Gen-1 across all 27 STAY tasks.
  T1  task level (primary): d_t = successes(Gen-3) - successes(Gen-1) per task; exact two-sided sign-flip test
  T2  layout level: per seed (one seed per layout), tasks solved under Gen-3 minus Gen-1; exact two-sided sign-flip
  T3  exact two-sided McNemar over all (task, seed) pairs
Holm over --models, separately for T1 and T2; T3 stays raw.

Same-text defect guard: 10 of the 27 STAY tasks use hold-plan/reach/grasp/insert plans and never enter a position
stage; Gen-3's text equals Gen-1's at every step on those tasks. If any episode pair on those 10 tasks differs first
in the prompt, no reading is made (outcome = "not made", exit status 1).
"""
import argparse
import collections
import csv
import json
import pathlib
import re
import sys

from newtasks_bed import (BED_GROUPS, BED_SEEDS, FROZEN_SNAPSHOT, GATE_FAIL, MODELS, plan_of)
from summarize_gen2 import SHA, holm, load, mcnemar
from summarize_models import scan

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
REF_COUNTS = {
    "qwen3.5-9b": {"Gen-0": 187, "Gen-1": 235},
    "gemma-4-e4b": {"Gen-0": 141, "Gen-1": 165},
}
KINDS = ["same", "prompt", "reply", "length"]
OUT_FILES = [
    "gen3_newtasks_summary.json",
    "gen3_newtasks_per_task.csv",
    "gen3_newtasks_tests.csv",
    "gen3_newtasks_episodes.csv",
    "gen3_newtasks_replies.csv",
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
    """{task: successes(new) - successes(old)} over the seeds both hold."""
    out = {}
    for t in tasks:
        seeds = set(new[t]) & set(old[t])
        out[t] = sum(new[t][s] for s in seeds) - sum(old[t][s] for s in seeds)
    return out


def layout_diffs(new, old, tasks):
    """{seed: tasks solved under new minus tasks solved under old}, over the seeds every task holds in both arms."""
    seeds = sorted(set.intersection(*[set(d[t]) for d in (new, old) for t in tasks]))
    return {s: sum(new[t][s] for t in tasks) - sum(old[t][s] for t in tasks) for s in seeds}


def without_pairs(d, tasks, pairs):
    return {t: {s: ok for s, ok in d[t].items() if (t, s) not in pairs} for t in tasks}


def total(d, tasks):
    return sum(sum(d[t].values()) for t in tasks)


def run_dirs(root, task):
    """{seed: run directory} of one task under <root>/facts."""
    out = {}
    for run in sorted((pathlib.Path(root) / "facts" / f"llf-metaworld-{task}-v2").glob("run_*")):
        with open(run / "summary.json", encoding="utf-8") as f:
            out[json.load(f)["seed"]] = run
    return out


def exchanges(run):
    """[(prompt, raw_reply)] for steps that have a prompt, in order."""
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
    """Classify the first difference between two episodes: 'prompt', 'reply', 'length', or 'same'."""
    for (pa, ra), (pb, rb) in zip(a, b):
        if pa != pb:
            return "prompt"
        if ra != rb:
            return "reply"
    return "same" if len(a) == len(b) else "length"


def commit_problems(root, label, expect, tasks, problems):
    """Verify every Gen-3 episode meta.json records the registered code commit."""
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
        problems.append(f"{label} Gen-3: {n} episodes record code_commit {got}, expected {expect}")


def episode_table(models, roots3, roots1, gen3_data, gen1_data, tasks, problems):
    """Compare Gen-3 vs Gen-1 exchanges on every (model, task, seed)."""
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


def reading(r, n_tasks):
    """Pre-registered reading rule for Gen-3 vs Gen-1 (Amendment 1 H6 precedence)."""
    invalid = max(r["inv_gen3"], r["inv_gen1"]) > MAX_INVALID
    if r["nonzero"] < MIN_NONZERO:
        return (f"floor rule: only {r['nonzero']} tasks have d_t != 0 (fewer than {MIN_NONZERO}); the tests are "
                "listed without a reading" + (f" (invalid replies are also above {MAX_INVALID:.0%} of the steps in "
                                              "an arm)" if invalid else ""))
    if invalid:
        return f"invalid replies above {MAX_INVALID:.0%} of the steps in an arm: the tests are listed without a reading"
    if all(p >= ALPHA for p in (r["p1"], r["p2"], r["p3"])):
        return "no difference shown"
    same = len({sign(r["sum_d"]), sign(r["sum_l"]), sign(r["only_gen3"] - r["only_gen1"])}) == 1 and r["sum_d"] != 0
    if max(r["p1"], r["p1_holm"], r["p2"], r["p2_holm"], r["p3"]) < ALPHA and same:
        more = "more" if r["sum_d"] > 0 else "fewer"
        equal = n_tasks - r["nonzero"]
        return (f"established: on these {n_tasks} tasks (dial-turn removed in the earlier readiness check) Gen-3 solved "
                f"{r['x']} of {r['pairs']} episodes against {r['y']} for Gen-1 (T1, T2 below 0.05 raw and after Holm, "
                f"T3 below 0.05); the Gen-3 text solved {more}. Gen-3 solved more episodes on {r['up']} tasks and "
                f"fewer on {r['down']} tasks ({equal} tasks equal). This says nothing about other tasks.")
    return "not established"


def not_made(reasons, out):
    print("## PROBLEMS\n")
    for line in reasons:
        print("- " + line)
    print("\nOutcome: NOT MADE (see the problems above; nothing is decided).")
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "gen3_newtasks_summary.json", "w", encoding="utf-8") as f:
            json.dump(dict(outcome="not made", reasons=reasons[:50], gen3_sha=GEN3_SHA), f, indent=2)
    raise SystemExit(1)


def analyse(runs, wanted, tasks, expect_commit, out):
    runs = pathlib.Path(runs)
    problems = []
    gen0, gen1, gen3 = {}, {}, {}
    roots0, roots1, roots3 = {}, {}, {}
    for _, tag in wanted:
        roots0[tag] = runs / f"{tag}-gen0"
        roots1[tag] = runs / f"{tag}-gen1"
        roots3[tag] = runs / f"{tag}-gen3"
        gen0[tag] = load(roots0[tag], tasks, BED_SEEDS, SHA["Gen-0"], problems, False)
        gen1[tag] = load(roots1[tag], tasks, BED_SEEDS, SHA["Gen-1"], problems, False)
        gen3[tag] = load(roots3[tag], tasks, BED_SEEDS, GEN3_SHA, problems, False)

    if problems or not all(t in d[tag] for d in (gen0, gen1, gen3) for _, tag in wanted for t in tasks):
        not_made(problems or ["a run root is incomplete"], out)

    ref_bad = []
    for label, tag in wanted:
        g0_raw, g1_raw = total(gen0[tag], tasks), total(gen1[tag], tasks)
        want0, want1 = REF_COUNTS[tag]["Gen-0"], REF_COUNTS[tag]["Gen-1"]
        print(f"Reference {label}: Gen-0 {g0_raw} (registered {want0}), Gen-1 {g1_raw} (registered {want1})")
        if g0_raw != want0 or g1_raw != want1:
            ref_bad.append(f"{label}: got Gen-0 {g0_raw}, Gen-1 {g1_raw}; expected {want0}, {want1}")
    if ref_bad:
        print("\nFAIL: stored runs do not reproduce registered reference counts:")
        for line in ref_bad:
            print("- " + line)
        raise SystemExit(1)
    print("References reproduced.\n")

    for label, tag in wanted:
        commit_problems(roots3[tag], label, expect_commit, tasks, problems)
    ep_rows = episode_table(wanted, roots3, roots1, gen3, gen1, tasks, problems)
    if problems:
        not_made(problems, out)

    defect = sum(r[5] for r in ep_rows if r[3] == "same text")
    rows = []
    for label, tag in wanted:
        g0, g1, g3 = gen0[tag], gen1[tag], gen3[tag]
        c0 = scan(roots0[tag], tasks)
        c1 = scan(roots1[tag], tasks)
        c3 = scan(roots3[tag], tasks)

        dt_31 = task_diffs(g3, g1, tasks)
        dl_31 = layout_diffs(g3, g1, tasks)
        sum_d, p1 = flip_p(list(dt_31.values()))
        sum_l, p2 = flip_p(list(dl_31.values()))
        pairs, only31_3, only31_1, p3 = mcnemar(g3, g1, tasks)

        # Descriptive Gen-3 vs Gen-0 across the 27 tasks
        dt_30 = task_diffs(g3, g0, tasks)
        dl_30 = layout_diffs(g3, g0, tasks)
        sum_d30, p1_30 = flip_p(list(dt_30.values()))
        sum_l30, p2_30 = flip_p(list(dl_30.values()))
        _, only30_3, only30_0, p3_30 = mcnemar(g3, g0, tasks)

        drop_first = c3["arith_first"] | c1["arith_first"]
        drop_any = c3["arith_any"] | c1["arith_any"]
        g3_df, g1_df = without_pairs(g3, tasks, drop_first), without_pairs(g1, tasks, drop_first)
        g3_da, g1_da = without_pairs(g3, tasks, drop_any), without_pairs(g1, tasks, drop_any)

        rows.append(dict(
            model=label, tag=tag, gen0=g0, gen1=g1, gen3=g3,
            c0=c0, c1=c1, c3=c3,
            dt_31=dt_31, dl_31=dl_31, sum_d=sum_d, p1=p1, sum_l=sum_l, p2=p2,
            pairs=pairs, only_gen3=only31_3, only_gen1=only31_1, p3=p3,
            x=total(g3, tasks), y=total(g1, tasks), y0=total(g0, tasks),
            nonzero=sum(1 for v in dt_31.values() if v),
            up=sum(1 for v in dt_31.values() if v > 0),
            down=sum(1 for v in dt_31.values() if v < 0),
            any_success=sum(1 for t in tasks if sum(g3[t].values()) + sum(g1[t].values())),
            any_gen3=sum(1 for t in tasks if sum(g3[t].values())),
            any_gen1=sum(1 for t in tasks if sum(g1[t].values())),
            inv_gen3=c3["invalid"] / max(c3["steps"], 1),
            inv_gen1=c1["invalid"] / max(c1["steps"], 1),
            inv_gen0=c0["invalid"] / max(c0["steps"], 1),
            dt_30=dt_30, sum_d30=sum_d30, p1_30=p1_30, sum_l30=sum_l30, p2_30=p2_30,
            only30_gen3=only30_3, only30_gen0=only30_0, p3_30=p3_30,
            dropped_first=len(drop_first), x_df=total(g3_df, tasks), y_df=total(g1_df, tasks),
            pairs_df=mcnemar(g3_df, g1_df, tasks)[0],
            dropped_any=len(drop_any), x_da=total(g3_da, tasks), y_da=total(g1_da, tasks),
            pairs_da=mcnemar(g3_da, g1_da, tasks)[0],
        ))

    h1 = holm([r["p1"] for r in rows])
    h2 = holm([r["p2"] for r in rows])
    for r, a, b in zip(rows, h1, h2):
        r["p1_holm"], r["p2_holm"], r["family"] = a, b, len(rows)
        r["reading"] = "not made (defect on same-text task)" if defect else reading(r, len(tasks))
    return rows, ep_rows, defect


def report(rows, ep_rows, defect, tasks):
    n_seeds = len(BED_SEEDS)
    print(f"## Gen-3 on 27 external tasks (facts; {len(tasks)} tasks x {n_seeds} seeds = {len(tasks) * n_seeds} episodes per arm)\n")
    for r in rows:
        print(f"### {r['model']}\n")
        print(f"- Floor (Gen-3 vs Gen-1): {r['any_success']} of {len(tasks)} tasks have any success under either "
              f"program (Gen-1 {r['any_gen1']}, Gen-3 {r['any_gen3']}); {r['nonzero']} tasks have d_t != 0 "
              f"({r['up']} up, {r['down']} down).")
        print("\n(* = fails old gate bench_all_seeds1-100.txt; + = snapshot in mw_results/frozen at f3e39d1. "
              "In bench_all_startpose_sticky.txt, these bed tasks fail the gate: " + ", ".join(sorted(GATE_FAIL_STICKY)) + ".)")
        print("\n| Plan | Task | Group | Gen-0 | Gen-1 | Gen-3 | d_t (3-1) | only Gen-3 | only Gen-1 |\n"
              "|---|---|---|---:|---:|---:|---:|---:|---:|")
        for g, ts in BED_GROUPS.items():
            for t in [x for x in ts if x in tasks]:
                grp = "same text" if t in SAME_TEXT_TASKS else "position"
                _, t3, t1, _ = mcnemar(r["gen3"], r["gen1"], [t])
                mark = ("*" if t in GATE_FAIL else "") + ("+" if t in FROZEN_SNAPSHOT else "")
                print(f"| {g} | {t}{mark} | {grp} | {sum(r['gen0'][t].values())}/{n_seeds} | "
                      f"{sum(r['gen1'][t].values())}/{n_seeds} | {sum(r['gen3'][t].values())}/{n_seeds} | "
                      f"{r['dt_31'][t]:+d} | {t3} | {t1} |")
        print("\n| Plan | tasks | Gen-0 | Gen-1 | Gen-3 | sum d_t (3-1) | only Gen-3 | only Gen-1 |\n"
              "|---|---:|---:|---:|---:|---:|---:|---:|")
        for g, ts in BED_GROUPS.items():
            sub = [x for x in ts if x in tasks]
            if sub:
                p, t3, t1, _ = mcnemar(r["gen3"], r["gen1"], sub)
                print(f"| {g} | {len(sub)} | {total(r['gen0'], sub)}/{p} | {total(r['gen1'], sub)}/{p} | "
                      f"{total(r['gen3'], sub)}/{p} | {sum(r['dt_31'][t] for t in sub):+d} | {t3} | {t1} |")
        for grp_name, sub in (("position (17)", POSITION_TASKS), ("same text (10)", SAME_TEXT_TASKS)):
            p, t3, t1, _ = mcnemar(r["gen3"], r["gen1"], sub)
            print(f"| subset: {grp_name} | {len(sub)} | {total(r['gen0'], sub)}/{p} | {total(r['gen1'], sub)}/{p} | "
                  f"{total(r['gen3'], sub)}/{p} | {sum(r['dt_31'][t] for t in sub):+d} | {t3} | {t1} |")
        print(f"| **all** | {len(tasks)} | {r['y0']}/{r['pairs']} | {r['y']}/{r['pairs']} | {r['x']}/{r['pairs']} | "
              f"{r['sum_d']:+d} | {r['only_gen3']} | {r['only_gen1']} |\n")
        if not defect:
            print(f"- Primary Gen-3 vs Gen-1 T1 (task level): sum d_t {r['sum_d']:+d}, sign-flip p = {r['p1']:.4f} "
                  f"(Holm over {r['family']}: {r['p1_holm']:.4f})")
            print(f"- Primary Gen-3 vs Gen-1 T2 (layout level): {len(r['dl_31'])} layouts, sum diff {r['sum_l']:+d}, "
                  f"sign-flip p = {r['p2']:.4f} (Holm over {r['family']}: {r['p2_holm']:.4f})")
            print(f"- Primary Gen-3 vs Gen-1 T3 (McNemar, raw): {r['pairs']} pairs, {r['only_gen3']} only Gen-3, "
                  f"{r['only_gen1']} only Gen-1, p = {r['p3']:.4f}")
            print(f"- Descriptive Gen-3 vs Gen-0 (no Holm family): {r['x']} vs {r['y0']} of {r['pairs']} "
                  f"(only Gen-3 {r['only30_gen3']}, only Gen-0 {r['only30_gen0']}; raw T1 p = {r['p1_30']:.4f}, "
                  f"T2 p = {r['p2_30']:.4f}, T3 p = {r['p3_30']:.4f})")
        print(f"- invalid steps: Gen-0 {r['inv_gen0']:.4f}, Gen-1 {r['inv_gen1']:.4f}, Gen-3 {r['inv_gen3']:.4f} of all steps")
        for arm_name, c in (("Gen-0", r["c0"]), ("Gen-1", r["c1"]), ("Gen-3", r["c3"])):
            print(f"  - {arm_name}: {c['replies']} replies, {c['no_label']} without Action label, {c['clipped']} clipped, "
                  f"{c['invalid']} invalid, arithmetic in {c['arith_replies']} replies "
                  f"({len(c['arith_first'])} first, {len(c['arith_any'])} any); commit {', '.join(sorted(c['commits']))}")
        print(f"- description without pairs whose first reply has arithmetic ({r['dropped_first']} pairs): "
              f"Gen-1 {r['y_df']}, Gen-3 {r['x_df']} of {r['pairs_df']}; without any arithmetic ({r['dropped_any']} pairs): "
              f"Gen-1 {r['y_da']}, Gen-3 {r['x_da']} of {r['pairs_da']}")
        print(f"- reading: **{r['reading']}**\n")

    print("### Episode comparison: Gen-3 against stored Gen-1\n")
    for label, tag in [(r["model"], r["tag"]) for r in rows]:
        for grp in ("same text", "position"):
            sub = [er for er in ep_rows if er[1] == tag and er[3] == grp]
            tot = [sum(er[i] for er in sub) for i in range(4, 10)]
            print(f"- {label}, {grp} ({len(sub)} tasks, {n_seeds * len(sub)} pairs): identical {tot[0]}, "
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
        "gen3_newtasks_per_task.csv",
        ["model", "plan", "group", "task", "gen0_successes", "gen1_successes", "gen3_successes",
         "d_t_3_1", "only_gen3", "only_gen1", "pairs"],
        [[r["model"], plan_of(t), "same text" if t in SAME_TEXT_TASKS else "position", t,
          sum(r["gen0"][t].values()), sum(r["gen1"][t].values()), sum(r["gen3"][t].values()),
          r["dt_31"][t]] + list(mcnemar(r["gen3"], r["gen1"], [t])[1:3]) + [mcnemar(r["gen3"], r["gen1"], [t])[0]]
         for r in rows for t in tasks],
    )
    write_csv(
        "gen3_newtasks_tests.csv",
        ["model", "tasks", "pairs", "gen3", "gen1", "gen0", "tasks_any_success", "tasks_nonzero",
         "sum_d", "p_t1", "p_t1_holm", "layouts", "sum_layout_differences", "p_t2", "p_t2_holm",
         "only_gen3", "only_gen1", "p_t3_mcnemar", "family_size",
         "gen3_vs_gen0_sum_d", "gen3_vs_gen0_p_t1", "gen3_vs_gen0_p_t2", "gen3_vs_gen0_p_t3", "reading"],
        [[r["model"], len(tasks), r["pairs"], r["x"], r["y"], r["y0"], r["any_success"], r["nonzero"],
          r["sum_d"], "" if defect else r["p1"], "" if defect else r["p1_holm"], len(r["dl_31"]), r["sum_l"],
          "" if defect else r["p2"], "" if defect else r["p2_holm"], r["only_gen3"], r["only_gen1"],
          "" if defect else r["p3"], r["family"],
          r["sum_d30"], "" if defect else r["p1_30"], "" if defect else r["p2_30"], "" if defect else r["p3_30"],
          r["reading"]]
         for r in rows],
    )
    write_csv(
        "gen3_newtasks_episodes.csv",
        ["model", "task", "group", "identical", "prompt_first", "reply_first", "length_only",
         "solved_gen3_only", "solved_gen1_only"],
        [[er[0], er[2], er[3], er[4], er[5], er[6], er[7], er[8], er[9]] for er in ep_rows],
    )
    write_csv(
        "gen3_newtasks_replies.csv",
        ["model", "program", "replies", "no_action_label", "clipped", "invalid", "steps",
         "arith_replies", "arith_first_reply_episodes", "arith_any_reply_episodes", "code_commit"],
        [[r["model"], g, c["replies"], c["no_label"], c["clipped"], c["invalid"], c["steps"],
          c["arith_replies"], len(c["arith_first"]), len(c["arith_any"]), " ".join(sorted(c["commits"]))]
         for r in rows for g, c in (("Gen-0", r["c0"]), ("Gen-1", r["c1"]), ("Gen-3", r["c3"]))],
    )
    summary = dict(
        outcome="not made" if defect else "complete",
        same_text_pairs_with_prompt_first=defect,
        expect_commit=expect_commit,
        gen3_sha=GEN3_SHA,
        family=[r["tag"] for r in rows],
        models={
            r["tag"]: dict(
                gen0=r["y0"], gen1=r["y"], gen3=r["x"], pairs=r["pairs"],
                sum_d=r["sum_d"], p_t1=None if defect else r["p1"], p_t1_holm=None if defect else r["p1_holm"],
                sum_l=r["sum_l"], p_t2=None if defect else r["p2"], p_t2_holm=None if defect else r["p2_holm"],
                only_gen3=r["only_gen3"], only_gen1=r["only_gen1"], p_t3=None if defect else r["p3"],
                invalid_gen3=r["c3"]["invalid"], steps_gen3=r["c3"]["steps"],
                invalid_gen1=r["c1"]["invalid"], steps_gen1=r["c1"]["steps"],
                position_subset=dict(gen0=total(r["gen0"], POSITION_TASKS), gen1=total(r["gen1"], POSITION_TASKS), gen3=total(r["gen3"], POSITION_TASKS)),
                same_text_subset=dict(gen0=total(r["gen0"], SAME_TEXT_TASKS), gen1=total(r["gen1"], SAME_TEXT_TASKS), gen3=total(r["gen3"], SAME_TEXT_TASKS)),
                reading=r["reading"],
            )
            for r in rows
        },
    )
    with open(out / "gen3_newtasks_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="runs_newtasks")
    ap.add_argument("--models", default=None, help="comma-separated Holm family tags: qwen3.5-9b,gemma-4-e4b")
    ap.add_argument("--tasks", default=None, help="must equal the 27 STAY tasks if given")
    ap.add_argument("--expect-commit", default=None, help="40-hex CODE_COMMIT recorded in every Gen-3 meta.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--references-only", action="store_true", help="check stored Gen-0 and Gen-1 reference counts only")
    a = ap.parse_args()

    if a.tasks is not None and re.split(r"[+,]", a.tasks) != STAY_TASKS:
        print("--tasks: only the 27 STAY tasks are accepted, in order: " + "+".join(STAY_TASKS), file=sys.stderr)
        raise SystemExit(2)
    tasks = list(STAY_TASKS)

    if a.references_only:
        tags = a.models.split(",") if a.models else [tag for _, tag in MODELS]
        unknown = [t for t in tags if t not in [tag for _, tag in MODELS]]
        if unknown or len(set(tags)) != len(tags):
            print(f"--models: unknown or repeated tag in {tags}", file=sys.stderr)
            raise SystemExit(2)
        wanted = [m for m in MODELS if m[1] in tags]
        runs, problems = pathlib.Path(a.runs), []
        for label, tag in wanted:
            g0 = load(runs / f"{tag}-gen0", tasks, BED_SEEDS, SHA["Gen-0"], problems, False)
            g1 = load(runs / f"{tag}-gen1", tasks, BED_SEEDS, SHA["Gen-1"], problems, False)
            if problems or not all(t in g0 and t in g1 for t in tasks):
                not_made(problems or [f"{label}: stored reference runs incomplete"], None)
            got0, got1 = total(g0, tasks), total(g1, tasks)
            want0, want1 = REF_COUNTS[tag]["Gen-0"], REF_COUNTS[tag]["Gen-1"]
            print(f"Reference {label}: Gen-0 {got0} (registered {want0}), Gen-1 {got1} (registered {want1})")
            if got0 != want0 or got1 != want1:
                print(f"\nFAIL: {label} reference mismatch", file=sys.stderr)
                raise SystemExit(1)
        print("References reproduced.")
        return

    if not a.models:
        print("--models is required: the Holm family as a comma-separated list of tags", file=sys.stderr)
        raise SystemExit(2)
    tags = a.models.split(",")
    unknown = [t for t in tags if t not in [tag for _, tag in MODELS]]
    if unknown or len(set(tags)) != len(tags):
        sys.exit(f"--models: unknown or repeated tag in {tags}")
    if not a.expect_commit or not re.fullmatch(r"[0-9a-f]{40}", a.expect_commit):
        ap.error("--expect-commit must be 40 lowercase hex digits unless --references-only is given")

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
