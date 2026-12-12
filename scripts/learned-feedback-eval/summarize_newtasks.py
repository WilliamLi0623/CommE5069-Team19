"""summarize_newtasks.py - tables and tests of results/learned-feedback-eval/gen2/EXTENSION-NEWTASKS.md.

Gen-1 against Gen-0 on Meta-World tasks outside the twelve evaluated so far, 20 layouts per task. Per model, episodes are paired by
(task, seed). The loader, McNemar test and Holm adjustment are imported from summarize_gen2.py, the reply counts
from summarize_models.py; neither file is changed in behaviour.

    python summarize_newtasks.py --runs runs_newtasks --models qwen3.5-9b,gemma-4-e4b [--tasks a,b,c] [--out DIR]
    python summarize_newtasks.py --selftest <stored runs_fresh32 root>      # needs no cluster

Run roots: <runs>/<tag>-gen0 and <runs>/<tag>-gen1. --models is the Holm family: the models whose two arms are
finished; it has no default. --tasks replaces the registered bed after the readiness check and must equal the STAY list of the registration, a subset of
it. A model named in --models must have both arms complete (every expected seed finished exactly once, no other
seed, the expected program hash); anything else is listed under PROBLEMS and the script exits with status 1 without
printing a test or a success count.

Tests (per model, never pooled):
  T1  task level (primary): d_t = successes under Gen-1 minus Gen-0 over the seeds of task t; exact two-sided
      sign-flip test over the tasks (tasks with d_t = 0 carry no weight)
  T2  layout level: per seed the number of tasks solved; exact two-sided sign-flip over the seeds (one per layout)
  T3  exact two-sided McNemar over all (task, seed) pairs
Holm over the models of the family, separately for T1 and T2; T3 stays raw.
"""
import argparse
import re
import collections
import csv
import itertools
import math
import pathlib
import sys

from newtasks_bed import (BED_GROUPS, BED_SEEDS, BED_TASKS, FROZEN_SNAPSHOT, GATE_FAIL, GATE_FAIL_STICKY, MODELS,
                          plan_of)
from summarize_gen2 import SHA, TASKS as NINE_TASKS, FRESH_SEEDS, holm, load, mcnemar
from summarize_models import scan

MIN_TASKS = 20      # fewer bed tasks after the readiness check: descriptive, no tests
MIN_NONZERO = 6     # fewer tasks with d_t != 0: the tests are listed without a reading
ALPHA = 0.05
MAX_INVALID = 0.05  # share of invalid steps in either arm above which the tests are listed without a reading


def flip_p(diffs):
    """(sum of diffs, exact two-sided sign-flip p): P(|sum of randomly signed diffs| >= |observed sum|)."""
    observed = sum(diffs)
    dist = {0: 1}
    for d in diffs:
        if d:
            nxt = collections.Counter()
            for total, count in dist.items():
                nxt[total + d] += count
                nxt[total - d] += count
            dist = nxt
    hits = sum(c for total, c in dist.items() if abs(total) >= abs(observed))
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


def sign(x):
    return (x > 0) - (x < 0)


# The STAY list of the readiness check (job 8414; EXTENSION-NEWTASKS.md): the 28 bed tasks without dial-turn. It is
# the only task list the command line accepts (Amendment 1, H4).
STAY_TASKS = ["reach-wall", "bin-picking", "shelf-place", "pick-out-of-hole", "peg-insert-side", "push-back", "sweep",
              "sweep-into", "plate-slide", "plate-slide-back", "plate-slide-side", "plate-slide-back-side",
              "coffee-push", "button-press", "button-press-topdown-wall", "button-press-wall", "coffee-button",
              "handle-press", "handle-press-side", "window-open", "window-close", "handle-pull", "handle-pull-side",
              "door-close", "door-lock", "faucet-open", "faucet-close"]
assert STAY_TASKS == [t for t in BED_TASKS if t != "dial-turn"]


def reading(r, n_tasks):
    """The sentence of the registration for one model."""
    if n_tasks < MIN_TASKS:
        return f"descriptive only: {n_tasks} bed tasks remain, fewer than {MIN_TASKS}, so no test is read"
    invalid = max(r.get("inv_new", 0), r.get("inv_old", 0)) > MAX_INVALID
    if r["nonzero"] < MIN_NONZERO:      # the floor rule comes first, whether or not the invalid share is high too
        return (f"floor rule: only {r['nonzero']} tasks have d_t != 0 (fewer than {MIN_NONZERO}); the tests are "
                "listed without a reading" + (f" (invalid replies are also above {MAX_INVALID:.0%} of the steps in "
                                              "an arm)" if invalid else ""))
    if invalid:
        return (f"invalid replies above {MAX_INVALID:.0%} of the steps in an arm: the tests are listed without a "
                "reading")
    raw = [r["p1"], r["p2"], r["p3"]]
    if all(p >= ALPHA for p in raw):
        return "no difference shown"
    same = len({sign(r["sum_d"]), sign(r["sum_l"]), sign(r["only_new"] - r["only_old"])}) == 1 and r["sum_d"] != 0
    if max(r["p1"], r["p1_holm"], r["p2"], r["p2_holm"], r["p3"]) < ALPHA and same:
        more = "more" if r["sum_d"] > 0 else "fewer"
        up, down = r.get("up", "?"), r.get("down", "?")
        equal = n_tasks - r["nonzero"]
        return (f"established: on these {n_tasks} tasks Gen-1 solved {r.get('x', '?')} of {r.get('pairs', '?')} "
                f"episodes against {r.get('y', '?')} for Gen-0 (T1, T2 below 0.05 raw and after Holm, T3 below 0.05); "
                f"the Gen-1 text solved {more}. Gen-1 solved more episodes on {up} tasks and fewer on {down} tasks "
                f"({equal} tasks equal). This says nothing about other tasks.")
    return "not established"


def analyse(runs, models, tasks, seeds, problems, sha_new=SHA["Gen-1"], sha_old=SHA["Gen-0"]):
    rows = []
    for label, tag in models:
        new = load(pathlib.Path(runs) / f"{tag}-gen1", tasks, seeds, sha_new, problems, False)
        old = load(pathlib.Path(runs) / f"{tag}-gen0", tasks, seeds, sha_old, problems, False)
        if not (all(t in new for t in tasks) and all(t in old for t in tasks)):
            continue
        c_new, c_old = scan(pathlib.Path(runs) / f"{tag}-gen1", tasks), scan(pathlib.Path(runs) / f"{tag}-gen0", tasks)
        dt, dl = task_diffs(new, old, tasks), layout_diffs(new, old, tasks)
        sum_d, p1 = flip_p(list(dt.values()))
        sum_l, p2 = flip_p(list(dl.values()))
        pairs, only_new, only_old, p3 = mcnemar(new, old, tasks)
        drop, drop_any = c_new["arith_first"] | c_old["arith_first"], c_new["arith_any"] | c_old["arith_any"]
        nd, od = without_pairs(new, tasks, drop), without_pairs(old, tasks, drop)
        na, oa = without_pairs(new, tasks, drop_any), without_pairs(old, tasks, drop_any)
        rows.append(dict(
            model=label, tag=tag, new=new, old=old, dt=dt, dl=dl, sum_d=sum_d, p1=p1, sum_l=sum_l, p2=p2,
            pairs=pairs, only_new=only_new, only_old=only_old, p3=p3,
            x=total(new, tasks), y=total(old, tasks), nonzero=sum(1 for v in dt.values() if v),
            up=sum(1 for v in dt.values() if v > 0), down=sum(1 for v in dt.values() if v < 0),
            any_success=sum(1 for t in tasks if sum(new[t].values()) + sum(old[t].values())),
            any_new=sum(1 for t in tasks if sum(new[t].values())), any_old=sum(1 for t in tasks if sum(old[t].values())),
            c_new=c_new, c_old=c_old, inv_new=c_new["invalid"] / max(c_new["steps"], 1),
            inv_old=c_old["invalid"] / max(c_old["steps"], 1), dropped=len(drop), x_d=total(nd, tasks),
            y_d=total(od, tasks), pairs_d=mcnemar(nd, od, tasks)[0], dropped_any=len(drop_any),
            x_a=total(na, tasks), y_a=total(oa, tasks), pairs_a=mcnemar(na, oa, tasks)[0]))
    h1, h2 = holm([r["p1"] for r in rows]), holm([r["p2"] for r in rows])
    for r, a, b in zip(rows, h1, h2):
        r["p1_holm"], r["p2_holm"], r["family"] = a, b, len(rows)
        r["reading"] = reading(r, len(tasks))
    return rows


def report(rows, tasks, seeds):
    n = len(seeds)
    print(f"## New tasks (facts; {len(tasks)} tasks x {n} seeds = {len(tasks) * n} episodes per arm)\n")
    print("Reading rule written beforehand: a difference is established for a model only when T1 and T2 are below "
          "0.05 raw and after Holm, T3 is below 0.05, and all three have the same direction; otherwise it is "
          "\"not established\" (\"no difference shown\" when no test is below 0.05).")
    print("Stated in advance: the parser is unchanged; Gen-1 replies of Gemma-4-E4B-it held arithmetic that the parser "
          "misreads on the nine tasks (12 first replies), which works against Gen-1 for that model. The totals "
          "without such pairs are a description, not a test.\n")
    for r in rows:
        print(f"### {r['model']}\n")
        print(f"- Floor: {r['any_success']} of {len(tasks)} tasks have any success under either program "
              f"(Gen-0 {r['any_old']}, Gen-1 {r['any_new']}); {r['nonzero']} tasks have d_t != 0 "
              f"({r['up']} up, {r['down']} down).")
        print("\n(* = fails the gate of the older no-LLM benchmark bench_all_seeds1-100.txt; + = has a snapshot in "
              "mw_results/frozen at f3e39d1. In the benchmark of the program as run on seeds 1-100, "
              "bench_all_startpose_sticky.txt, these bed tasks fail the gate: " + ", ".join(sorted(GATE_FAIL_STICKY)) + ".)")
        print("\n| Plan | Task | Gen-0 | Gen-1 | d_t | only Gen-1 | only Gen-0 |\n|---|---|---:|---:|---:|---:|---:|")
        for g, ts in BED_GROUPS.items():
            for t in [x for x in ts if x in tasks]:
                _, tn, to, _ = mcnemar(r["new"], r["old"], [t])
                print(f"| {g} | {t}{'*' if t in GATE_FAIL else ''}{'+' if t in FROZEN_SNAPSHOT else ''} | {sum(r['old'][t].values())}/{len(r['old'][t])} | "
                      f"{sum(r['new'][t].values())}/{len(r['new'][t])} | {r['dt'][t]:+d} | {tn} | {to} |")
        print("\n| Plan | tasks | Gen-0 | Gen-1 | sum d_t | only Gen-1 | only Gen-0 |\n|---|---:|---:|---:|---:|---:|---:|")
        for g, ts in BED_GROUPS.items():
            ts = [x for x in ts if x in tasks]
            if ts:
                pairs, tn, to, _ = mcnemar(r["new"], r["old"], ts)
                print(f"| {g} | {len(ts)} | {total(r['old'], ts)}/{pairs} | {total(r['new'], ts)}/{pairs} | "
                      f"{sum(r['dt'][t] for t in ts):+d} | {tn} | {to} |")
        print(f"| **all** | {len(tasks)} | {r['y']}/{r['pairs']} | {r['x']}/{r['pairs']} | {r['sum_d']:+d} | "
              f"{r['only_new']} | {r['only_old']} |\n")
        if len(tasks) >= MIN_TASKS:   # fewer tasks: descriptive only, no test is printed
            print(f"- T1 (task level, primary): sum of d_t {r['sum_d']:+d}, sign-flip p = {r['p1']:.4f} "
                  f"(Holm over {r['family']}: {r['p1_holm']:.4f})")
            print(f"- T2 (layout level): {len(r['dl'])} layouts, sum of differences {r['sum_l']:+d}, sign-flip p = "
                  f"{r['p2']:.4f} (Holm over {r['family']}: {r['p2_holm']:.4f})")
            print(f"- T3 (McNemar, raw): {r['pairs']} pairs, {r['only_new']} only Gen-1 solved, {r['only_old']} only "
                  f"Gen-0 solved, p = {r['p3']:.4f}")
        print(f"- invalid steps: Gen-0 {r['inv_old']:.4f}, Gen-1 {r['inv_new']:.4f} of all steps")
        print("- replies per arm:")
        for name, c in (("Gen-0", r["c_old"]), ("Gen-1", r["c_new"])):
            print(f"  - {name}: {c['replies']} replies, {c['no_label']} without an Action label, {c['clipped']} with "
                  f"a value beyond 1 or -1 (clipped), {c['invalid']} invalid, arithmetic in {c['arith_replies']} "
                  f"replies ({len(c['arith_first'])} first replies, {len(c['arith_any'])} episodes at any step); "
                  f"code commit {', '.join(sorted(c['commits']))}")
        print(f"- description, without pairs whose first reply has arithmetic in either arm ({r['dropped']} pairs): "
              f"Gen-0 {r['y_d']}, Gen-1 {r['x_d']} of {r['pairs_d']}; without pairs with arithmetic at any step "
              f"({r['dropped_any']} pairs): Gen-0 {r['y_a']}, Gen-1 {r['x_a']} of {r['pairs_a']}")
        print(f"- reading: **{r['reading']}**\n")


def write_csv(out, rows, tasks):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def write(name, header, body):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in row] for row in body])
    write("newtasks_per_task.csv", ["model", "plan", "task", "gen0_successes", "gen1_successes", "d_t", "only_gen1",
                                    "only_gen0", "pairs"],
          [[r["model"], plan_of(t), t, sum(r["old"][t].values()), sum(r["new"][t].values()), r["dt"][t]]
           + list(mcnemar(r["new"], r["old"], [t])[1:3]) + [mcnemar(r["new"], r["old"], [t])[0]]
           for r in rows for t in tasks])
    def nt(v):  # fewer than MIN_TASKS tasks: descriptive only, so no test value is written
        return "" if len(tasks) < MIN_TASKS else v
    write("newtasks_tests.csv", ["model", "tasks", "pairs", "gen1", "gen0", "tasks_any_success", "tasks_nonzero",
                                 "sum_d", "p_t1", "p_t1_holm", "layouts", "sum_layout_differences", "p_t2",
                                 "p_t2_holm", "only_gen1", "only_gen0", "p_t3_mcnemar", "family_size", "reading"],
          [[r["model"], len(tasks), r["pairs"], r["x"], r["y"], r["any_success"], r["nonzero"], r["sum_d"], nt(r["p1"]),
            nt(r["p1_holm"]), len(r["dl"]), nt(r["sum_l"]), nt(r["p2"]), nt(r["p2_holm"]), r["only_new"], r["only_old"],
            nt(r["p3"]), r["family"], r["reading"]] for r in rows])
    write("newtasks_replies.csv", ["model", "program", "replies", "no_action_label", "clipped", "invalid", "steps",
                                   "arith_replies", "arith_first_reply_episodes", "arith_any_reply_episodes",
                                   "code_commit"],
          [[r["model"], g, c["replies"], c["no_label"], c["clipped"], c["invalid"], c["steps"], c["arith_replies"],
            len(c["arith_first"]), len(c["arith_any"]), " ".join(sorted(c["commits"]))]
           for r in rows for g, c in (("Gen-0", r["c_old"]), ("Gen-1", r["c_new"]))])


def selftest(stored):
    """Checks that need no cluster: hand-computable cases, and the stored nine-task records of both models."""
    import summarize_gen2 as G
    bad = []

    def check(name, got, want, tol=1e-9):
        if (abs(got - want) > tol) if isinstance(want, float) else (got != want):
            bad.append(f"{name}: got {got}, want {want}")

    # sign-flip, by hand: 2 of 8 sign patterns reach |3|; |obs| 0 reaches everything; (3, 1) gives 4 sums, two reach 4
    check("flip [1,1,1]", flip_p([1, 1, 1]), (3, 0.25))
    check("flip [1,-1]", flip_p([1, -1]), (0, 1.0))
    check("flip [2,1]", flip_p([2, 1]), (3, 0.5))
    check("flip [2,1,0]", flip_p([2, 1, 0]), (3, 0.5))
    check("flip six ones", flip_p([1] * 6)[1], 2 / 64)
    check("flip zeros", flip_p([0, 0, 0]), (0, 1.0))
    check("flip [-1]*6", flip_p([-1] * 6), (-6, 2 / 64))
    # McNemar, by hand, with an independent formula
    one = {"a": {s: True for s in range(5)}}
    zero = {"a": {s: False for s in range(5)}}
    check("mcnemar 5-0", mcnemar(one, zero, ["a"]), (5, 5, 0, 2 / 32))
    check("mcnemar 0-5", mcnemar(zero, one, ["a"]), (5, 0, 5, 2 / 32))
    check("mcnemar 0-0", mcnemar(zero, zero, ["a"]), (5, 0, 0, 1.0))
    mixed_new = {"a": {0: True, 1: True, 2: True, 3: False}}
    mixed_old = {"a": {0: True, 1: False, 2: False, 3: True}}
    check("mcnemar 2-1", mcnemar(mixed_new, mixed_old, ["a"]), (4, 2, 1, 1.0))
    # task-level and layout-level routines on small cases, three tasks x four seeds
    new = {"a": {1: True, 2: True, 3: True, 4: False}, "b": {1: True, 2: False, 3: False, 4: False},
           "c": {1: False, 2: False, 3: False, 4: False}}
    old = {"a": {1: True, 2: False, 3: False, 4: False}, "b": {1: True, 2: False, 3: False, 4: True},
           "c": {1: False, 2: False, 3: False, 4: False}}
    check("task_diffs", task_diffs(new, old, ["a", "b", "c"]), {"a": 2, "b": -1, "c": 0})
    check("layout_diffs", layout_diffs(new, old, ["a", "b", "c"]), {1: 0, 2: 1, 3: 1, 4: -1})
    check("T1 small", flip_p(list(task_diffs(new, old, ["a", "b", "c"]).values())), (1, 1.0))
    # d = (2, -1, 0): the sums are 3, 1, -1, -3; the observed sum is 1 and |sum| >= 1 holds for all four, so p = 1
    check("T2 small", flip_p(list(layout_diffs(new, old, ["a", "b", "c"]).values())), (1, 1.0))
    all_new = {t: {s: True for s in range(8)} for t in "ab"}
    all_old = {t: {s: False for s in range(8)} for t in "ab"}
    check("T1 all up, 2 tasks", flip_p(list(task_diffs(all_new, all_old, ["a", "b"]).values())), (16, 2 / 4))
    check("T2 all up, 8 layouts", flip_p(list(layout_diffs(all_new, all_old, ["a", "b"]).values())), (16, 2 / 2 ** 8))
    check("without_pairs", without_pairs(new, ["a"], {("a", 1)}), {"a": {2: True, 3: True, 4: False}})
    check("holm", [round(x, 9) for x in holm([0.01, 0.04])], [0.02, 0.04])
    check("holm unsorted", [round(x, 9) for x in holm([0.04, 0.01])], [0.04, 0.02])
    # the readings, on hand-made rows
    row = dict(nonzero=3, p1=0.01, p1_holm=0.01, p2=0.01, p2_holm=0.01, p3=0.01, sum_d=4, sum_l=4, only_new=3, only_old=1)
    check("floor rule", reading(row, 28).startswith("floor rule"), True)
    row["nonzero"] = 9
    check("established", reading(row, 28).startswith("established"), True)
    check("invalid share", reading(dict(row, inv_new=0.06, inv_old=0.0), 28).startswith("invalid replies"), True)
    check("fewer tasks", reading(row, 19).startswith("descriptive only"), True)
    check("opposite direction", reading(dict(row, sum_l=-4), 28), "not established")
    check("holm fails", reading(dict(row, p1_holm=0.06), 28), "not established")
    check("none below", reading(dict(row, p1=0.2, p2=0.3, p3=0.5), 28), "no difference shown")

    # stored nine-task records: both programs, both models, against summarize_gen2 and the published csv
    want = {"Qwen3.5-9B": (0.012055, 0.0025), "Gemma-4-E4B-it": (0.134533, 0.27)}
    tests = pathlib.Path(__file__).resolve().parents[2] / "results" / "learned-feedback-eval" / "gen2" / "gen2_fresh32_tests.csv"
    published = {}
    with open(tests, newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            if rec["new"] == "Gen-1" and rec["old"] == "Gen-0":
                published[rec["model"]] = (float(rec["p_sign_flip"]), float(rec["p_mcnemar"]))
    problems = []
    for label, tag in MODELS:
        new = load(pathlib.Path(stored) / f"{tag}-gen1", NINE_TASKS, FRESH_SEEDS, SHA["Gen-1"], problems, False)
        old = load(pathlib.Path(stored) / f"{tag}-gen0", NINE_TASKS, FRESH_SEEDS, SHA["Gen-0"], problems, False)
        if problems or len(new) != 9 or len(old) != 9:
            bad.append(f"{label}: stored records incomplete: {problems}")
            continue
        _, _, p_gen2 = G.sign_flip(new, old)
        diff, p_mine = flip_p(list(layout_diffs(new, old, NINE_TASKS).values()))
        check(f"{label} sign-flip vs summarize_gen2", p_mine, p_gen2)
        check(f"{label} sign-flip value", round(p_mine, 6), want[label][0])
        check(f"{label} sign-flip vs csv", round(p_mine, 6), round(published[label][0], 6))
        check(f"{label} mcnemar value", round(mcnemar(new, old, NINE_TASKS)[3], 6), round(published[label][1], 6))
        # independent McNemar from the discordant counts
        _, b, c, p = mcnemar(new, old, NINE_TASKS)
        n = b + c
        indep = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)
        check(f"{label} mcnemar independent", p, indep)
        # the whole pipeline on the stored records (nine tasks play the bed; the floor and reading rules apply)
        rows = analyse(stored, [(label, tag)], NINE_TASKS, FRESH_SEEDS, problems)
        check(f"{label} analyse T2", round(rows[0]["p2"], 6), want[label][0])
        check(f"{label} analyse T3", round(rows[0]["p3"], 6), round(published[label][1], 6))
        check(f"{label} analyse sum of task differences", rows[0]["sum_d"], rows[0]["x"] - rows[0]["y"])
    print("SELFTEST " + ("FAILED: " + "; ".join(bad) if bad else "passed: hand cases, summarize_gen2 and the "
                         "published tests reproduced (0.012055 and 0.134533 for the layout-level test)"))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_newtasks")
    ap.add_argument("--models", default=None, help="comma-separated tags: the Holm family (models with two finished arms)")
    ap.add_argument("--tasks", default=None, help="must equal the STAY list (the default); any other list is refused")
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", default=None, metavar="STORED_RUNS_FRESH32",
                    help="check the routines on small cases and on the stored nine-task records; no cluster needed")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest(a.selftest))
    if not a.models:
        sys.exit("--models is required: the Holm family, as a comma-separated list of tags")
    tags = a.models.split(",")
    unknown = [t for t in tags if t not in [tag for _, tag in MODELS]]
    if unknown or len(set(tags)) != len(tags):
        sys.exit(f"--models: unknown or repeated tag in {tags}")
    if a.tasks is not None and re.split(r"[+,]", a.tasks) != STAY_TASKS:
        sys.exit("--tasks: only the STAY list of EXTENSION-NEWTASKS.md is accepted, in its order: " + "+".join(STAY_TASKS))
    tasks = list(STAY_TASKS)
    wanted = [m for m in MODELS if m[1] in tags]
    print(f"Holm family (--models): {', '.join(tag for _, tag in wanted)}")
    print(f"Tasks ({len(tasks)}, the STAY list): {'+'.join(tasks)}\n")
    problems = []
    rows = analyse(a.runs, wanted, tasks, BED_SEEDS, problems)
    if problems or len(rows) != len(wanted):
        print("## PROBLEMS\n")
        for line in problems:
            print("- " + line)
        sys.exit(1)
    report(rows, tasks, BED_SEEDS)
    if a.out:
        write_csv(a.out, rows, tasks)


if __name__ == "__main__":
    main()
