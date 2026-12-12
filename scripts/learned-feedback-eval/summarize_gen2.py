"""summarize_gen2.py - tables, the candidate choice and the tests of results/learned-feedback-eval/gen2/PROTOCOL.md.

Reads run_*/summary.json (seed, success, finished_normally) and run_*/meta.json (feedback_program_sha) only.

    python summarize_gen2.py --runs runs --fresh runs_fresh32 --out ../../results/learned-feedback-eval/gen2

Development seeds 101-130:  <runs>/<model>/facts (Gen-0), <runs>/<tag>-gen1, <runs>/<tag>-gen2a, <runs>/<tag>-gen2b
Fresh-layout seeds:         <fresh>/<tag>-gen0, <fresh>/<tag>-gen1, <fresh>/<tag>-gen2

A run root is used only if it is complete: every expected seed finished exactly once, no other seed, and (unless
--skip-hash) every episode was written by the expected program file. Anything else is listed under PROBLEMS and the
decision is not made. Development seeds are counted by layout (Amendment 1, A2): a task scores the sum over its 18
layouts of the share of that layout's seeds that succeeded.
"""
import argparse
import collections
import csv
import json
import math
import pathlib

from fresh_layout_seeds import fresh_seeds, layout_index

TASKS = ["reach", "hand-insert", "assembly", "push", "button-press-topdown", "drawer-open", "door-open",
         "stick-push", "drawer-close"]
APPROACH_TASKS = ["hand-insert", "assembly", "push", "stick-push"]   # the only tasks candidate a changes
OTHER_TASKS = [t for t in TASKS if t not in APPROACH_TASKS]
MODELS = [("Qwen3.5-9B", "qwen3.5-9b", "qwen3.5-9b"), ("Gemma-4-E4B-it", "gemma-4-e4b-it", "gemma-4-e4b")]
SHA = {"Gen-0": "88c72993b4fc", "Gen-1": "5356fb6a3d51", "Gen-2a": "1b41d418ffac", "Gen-2b": "9e05274aabc2"}
DEV_SEEDS = list(range(101, 131))
FRESH_SEEDS = fresh_seeds(DEV_SEEDS, 201)[0]
BAND, GATE_STICK, RAW_BAND, RAW_GATE_STICK = 3.0, 9.0, 5, 15


def load(root, tasks, seeds, sha, problems, skip_hash):
    """{task: {seed: success}} for the complete tasks of one <root>/facts tree; every defect goes to problems."""
    out = {}
    if not (pathlib.Path(root) / "facts").is_dir():
        problems.append(f"{root}: no runs yet")
        return out
    for task in tasks:
        d = pathlib.Path(root) / "facts" / f"llf-metaworld-{task}-v2"
        runs, bad = {}, []
        for run in sorted(d.glob("run_*")):
            try:
                s = json.load(open(run / "summary.json"))
            except (OSError, ValueError):
                bad.append(f"{run.name}: no readable summary")
                continue
            seed = s.get("seed")
            if not s.get("finished_normally"):
                bad.append(f"{run.name}: seed {seed} not finished")
            elif seed not in seeds:
                bad.append(f"{run.name}: unexpected seed {seed}")
            elif seed in runs:
                bad.append(f"{run.name}: seed {seed} twice")
            else:
                runs[seed] = bool(s["success"])
            if not skip_hash:
                try:
                    got = json.load(open(run / "meta.json")).get("feedback_program_sha")
                except (OSError, ValueError):
                    got = None
                if got != sha:
                    bad.append(f"{run.name}: program hash {got}, expected {sha}")
        missing = [s for s in seeds if s not in runs]
        if missing:
            bad.append(f"{len(missing)} of {len(seeds)} seeds missing")
        if bad:
            problems.append(f"{d}: " + "; ".join(bad[:4]) + (f"; ... {len(bad)} defects" if len(bad) > 4 else ""))
        else:
            out[task] = runs
    return out


def raw(runs):
    return sum(runs.values())


def by_layout(runs):
    """Sum over the layouts of the share of that layout's seeds that succeeded."""
    groups = collections.defaultdict(list)
    for seed, ok in runs.items():
        groups[layout_index(seed)].append(ok)
    return sum(sum(v) / len(v) for v in groups.values())


def n_layouts(seeds):
    return len({layout_index(s) for s in seeds})


def mcnemar(new, old, tasks=TASKS):
    """(pairs, only new solved, only old solved, exact two-sided p) over the (task, seed) pairs both hold."""
    pairs = only_new = only_old = 0
    for task in tasks:
        for seed in sorted(set(new.get(task, {})) & set(old.get(task, {}))):
            pairs += 1
            only_new += new[task][seed] and not old[task][seed]
            only_old += old[task][seed] and not new[task][seed]
    n = only_new + only_old
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_new, only_old) + 1)) / 2 ** n)
    return pairs, only_new, only_old, p


def sign_flip(new, old):
    """Layout-level test: tasks solved per seed (one seed per layout), exact two-sided sign-flip test on the
    per-layout differences. Returns (layouts, sum of differences, p)."""
    seeds = sorted(set.intersection(*[set(d[t]) for d in (new, old) for t in TASKS]))
    diffs = [sum(new[t][s] for t in TASKS) - sum(old[t][s] for t in TASKS) for s in seeds]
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
    return len(seeds), observed, hits / sum(dist.values())


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def complete(d, tasks=TASKS):
    return all(t in d for t in tasks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--fresh", default="runs_fresh32")
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-hash", action="store_true", help="do not check meta.json (copies without meta.json)")
    ap.add_argument("--skip-fresh", action="store_true", help="development section only; do not open fresh runs")
    a = ap.parse_args()
    runs, fresh = pathlib.Path(a.runs), pathlib.Path(a.fresh)
    problems, dev_rows, fresh_rows, task_rows, test_rows = [], [], [], [], []
    decision = {}

    # ---------------- development seeds ----------------
    L = n_layouts(DEV_SEEDS)
    print(f"## Development seeds 101-130 (facts; {len(DEV_SEEDS)} seeds = {L} layouts per task)\n")
    print("Each cell: successes / seeds, then the layout score out of " + str(L) + ".\n")
    dev = {}
    for label, base, tag in MODELS:
        dev[label] = {
            "Gen-0": load(runs / base, TASKS, DEV_SEEDS, SHA["Gen-0"], problems, a.skip_hash),
            "Gen-1": load(runs / f"{tag}-gen1", TASKS, DEV_SEEDS, SHA["Gen-1"], problems, a.skip_hash),
            "Gen-2a": load(runs / f"{tag}-gen2a", APPROACH_TASKS, DEV_SEEDS, SHA["Gen-2a"], problems, a.skip_hash),
            "Gen-2b": load(runs / f"{tag}-gen2b", TASKS, DEV_SEEDS, SHA["Gen-2b"], problems, a.skip_hash),
        }
        d = dev[label]
        print(f"### {label}\n\n| Task | " + " | ".join(d) + " |\n|---|" + "---:|" * len(d))
        for task in TASKS:
            cells = []
            for name, prog in d.items():
                if task in prog:
                    cells.append(f"{raw(prog[task])}/{len(prog[task])} ({by_layout(prog[task]):.1f})")
                    dev_rows.append([label, task, name, raw(prog[task]), len(prog[task]),
                                     f"{by_layout(prog[task]):.3f}", L])
                else:
                    cells.append("= Gen-1" if name == "Gen-2a" and task in OTHER_TASKS else "-")
            print(f"| {task} | " + " | ".join(cells) + " |")
        print()
    ready = all(complete(dev[m]["Gen-1"]) and complete(dev[m]["Gen-2b"]) and complete(dev[m]["Gen-2a"], APPROACH_TASKS)
                for m, _, _ in MODELS)
    if ready:
        def score(name, fn):
            total = 0.0
            for m, _, _ in MODELS:
                for task in TASKS:
                    src = "Gen-1" if name == "Gen-2a" and task in OTHER_TASKS else name
                    total += fn(dev[m][src][task])
            return total
        lw = {n: score(n, by_layout) for n in ("Gen-1", "Gen-2a", "Gen-2b")}
        rw = {n: score(n, raw) for n in ("Gen-1", "Gen-2a", "Gen-2b")}
        pick = "Gen-2b" if lw["Gen-2b"] >= lw["Gen-2a"] - BAND else "Gen-2a"
        pick_raw = "Gen-2b" if rw["Gen-2b"] >= rw["Gen-2a"] - RAW_BAND else "Gen-2a"
        q = MODELS[0][0]
        stick = dev[q][pick]["stick-push"]
        gate = by_layout(stick) >= GATE_STICK and lw[pick] >= lw["Gen-1"]
        stick_raw = dev[q][pick_raw]["stick-push"]
        gate_raw = raw(stick_raw) >= RAW_GATE_STICK and rw[pick_raw] >= rw["Gen-1"]
        decision = dict(layout_scores=lw, raw_scores=rw, chosen=pick, chosen_by_raw_rule=pick_raw,
                        qwen_stick_push_layout_score=by_layout(stick), qwen_stick_push_raw=raw(stick),
                        gate_passed=bool(gate), gate_passed_by_raw_rule=bool(gate_raw))
        print("### Choice and gate (Amendment 1, A2)\n")
        print(f"- Layout scores over both models (of {2 * 9 * L}): " + ", ".join(f"{k} {v:.2f}" for k, v in lw.items()))
        print(f"- Raw counts over both models (of 540): " + ", ".join(f"{k} {int(v)}" for k, v in rw.items()))
        print(f"- Chosen: **{pick}** (raw-count rule: {pick_raw})")
        print(f"- Gate: Qwen3.5-9B stick-push {by_layout(stick):.2f} of {L} (needs {GATE_STICK:.1f}), score "
              f"{lw[pick]:.2f} vs Gen-1 {lw['Gen-1']:.2f} -> **{'passed' if gate else 'FAILED'}** "
              f"(raw-count rule: {raw(stick_raw)}/30, {int(rw[pick_raw])} vs {int(rw['Gen-1'])} -> "
              f"{'passed' if gate_raw else 'FAILED'})")
        for m, _, _ in MODELS:
            for name, tasks in (("four approach tasks", APPROACH_TASKS), ("five other tasks", OTHER_TASKS)):
                b = sum(by_layout(dev[m]["Gen-2b"][t]) for t in tasks)
                g = sum(by_layout(dev[m]["Gen-1"][t]) for t in tasks)
                print(f"- {m}, {name}: Gen-2b {b:.2f} vs Gen-1 {g:.2f} ({b - g:+.2f})")
        print()
    else:
        print("Choice and gate: NOT MADE (runs incomplete; see PROBLEMS).\n")

    # ---------------- fresh-layout seeds ----------------
    if not a.skip_fresh:
        print(f"## Fresh-layout seeds (facts; {len(FRESH_SEEDS)} seeds = {n_layouts(FRESH_SEEDS)} layouts per task)\n")
        chosen = decision.get("chosen")
        primary = []
        for label, base, tag in MODELS:
            fr = {"Gen-0": load(fresh / f"{tag}-gen0", TASKS, FRESH_SEEDS, SHA["Gen-0"], problems, a.skip_hash),
                  "Gen-1": load(fresh / f"{tag}-gen1", TASKS, FRESH_SEEDS, SHA["Gen-1"], problems, a.skip_hash)}
            if chosen and decision.get("gate_passed"):
                fr["Gen-2"] = load(fresh / f"{tag}-gen2", TASKS, FRESH_SEEDS, SHA[chosen], problems, a.skip_hash)
            print(f"### {label}\n\n| Task | " + " | ".join(fr) + " |\n|---|" + "---:|" * len(fr))
            for task in TASKS:
                cells = [f"{raw(d[task])}/{len(d[task])}" if task in d else "-" for d in fr.values()]
                print(f"| {task} | " + " | ".join(cells) + " |")
                for name, d in fr.items():
                    if task in d:
                        fresh_rows.append([label, task, name, raw(d[task]), len(d[task])])
            tots = [(sum(raw(d[t]) for t in d), sum(len(d[t]) for t in d)) for d in fr.values()]
            print("| **nine tasks** | " + " | ".join(f"**{s}/{n}**" if n else "-" for s, n in tots) + " |\n")
            for new, old in (("Gen-1", "Gen-0"), ("Gen-2", "Gen-1"), ("Gen-2", "Gen-0")):
                if not (new in fr and complete(fr[new]) and complete(fr[old])):
                    continue
                pairs, only_new, only_old, p = mcnemar(fr[new], fr[old])
                layouts, diff, p_flip = sign_flip(fr[new], fr[old])
                row = [label, new, old, pairs, only_new, only_old, p, layouts, diff, p_flip]
                test_rows.append(row)
                if (new, old) != ("Gen-2", "Gen-0"):
                    primary.append(row)
                for task in TASKS:
                    tp, tn, to, _ = mcnemar(fr[new], fr[old], [task])
                    task_rows.append([label, new, old, task, raw(fr[new][task]), raw(fr[old][task]), tn, to, tp])
        adj = holm([r[6] for r in primary])
        adj_flip = holm([r[9] for r in primary])
        for r in test_rows:
            k = primary.index(r) if r in primary else None
            r += [adj[k], adj_flip[k]] if k is not None else ["", ""]
            tail = (f"Holm-adjusted {r[10]:.4f}; " if k is not None else "descriptive; ")
            print(f"- {r[0]}, {r[1]} vs {r[2]}: {r[3]} pairs, {r[4]} only {r[1]} solved, {r[5]} only {r[2]} solved, "
                  f"McNemar p = {r[6]:.4f} ({tail}layout-level: {r[7]} layouts, sum of differences {r[8]:+d}, "
                  f"sign-flip p = {r[9]:.4f}" + (f", Holm-adjusted {r[11]:.4f})" if k is not None else ")"))
        print()

    if problems:
        print("## PROBLEMS\n")
        for line in problems:
            print("- " + line)
        print()
    if a.out:
        out = pathlib.Path(a.out)
        out.mkdir(parents=True, exist_ok=True)

        def write(name, header, rows):
            with open(out / name, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(header)
                w.writerows([[f"{x:.6f}" if isinstance(x, float) else x for x in row] for row in rows])
        write("gen2_dev.csv", ["model", "task", "program", "successes", "seeds", "layout_score", "layouts"], dev_rows)
        if decision:
            (out / "gen2_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
        if not a.skip_fresh:
            write("gen2_fresh32.csv", ["model", "task", "program", "successes", "seeds"], fresh_rows)
            write("gen2_fresh32_per_task.csv", ["model", "new", "old", "task", "new_successes", "old_successes",
                                                "only_new", "only_old", "pairs"], task_rows)
            write("gen2_fresh32_tests.csv", ["model", "new", "old", "pairs", "only_new", "only_old", "p_mcnemar",
                                             "layouts", "sum_layout_differences", "p_sign_flip", "p_mcnemar_holm",
                                             "p_sign_flip_holm"], test_rows)


if __name__ == "__main__":
    main()
