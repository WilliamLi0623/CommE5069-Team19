"""summarize_gen2.py - tables for the Gen-2 candidates (development seeds) and the fresh-layout retest.

Reads run_*/summary.json only (seed, success). Missing runs print as '-'.

    python summarize_gen2.py --runs runs --fresh runs_fresh32 --out ../../results/learned-feedback-eval/gen2

Development seeds: <runs>/<model>/facts (Gen-0), <runs>/<tag>-gen1, -gen2a, -gen2b.
Fresh-layout seeds: <fresh>/<tag>-gen0, -gen1, -gen2.
Writes gen2_dev.csv, gen2_fresh32.csv and gen2_fresh32_tests.csv into --out and prints the same as Markdown.
"""
import argparse
import csv
import json
import math
import pathlib

TASKS = ["reach", "hand-insert", "assembly", "push", "button-press-topdown", "drawer-open", "door-open",
         "stick-push", "drawer-close"]
APPROACH_TASKS = ["hand-insert", "assembly", "push", "stick-push"]   # the only tasks candidate a changes
MODELS = [("Qwen3.5-9B", "qwen3.5-9b", "qwen3.5-9b"), ("Gemma-4-E4B-it", "gemma-4-e4b-it", "gemma-4-e4b")]


def load(root):
    """{task: {seed: success}} for one <root>/facts tree; {} when the tree is missing."""
    out = {}
    for task in TASKS:
        d = pathlib.Path(root) / "facts" / f"llf-metaworld-{task}-v2"
        runs = {}
        for p in sorted(d.glob("run_*/summary.json")):
            s = json.load(open(p))
            if s.get("finished_normally"):
                runs[int(s["seed"])] = bool(s["success"])
        if runs:
            out[task] = runs
    return out


def cell(runs):
    return "-" if not runs else f"{sum(runs.values())}/{len(runs)}"


def mcnemar(a, b):
    """Paired exact two-sided test. Returns (a only, b only, p) over the (task, seed) pairs both programs ran."""
    only_a = only_b = 0
    for task in TASKS:
        for seed in sorted(set(a.get(task, {})) & set(b.get(task, {}))):
            only_a += a[task][seed] and not b[task][seed]
            only_b += b[task][seed] and not a[task][seed]
    n = only_a + only_b
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n)
    return only_a, only_b, p


def total(d, tasks=TASKS):
    return sum(sum(d[t].values()) for t in tasks if t in d), sum(len(d[t]) for t in tasks if t in d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--fresh", default="runs_fresh32")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs, fresh = pathlib.Path(a.runs), pathlib.Path(a.fresh)
    dev_rows, fresh_rows, test_rows = [], [], []
    score = {"gen2a": [0, 0], "gen2b": [0, 0], "gen1": [0, 0]}

    print("## Development seeds 101-130 (facts)\n")
    for label, base, tag in MODELS:
        dev = {"Gen-0": load(runs / base), "Gen-1": load(runs / f"{tag}-gen1"),
               "Gen-2a": load(runs / f"{tag}-gen2a"), "Gen-2b": load(runs / f"{tag}-gen2b")}
        print(f"### {label}\n\n| Task | " + " | ".join(dev) + " |\n|---|" + "---:|" * len(dev))
        for task in TASKS:
            cells = [cell(d.get(task)) for d in dev.values()]
            if task not in APPROACH_TASKS and cells[2] == "-":
                cells[2] = "= Gen-1"
            print(f"| {task} | " + " | ".join(cells) + " |")
            dev_rows.append([label, task] + cells)
        # candidate scores: gen2a takes Gen-1's counts where its text is identical and it was not run
        a_fill = {t: dev["Gen-2a"].get(t) or (dev["Gen-1"].get(t) if t not in APPROACH_TASKS else None) for t in TASKS}
        a_fill = {t: v for t, v in a_fill.items() if v}
        tots = [total(dev["Gen-0"]), total(dev["Gen-1"]), total(a_fill), total(dev["Gen-2b"])]
        print("| **nine tasks** | " + " | ".join(f"**{s}/{n}**" if n else "-" for s, n in tots) + " |\n")
        dev_rows.append([label, "nine tasks"] + [f"{s}/{n}" if n else "-" for s, n in tots])
        for key, (s, n) in zip(("gen1", "gen2a", "gen2b"), tots[1:]):
            score[key][0] += s
            score[key][1] += n
    print("Candidate scores over both models: " + ", ".join(f"{k} {s}/{n}" for k, (s, n) in score.items()) + "\n")

    print("## Fresh-layout seeds (facts, 32 per task)\n")
    for label, base, tag in MODELS:
        fr = {"Gen-0": load(fresh / f"{tag}-gen0"), "Gen-1": load(fresh / f"{tag}-gen1"),
              "Gen-2": load(fresh / f"{tag}-gen2")}
        print(f"### {label}\n\n| Task | " + " | ".join(fr) + " |\n|---|" + "---:|" * len(fr))
        for task in TASKS:
            cells = [cell(d.get(task)) for d in fr.values()]
            print(f"| {task} | " + " | ".join(cells) + " |")
            fresh_rows.append([label, task] + cells)
        tots = [total(d) for d in fr.values()]
        print("| **nine tasks** | " + " | ".join(f"**{s}/{n}**" if n else "-" for s, n in tots) + " |\n")
        fresh_rows.append([label, "nine tasks"] + [f"{s}/{n}" if n else "-" for s, n in tots])
        for new, old in (("Gen-1", "Gen-0"), ("Gen-2", "Gen-1"), ("Gen-2", "Gen-0")):
            if fr[new] and fr[old]:
                only_new, only_old, p = mcnemar(fr[new], fr[old])
                print(f"- {new} vs {old}: {only_new} episodes only {new} solved, {only_old} only {old} solved, "
                      f"exact two-sided p = {p:.4f}")
                test_rows.append([label, new, old, only_new, only_old, f"{p:.6f}"])
        print()

    if a.out:
        out = pathlib.Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        for name, header, rows in (
                ("gen2_dev.csv", ["model", "task", "gen0", "gen1", "gen2a", "gen2b"], dev_rows),
                ("gen2_fresh32.csv", ["model", "task", "gen0", "gen1", "gen2"], fresh_rows),
                ("gen2_fresh32_tests.csv", ["model", "new", "old", "only_new", "only_old", "p_exact_two_sided"], test_rows)):
            with open(out / name, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(header)
                w.writerows(rows)


if __name__ == "__main__":
    main()
