"""newtasks_bed.py - the single source of the test bed of results/learned-feedback-eval/gen2/EXTENSION-NEWTASKS.md.

    python newtasks_bed.py                          # tasks '+'-joined, seeds '+'-joined, the layout of every seed
    python newtasks_bed.py --verify-bench <file>    # re-derive the task list from mw_results/bench_all_seeds101-130.txt
                                                    # (git show f3e39d1:scripts/learned-feedback/mw_results/bench_all_seeds101-130.txt)

The bed is the 50 Meta-World tasks minus the 12 tasks already evaluated with these programs, minus pick-place (it had
an earlier LLM run) and minus every task whose row in the no-LLM benchmark on seeds 101-130 at commit f3e39d1 is FAIL.
If the readiness check (newtasks_readiness.py) removes tasks, the registration names them and the shorter list is
passed with --tasks to summarize_newtasks.py and to the job script; this file keeps the registered list.
"""
import argparse
import re

from fresh_layout_seeds import layout_index
from summarize_gen2 import DEV_SEEDS, FRESH_SEEDS

# grouped by the plan of feedback_mw.py (family of mw_tasks.py): the first group has no position stage
BED_GROUPS = {
    "no position stage": ["reach-wall", "bin-picking", "shelf-place", "pick-out-of-hole", "peg-insert-side"],
    "push plan": ["push-back", "sweep", "sweep-into", "plate-slide", "plate-slide-back", "plate-slide-side",
                  "plate-slide-back-side", "coffee-push"],
    "press plan": ["button-press", "button-press-topdown-wall", "button-press-wall", "coffee-button", "handle-press",
                   "handle-press-side"],
    "linear plan": ["window-open", "window-close", "handle-pull", "handle-pull-side"],
    "rotate plan": ["door-close", "door-lock", "faucet-open", "faucet-close", "dial-turn"],
}
# bed tasks that fail the gate of mw_results/bench_all_seeds1-100.txt at f3e39d1: an older benchmark on the tuning
# seeds (2026-12-08, 95% perturbed gate, earlier program version); marked with * in the tables
GATE_FAIL = {"bin-picking", "pick-out-of-hole", "plate-slide", "plate-slide-back", "plate-slide-side",
             "plate-slide-back-side", "coffee-push", "handle-press", "handle-press-side", "handle-pull-side",
             "dial-turn"}
# bed tasks that fail the gate of mw_results/bench_all_startpose_sticky.txt at f3e39d1: the benchmark of the program
# as run, seeds 1-100 (2026-12-10, 90% perturbed gate); named under the tables
GATE_FAIL_STICKY = {"pick-out-of-hole", "plate-slide-back", "plate-slide-back-side"}
# bed tasks with a snapshot in mw_results/frozen at f3e39d1 (written by hand with check_frozen.py --save; a snapshot is
# not a record that an LLM run exists); marked with + in the tables
FROZEN_SNAPSHOT = {"reach-wall", "peg-insert-side", "push-back", "button-press-topdown-wall", "button-press-wall",
                   "button-press", "coffee-button", "handle-press-side", "handle-press", "handle-pull-side",
                   "window-open", "window-close", "door-close"}
BED_TASKS = [t for group in BED_GROUPS.values() for t in group]
BED_SEEDS = [401] + list(range(403, 422))      # seed 402 selects the same layout as 401
MODELS = [("Qwen3.5-9B", "qwen3.5-9b"), ("Gemma-4-E4B-it", "gemma-4-e4b")]
PROGRAMS = [("Gen-0", "gen0"), ("Gen-1", "gen1")]
EVALUATED = ["reach", "hand-insert", "assembly", "push", "button-press-topdown", "drawer-open", "door-open",
             "stick-push", "box-close", "drawer-close", "door-unlock", "hammer"]
EARLIER_LLM_RUN = ["pick-place"]


def layout_class(seed):
    i = layout_index(seed)
    if i in {layout_index(s) for s in DEV_SEEDS}:
        return i, "development"
    if i in {layout_index(s) for s in FRESH_SEEDS}:
        return i, "fresh"
    return i, "other"


def plan_of(task):
    return next(g for g, ts in BED_GROUPS.items() if task in ts)


def bench_rows(text):
    """{task: 'pass' | 'FAIL'} from the text of bench_all_seeds101-130.txt (rows end in the gate word)."""
    rows = {}
    for line in text.splitlines():
        m = re.match(r"^(\S+)\s+feedback_mw\.py\s.*\s(pass|FAIL)\s*$", line)
        if m:
            rows[m.group(1)] = m.group(2)
    return rows


def derive(rows):
    """The bed derived from the benchmark rows: (tasks in the file's order, failing tasks removed)."""
    failing = [t for t, g in rows.items() if g == "FAIL" and t not in EVALUATED + EARLIER_LLM_RUN]
    return [t for t in rows if t not in EVALUATED + EARLIER_LLM_RUN and rows[t] == "pass"], failing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-bench", default=None, help="bench_all_seeds101-130.txt at f3e39d1")
    a = ap.parse_args()
    if a.verify_bench:
        with open(a.verify_bench, encoding="utf-8", errors="replace") as f:
            rows = bench_rows(f.read())
        tasks, failing = derive(rows)
        ok = len(rows) == 50 and sorted(tasks) == sorted(BED_TASKS) and len(BED_TASKS) == len(set(BED_TASKS))
        print(f"benchmark rows: {len(rows)}; removed as evaluated: {len(EVALUATED)}, earlier LLM run: "
              f"{len(EARLIER_LLM_RUN)}, FAIL otherwise: {len(failing)} ({', '.join(failing)}); left: {len(tasks)}")
        print("bed list " + ("agrees with the file" if ok else "DISAGREES with the file: "
              f"only in file {sorted(set(tasks) - set(BED_TASKS))}, only in BED_TASKS {sorted(set(BED_TASKS) - set(tasks))}"))
        raise SystemExit(0 if ok else 1)
    print("+".join(BED_TASKS))
    print("+".join(str(s) for s in BED_SEEDS))
    classes = [layout_class(s) for s in BED_SEEDS]
    for s, (i, c) in zip(BED_SEEDS, classes):
        print(f"seed {s}: layout {i} ({c})")
    for c in ("development", "fresh", "other"):
        print(f"{c}: {sum(x == c for _, x in classes)} of {len(BED_SEEDS)}")
    print(f"distinct layouts: {len({i for i, _ in classes})} of {len(BED_SEEDS)}; seed 402 selects layout "
          f"{layout_index(402)}, the layout of seed 401")


if __name__ == "__main__":
    main()
