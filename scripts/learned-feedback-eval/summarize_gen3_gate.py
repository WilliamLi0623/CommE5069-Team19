"""summarize_gen3_gate.py - development-seed scores of Gen-3 and the gate of results/learned-feedback-eval/gen2/GEN3-GATE.md.

Reads run_*/summary.json (seed, success, finished_normally, steps, invalid_replies), run_*/meta.json
(feedback_program_sha, code_commit) and run_*/steps.jsonl (prompt, raw_reply). summarize_gen2.py is imported and
not changed.

    python summarize_gen3_gate.py --runs runs --expect-commit <40 hex digits> [--out DIR]
    python summarize_gen3_gate.py --runs runs --references-only

Development seeds 101-130, facts level: <runs>/<model> (Gen-0), <runs>/<tag>-gen1, <runs>/<tag>-gen3.
Scores are counted by layout (PROTOCOL.md, Amendment 1, A2): a task scores the sum over its 18 layouts of the share
of that layout's seeds that succeeded; a model's score is the sum over the nine tasks; the selection score is the
sum over both models (0 to 324).

--references-only opens the Gen-0 and Gen-1 runs only, checks that they give the registered reference values and
exits 1 if not.

Without it the script needs the complete Gen-3 runs. Outcomes (GEN3-GATE.md, "Outcomes"):
  not made  a run root is incomplete, an episode was written by another program file or records another code commit,
            an episode has no readable steps.jsonl or no prompt in it, or a task whose text is Gen-1's shows a first
            difference in the prompt. Nothing is decided; exit code 1. In the last case the tables are still
            printed and the three files written, with the outcome "not made".
  passed    G1 and G2 hold (layout scores; equal passes); exit code 0.
  failed    otherwise; exit code 0.
  not interpretable (treated as failed)
            G1 and G2 were computed, but more than 5% of the steps of a Gen-3 run are invalid replies; exit code 0.
Everything is computed before anything about the gate is printed or written. Result files of an earlier call in
--out are removed at the start, so the folder never holds files of two calls.
"""
import argparse
import collections
import csv
import json
import pathlib

from summarize_gen2 import DEV_SEEDS, MODELS, SHA, TASKS, by_layout, complete, load, n_layouts, raw

GEN3_SHA = "3450d61bfd17"
# Registered reference values (DECISION.md): selection scores and the Qwen3.5-9B stick-push layout scores.
REF_SELECTION = {"Gen-0": 104.5, "Gen-1": 123.0}
REF_QWEN_STICK = {"Gen-0": 37 / 3, "Gen-1": 16 / 3}
REF_RAW = {"Gen-0": 176, "Gen-1": 210}
POSITION_TASKS = ["button-press-topdown", "drawer-open", "door-open", "stick-push", "drawer-close"]
SAME_TEXT_TASKS = [t for t in TASKS if t not in POSITION_TASKS]     # Gen-3's text equals Gen-1's at every step
EPS = 1e-9
INVALID_LIMIT = 0.05
# The two cells named in GEN3-GATE.md ("Recorded before the runs"): model index, task, and the raw count halfway
# between Gen-1 and candidate b on seeds 101-130 (4 and 24; 6 and 14).
TWO_CELLS = [(0, "button-press-topdown", 14), (1, "drawer-close", 10)]
KINDS = ["same", "prompt", "reply", "length"]
OUT_FILES = ["gen3_gate.json", "gen3_dev.csv", "gen3_vs_gen1_episodes.csv"]
NOT_INTERPRETABLE = "not interpretable (treated as failed)"


def selection(dev, name, fn=by_layout, tasks=TASKS):
    return sum(fn(dev[m][name][t]) for m, _, _ in MODELS for t in tasks)


def run_dirs(root, task):
    """{seed: run directory} of one task of a complete run root."""
    out = {}
    for run in sorted((pathlib.Path(root) / "facts" / f"llf-metaworld-{task}-v2").glob("run_*")):
        with open(run / "summary.json", encoding="utf-8") as f:
            out[json.load(f)["seed"]] = run
    return out


def exchanges(run):
    """[(prompt, raw reply)] of the steps of one episode that have a prompt, in order."""
    out = []
    with open(run / "steps.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not isinstance(r, dict):
                raise ValueError("a line of steps.jsonl is not an object")
            if r.get("prompt") is not None:
                out.append((r["prompt"], r.get("raw_reply")))
    return out


def first_difference(a, b):
    """What differs first between two episodes' exchanges: 'prompt', 'reply', 'length' (all shared steps are
    identical but one episode has more steps) or 'same'."""
    for (pa, ra), (pb, rb) in zip(a, b):
        if pa != pb:
            return "prompt"
        if ra != rb:
            return "reply"
    return "same" if len(a) == len(b) else "length"


def episode_table(roots3, roots1, dev, problems):
    """Rows [model, task, group, same, prompt, reply, length, solved by Gen-3 only, solved by Gen-1 only].
    An episode without a readable steps.jsonl, or without any prompt in it, goes to problems."""
    rows = []
    for label, _, _ in MODELS:
        for task in TASKS:
            kinds = collections.Counter()
            d3, d1 = run_dirs(roots3[label], task), run_dirs(roots1[label], task)
            for s in DEV_SEEDS:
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
            g3, g1 = dev[label]["Gen-3"][task], dev[label]["Gen-1"][task]
            only3 = sum(1 for s in DEV_SEEDS if g3[s] and not g1[s])
            only1 = sum(1 for s in DEV_SEEDS if g1[s] and not g3[s])
            group = "position" if task in POSITION_TASKS else "same text"
            rows.append([label, task, group] + [kinds[k] for k in KINDS] + [only3, only1])
    return rows


def commit_problems(root, label, expect, problems):
    """Every Gen-3 episode must record the registered code commit."""
    other = collections.Counter()
    for task in TASKS:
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


def invalid_share(root):
    """(invalid replies, steps) summed over the episodes of one run root."""
    bad = steps = 0
    for task in TASKS:
        for run in run_dirs(root, task).values():
            with open(run / "summary.json", encoding="utf-8") as f:
                s = json.load(f)
            bad += int(s.get("invalid_replies") or 0)
            steps += int(s.get("steps") or 0)
    return bad, steps


def two_cell_reading(dev):
    """The sentence fixed in GEN3-GATE.md for the two cells, and the counts behind it."""
    cells = [(MODELS[i][0], task, raw(dev[MODELS[i][0]]["Gen-3"][task]), mid) for i, task, mid in TWO_CELLS]
    above = [got >= mid for _, _, got, mid in cells]
    counts = "; ".join(f"{m} {t} {got}/30 (halfway count {mid})" for m, t, got, mid in cells)
    if all(above):
        text = "the position line alone reproduces at least half of candidate b's gain on both cells (design seeds)"
    elif not any(above):
        text = ("the position line alone does not reproduce half of candidate b's gain on either cell; the final-stage "
                "line, the two lines together, or run-to-run variation is not excluded")
    else:
        text = "mixed: at least half of candidate b's gain on one cell and less than half on the other"
    return text, counts


def not_made(reasons, out):
    print("## PROBLEMS\n")
    for line in reasons:
        print("- " + line)
    print("\nGate: NOT MADE (see the problems above; nothing is decided).")
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "gen3_gate.json", "w", encoding="utf-8") as f:
            json.dump(dict(outcome="not made", eligible_for_further_evaluation=False, g1_and_g2_hold=None,
                           reasons=reasons[:50], gen3_sha=GEN3_SHA), f, indent=2)
    raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--references-only", action="store_true", help="Gen-0 and Gen-1 only; no Gen-3 run is opened")
    ap.add_argument("--expect-commit", default=None, help="the CODE_COMMIT every Gen-3 episode must record")
    a = ap.parse_args()
    if not a.references_only and not a.expect_commit:
        ap.error("--expect-commit is required unless --references-only is given")
    runs = pathlib.Path(a.runs)
    out = pathlib.Path(a.out) if a.out and not a.references_only else None
    if out is not None:
        for name in OUT_FILES:                                  # nothing of an earlier call stays in the folder
            (out / name).unlink(missing_ok=True)
    names = ["Gen-0", "Gen-1"] + ([] if a.references_only else ["Gen-3"])
    sha = dict(SHA, **{"Gen-3": GEN3_SHA})
    problems, dev, roots3, roots1 = [], {}, {}, {}
    for label, base, tag in MODELS:
        roots = {"Gen-0": runs / base, "Gen-1": runs / f"{tag}-gen1", "Gen-3": runs / f"{tag}-gen3"}
        roots3[label], roots1[label] = roots["Gen-3"], roots["Gen-1"]
        dev[label] = {n: load(roots[n], TASKS, DEV_SEEDS, sha[n], problems, False) for n in names}
    L = n_layouts(DEV_SEEDS)
    print(f"## Development seeds 101-130 (facts; {len(DEV_SEEDS)} seeds = {L} layouts per task)\n")
    if problems or not all(complete(dev[m][n]) for m, _, _ in MODELS for n in names):
        not_made(problems or ["a run root is incomplete"], out)

    q, g = MODELS[0][0], MODELS[1][0]
    bad = []
    for n in ("Gen-0", "Gen-1"):
        got, stick, got_raw = selection(dev, n), by_layout(dev[q][n]["stick-push"]), selection(dev, n, raw)
        print(f"Reference {n}: selection score {got:.3f} (registered {REF_SELECTION[n]:.1f}), raw {int(got_raw)} of 540 "
              f"(registered {REF_RAW[n]}), {q} stick-push {stick:.3f} (registered {REF_QWEN_STICK[n]:.3f})")
        # the registered selection scores are given to one decimal
        if round(got, 1) != REF_SELECTION[n] or abs(stick - REF_QWEN_STICK[n]) > 1e-6 or got_raw != REF_RAW[n]:
            bad.append(n)
    if bad:
        print("\nFAIL: the stored runs do not give the registered reference values for " + ", ".join(bad))
        raise SystemExit(1)
    print("References reproduced.\n")
    if a.references_only:
        return

    # Everything below is computed before any line about the gate is printed.
    for label, _, _ in MODELS:
        commit_problems(roots3[label], label, a.expect_commit, problems)
    table = episode_table(roots3, roots1, dev, problems)
    if problems:
        not_made(problems, out)
    defect = sum(r[4] for r in table if r[2] == "same text")
    invalid = {label: invalid_share(roots3[label]) for label, _, _ in MODELS}
    interpretable = all(b <= INVALID_LIMIT * s for b, s in invalid.values())
    sel = {n: selection(dev, n) for n in names}
    rw = {n: int(selection(dev, n, raw)) for n in names}
    stick3, stick1 = by_layout(dev[q]["Gen-3"]["stick-push"]), by_layout(dev[q]["Gen-1"]["stick-push"])
    raw3, raw1 = raw(dev[q]["Gen-3"]["stick-push"]), raw(dev[q]["Gen-1"]["stick-push"])
    gate = sel["Gen-3"] >= sel["Gen-1"] - EPS and stick3 >= stick1 - EPS
    gate_raw = rw["Gen-3"] >= rw["Gen-1"] and raw3 >= raw1
    if defect:
        outcome = "not made"
    elif not interpretable:
        outcome = NOT_INTERPRETABLE
    else:
        outcome = "passed" if gate else "failed"
    cells = [(label, t, by_layout(dev[label]["Gen-3"][t]) - by_layout(dev[label]["Gen-1"][t]))
             for label, _, _ in MODELS for t in TASKS]
    reading, reading_counts = two_cell_reading(dev)

    rows = []
    print("Each cell: successes / seeds, then the layout score out of " + str(L) + ".\n")
    for label, _, _ in MODELS:
        d = dev[label]
        print(f"### {label}\n\n| Task | Gen-0 | Gen-1 | Gen-3 | Gen-3 minus Gen-1 (layout score) |\n|---|---:|---:|---:|---:|")
        for task in TASKS:
            cells_txt = [f"{raw(d[n][task])}/{len(d[n][task])} ({by_layout(d[n][task]):.1f})" for n in names]
            diff = by_layout(d["Gen-3"][task]) - by_layout(d["Gen-1"][task])
            print(f"| {task} | " + " | ".join(cells_txt) + f" | {diff:+.2f} |")
            for n in names:
                rows.append([label, task, n, raw(d[n][task]), len(d[n][task]), f"{by_layout(d[n][task]):.3f}", L])
        tot = [f"{sum(raw(d[n][t]) for t in TASKS)}/{30 * len(TASKS)} ({sum(by_layout(d[n][t]) for t in TASKS):.1f})"
               for n in names]
        diff = sum(by_layout(d["Gen-3"][t]) - by_layout(d["Gen-1"][t]) for t in TASKS)
        print(f"| **Total** | " + " | ".join(tot) + f" | {diff:+.2f} |\n")
        for what, tasks in (("five tasks with a position stage", POSITION_TASKS),
                            ("four tasks whose text is Gen-1's at every step", SAME_TEXT_TASKS)):
            g3 = sum(by_layout(d["Gen-3"][t]) for t in tasks)
            g1 = sum(by_layout(d["Gen-1"][t]) for t in tasks)
            r3 = sum(raw(d["Gen-3"][t]) for t in tasks)
            r1 = sum(raw(d["Gen-1"][t]) for t in tasks)
            print(f"- {label}, {what}: Gen-3 {g3:.2f} vs Gen-1 {g1:.2f} ({g3 - g1:+.2f}); raw {r3} vs {r1}")
        mine = [c for c in cells if c[0] == label]
        big = max(mine, key=lambda c: abs(c[2]))                # the first of equal cells, in the order of TASKS
        total = sum(c[2] for c in mine)
        print(f"- {label}, Gen-3 minus Gen-1 over the nine tasks: {total:+.2f}; without the cell with the largest "
              f"absolute difference ({big[1]}, {big[2]:+.2f}): {total - big[2]:+.2f}")
        print()

    print("### Gen-3 episodes against the stored Gen-1 episodes (GEN3-GATE.md)\n")
    print("Per task, 30 pairs of episodes on the same seed. First difference: the prompt (the text change reached the "
          "model), or the reply to an identical prompt (two runs of the same input gave different output).\n")
    head = ["Model", "Task", "Group", "Identical throughout", "Prompt differs first", "Reply differs first",
            "Length only", "Solved under Gen-3 only", "Solved under Gen-1 only"]
    print("| " + " | ".join(head) + " |\n|---|---|---|" + "---:|" * 6)
    for row in table:
        print("| " + " | ".join(str(c) for c in row) + " |")
    print()
    for label, _, _ in MODELS:
        for group in ("same text", "position"):
            sub = [r for r in table if r[0] == label and r[2] == group]
            tot = [sum(r[i] for r in sub) for i in range(3, 9)]
            print(f"- {label}, {group} tasks ({30 * len(sub)} pairs): identical {tot[0]}, prompt first {tot[1]}, "
                  f"reply first {tot[2]}, length only {tot[3]}; solved under Gen-3 only {tot[4]}, under Gen-1 only {tot[5]}")
    print(f"\n- Same-text tasks whose first difference is in the prompt: {defect} (must be 0: there Gen-3's text is "
          f"Gen-1's for as long as the replies are the same)" + ("  **DEFECT**" if defect else ""))

    print("\n### Gate (GEN3-GATE.md)\n")
    print(f"- Selection scores over both models (of {2 * len(TASKS) * L}): " + ", ".join(f"{k} {v:.2f}" for k, v in sel.items()))
    print(f"- Raw counts over both models (of 540): " + ", ".join(f"{k} {v}" for k, v in rw.items()))
    print(f"- {q} stick-push: Gen-3 {stick3:.2f} of {L} ({raw3}/30), Gen-1 {stick1:.2f} ({raw1}/30)")
    if defect:
        print(f"- Gate: **NOT MADE**: {defect} episode pairs of same-text tasks differ first in the prompt, so the runs "
              f"were not made with the registered text. Nothing is decided.")
    elif interpretable:
        print(f"- Gate: selection score {sel['Gen-3']:.2f} against Gen-1 {sel['Gen-1']:.2f}, {q} stick-push {stick3:.2f} "
              f"against {stick1:.2f} -> **{'passed' if gate else 'FAILED'}** (raw-count version: {rw['Gen-3']} against "
              f"{rw['Gen-1']}, {raw3}/30 against {raw1}/30 -> {'passed' if gate_raw else 'FAILED'})")
    else:
        print(f"- Gate: **NOT INTERPRETABLE, treated as FAILED**: more than {100 * INVALID_LIMIT:.0f}% of the steps of a "
              f"Gen-3 run are invalid replies. For the record, G1 and G2 on these runs: selection score "
              f"{sel['Gen-3']:.2f} against Gen-1 {sel['Gen-1']:.2f}, {q} stick-push {stick3:.2f} against {stick1:.2f} "
              f"({'both hold' if gate else 'not both hold'}; raw-count version: {rw['Gen-3']} against {rw['Gen-1']}, "
              f"{raw3}/30 against {raw1}/30, {'both hold' if gate_raw else 'not both hold'})")
    for label, _, _ in MODELS:
        b, s = invalid[label]
        print(f"- Invalid replies, {label} Gen-3 run: {b} of {s} steps ({100 * b / max(s, 1):.2f}%)")

    print("\n### Next to the gate (descriptive; not gate conditions)\n")
    print(f"- {g} stick-push: Gen-3 {by_layout(dev[g]['Gen-3']['stick-push']):.2f} of {L} "
          f"({raw(dev[g]['Gen-3']['stick-push'])}/30), Gen-1 {by_layout(dev[g]['Gen-1']['stick-push']):.2f} "
          f"({raw(dev[g]['Gen-1']['stick-push'])}/30)")
    big = max(cells, key=lambda c: abs(c[2]))
    total = sum(c[2] for c in cells)
    print(f"- Gen-3 minus Gen-1 over both models: {total:+.2f}; without the cell with the largest absolute difference "
          f"({big[0]} {big[1]}, {big[2]:+.2f}): {total - big[2]:+.2f}")
    counts = {}
    for group, tasks in (("position", POSITION_TASKS), ("same text", SAME_TEXT_TASKS)):
        mine = [c[2] for c in cells if c[1] in tasks]
        counts[group] = [sum(1 for x in mine if x > EPS), sum(1 for x in mine if abs(x) <= EPS),
                         sum(1 for x in mine if x < -EPS)]
        print(f"- Model-task cells, {group} tasks ({len(mine)} cells): Gen-3 above Gen-1 in {counts[group][0]}, "
              f"equal in {counts[group][1]}, below in {counts[group][2]} (layout scores)")
    print(f"- The two cells named beforehand (raw counts): {reading_counts}. Reading fixed beforehand: {reading}.")

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "gen3_dev.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["model", "task", "program", "successes", "seeds", "layout_score", "layouts"])
            w.writerows(rows)
        with open(out / "gen3_vs_gen1_episodes.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["model", "task", "group", "identical", "prompt_first", "reply_first", "length_only",
                        "solved_gen3_only", "solved_gen1_only"])
            w.writerows(table)
        decision = dict(outcome=outcome, eligible_for_further_evaluation=outcome == "passed",
                        g1_and_g2_hold=None if defect else bool(gate),
                        g1_and_g2_hold_by_raw_version=None if defect else bool(gate_raw),
                        selection_scores=sel, raw_scores=rw,
                        qwen_stick_push_layout_score=dict(gen3=stick3, gen1=stick1),
                        qwen_stick_push_raw=dict(gen3=raw3, gen1=raw1),
                        same_text_pairs_with_prompt_first=defect,
                        invalid_replies={k: dict(invalid=b, steps=s) for k, (b, s) in invalid.items()},
                        interpretable=bool(interpretable), two_cell_reading=reading,
                        two_cell_counts=reading_counts,
                        cells_above_equal_below=counts, expect_commit=a.expect_commit, gen3_sha=GEN3_SHA)
        with open(out / "gen3_gate.json", "w", encoding="utf-8") as f:
            json.dump(decision, f, indent=2)
    if defect:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
