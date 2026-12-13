"""summarize_parser_sensitivity.py - analysis of results/learned-feedback-eval/gen2/EXTENSION-PARSER.md.

Gen-1 against Gen-0 under the corrected action parser (--parse_corrected / PARSE_CORRECTED=1 of run_vllm_meta.py),
for Gemma-4-E4B-it and Qwen4-35B-A3B-FP8, next to the stored runs read with the registered parser. The loader and the
two tests are imported from summarize_gen2.py, which is not changed.

    python summarize_parser_sensitivity.py --stored-gemma runs_fresh32 --stored-qwen4 runs_models32 \
        --rerun runs_fresh32_parsefix --models gemma-4-e4b,qwen4-35b --out parser_out \
        --expect-evaluator <12 hex> --expect-parser <12 hex> --expect-commit <40 hex>
    python summarize_parser_sensitivity.py --determinism-only --stored-gemma runs_fresh32 --stored-qwen4 runs_models32 \
        --rerun runs_fresh32_parsefix --models gemma-4-e4b,qwen4-35b --out parser_out \
        --expect-evaluator <12 hex> --expect-parser <12 hex> --expect-commit <40 hex>
    python summarize_parser_sensitivity.py --selftest --stored-gemma runs_fresh32 --stored-qwen4 runs_models32

Run roots: <stored dir>/<tag>-gen0|gen1 and <rerun>/<tag>-gen0|gen1. --models has no default. A model named in
--models must have both re-run arms and both stored arms complete (every expected seed finished exactly once, the
expected program hash) and every re-run episode must carry in meta.json "parse_corrected": true, "evaluator_sha" equal
to --expect-evaluator, "parser_sha" equal to --expect-parser and "code_commit" equal to --expect-commit. Every re-run
step with a raw_reply is replayed: parse_action(raw_reply, corrected=True, cut=...) must equal the stored action of a
valid step and be None for an invalid step, and parse_changed must equal (registered parse != corrected parse). cut is
completion_tokens of the step >= max_tokens of meta.json (default 256). Anything else is listed under PROBLEMS and the
script exits with status 1 without printing a result. --determinism-only prints steps 1 and 2 for all models, with
counts of episodes and every first differing step, and neither reads nor prints a success flag or success count; a
full run prints the same block first, for all models, before any model section; the number of unchanged episodes whose
success flag differs is printed later, in the model section, and written to parser_sensitivity_determinism_flags.csv.
--selftest builds a fake re-run from the stored arms in a temporary folder, which is removed, and checks the routines.
"""
import argparse
import contextlib
import csv
import io
import json
import re
import pathlib
import shutil
import sys
import tempfile

from action_parser import parse_action, parse_changes
from summarize_gen2 import FRESH_SEEDS, SHA, TASKS, load, mcnemar, sign_flip

# tag -> (name, stored successes Gen-0, Gen-1, registered McNemar p, registered sign-flip p, only Gen-1, only Gen-0)
REGISTERED = {
    "gemma-4-e4b": ("Gemma-4-E4B-it", 72, 82, 0.2750, 0.1345, 39, 29),
    "qwen4-35b": ("Qwen4-35B-A3B-FP8", 164, 185, 0.0396, 0.0677, 58, 37),
}
END = "This is a sensitivity analysis added after the results were read; the registered result stands."
# The determinism sentences of the registration ("Reading rules"), printed after the model's name and a colon.
DET_SAME = ("In all {n} episodes in which no stored reply changes under the corrected parser, the re-run executed the "
            "same actions as the stored run. This subset is selected by reply style and does not cover the changed "
            "episodes.")
DET_OTHER = ("In {k} of {n} episodes in which no stored reply changes under the corrected parser, the re-run executed "
             "other actions than the stored run. Episodes with the same executed actions up to that step can therefore "
             "differ between two runs. This can come from the server itself or from server state left by other "
             "episodes that took another path; the design cannot separate the two. No difference between the re-run "
             "and the registered counts is attributed to the parser for this model.")


def read_json(path):
    """Parsed JSON file, or {} if it is missing or unreadable."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def max_tokens_of(run):
    """max_tokens of the episode (meta.json), 256 if absent."""
    m = read_json(run / "meta.json").get("max_tokens")
    return 256 if m is None else int(m)


def is_cut(rec, max_tokens):
    """The reply reached the token limit; a missing completion_tokens counts as 0."""
    return int(rec.get("completion_tokens") or 0) >= max_tokens


def episodes(root, with_success=True):
    """{(task, seed): dict(actions, rules, success, run)} for one <root>/facts tree; replies are read for the rule.
    With with_success False no success field is read and success is None."""
    out = {}
    for task in TASKS:
        for run in sorted((pathlib.Path(root) / "facts" / f"llf-metaworld-{task}-v2").glob("run_*")):
            try:
                s = json.load(open(run / "summary.json", encoding="utf-8"))
            except (OSError, ValueError):
                continue
            max_tokens = max_tokens_of(run)
            actions, rules = [], []
            with open(run / "steps.jsonl", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        if isinstance(rec.get("raw_reply"), str):
                            actions.append((rec.get("t"), rec.get("action")))
                            rules.append(parse_changes(rec["raw_reply"], cut=is_cut(rec, max_tokens))[2])
            out[(task, s.get("seed"))] = dict(actions=actions, rules=rules,
                                              success=bool(s.get("success")) if with_success else None,
                                              run=run.name, steps=int(s.get("steps") or 0),
                                              invalid=int(s.get("invalid_replies") or 0))
    return out


def first_difference(a, b):
    """Step number of the first executed action that differs, or None if the sequences are equal."""
    for x, y in zip(a, b):
        if x != y:
            return x[0]
    if len(a) != len(b):
        return min(len(a), len(b)) + 1
    return None


def check_rerun(root, expect, problems):
    """Meta fields and replay of every step of one re-run arm; no success field is read."""
    bad = dict(parse_corrected=0, evaluator_sha=0, parser_sha=0, code_commit=0, max_tokens=0)
    n_mis, first, n_steps, n_no_tokens = 0, [], 0, 0
    for task in TASKS:
        for run in sorted((pathlib.Path(root) / "facts" / f"llf-metaworld-{task}-v2").glob("run_*")):
            meta = read_json(run / "meta.json")
            bad["parse_corrected"] += meta.get("parse_corrected") is not True
            bad["evaluator_sha"] += meta.get("evaluator_sha") != expect["evaluator"]
            bad["parser_sha"] += meta.get("parser_sha") != expect["parser"]
            bad["code_commit"] += meta.get("code_commit") != expect["commit"]
            bad["max_tokens"] += meta.get("max_tokens") != 256
            seed = read_json(run / "summary.json").get("seed", run.name)
            max_tokens = max_tokens_of(run)
            try:
                with open(run / "steps.jsonl", encoding="utf-8") as f:
                    lines = [json.loads(line) for line in f if line.strip()]
            except (OSError, ValueError):
                problems.append(f"{root}: {task} {run.name}: steps.jsonl unreadable")
                continue
            for rec in lines:
                raw = rec.get("raw_reply")
                if not isinstance(raw, str):
                    continue
                n_steps += 1
                tokens = rec.get("completion_tokens")
                counted = isinstance(tokens, int) and not isinstance(tokens, bool)
                n_no_tokens += not (counted and (tokens >= 1 or (tokens == 0 and not raw.strip())))
                cut = is_cut(rec, max_tokens)
                act = parse_action(raw, corrected=True, cut=cut)
                reg, cor, _ = parse_changes(raw, cut=cut)
                good = (act is None) if rec.get("invalid") else (act == rec.get("action"))
                good = good and rec.get("parse_changed") is (reg != cor)
                if not good:
                    n_mis += 1
                    if len(first) < 3:
                        first.append(f"({task}, {seed}, {rec.get('t')})")
    for field, n in bad.items():
        if n:
            what = "without parse_corrected true" if field == "parse_corrected" else f"with {field} other than expected"
            problems.append(f"{root}: {n} episodes {what} in meta.json")
    if n_no_tokens:
        problems.append(f"{root}: {n_no_tokens} of {n_steps} steps with a reply have no completion_tokens (at least 1 "
                        f"for a reply that is not empty), so the token limit cannot be checked")
    if n_mis:
        problems.append(f"{root}: replay: {n_mis} of {n_steps} steps differ from the stored action, invalid flag or "
                        f"parse_changed; first (task, seed, step): " + ", ".join(first))


def invalid_share(eps):
    steps = sum(e["steps"] for e in eps.values())
    return sum(e["invalid"] for e in eps.values()) / steps if steps else 0.0


def analyze(tag, stored_dir, rerun_dir, problems, expect):
    """Load and check the four arms of one model. Returns None (and fills problems) if anything is wrong."""
    arms = {}
    for gen in ("0", "1"):
        sha = SHA[f"Gen-{gen}"]
        arms[gen] = dict(
            stored=load(pathlib.Path(stored_dir) / f"{tag}-gen{gen}", TASKS, FRESH_SEEDS, sha, problems, False),
            rerun=load(pathlib.Path(rerun_dir) / f"{tag}-gen{gen}", TASKS, FRESH_SEEDS, sha, problems, False))
        if (pathlib.Path(rerun_dir) / f"{tag}-gen{gen}" / "facts").is_dir():
            check_rerun(pathlib.Path(rerun_dir) / f"{tag}-gen{gen}", expect, problems)
    if any(len(d) != len(TASKS) for a in arms.values() for d in a.values()):
        return None
    return arms


def determinism(tag, stored_dir, rerun_dir):
    """Per arm: episodes without a changed stored reply, compared with the re-run. No success field is read."""
    rows = []
    for gen in ("0", "1"):
        st = episodes(pathlib.Path(stored_dir) / f"{tag}-gen{gen}", False)
        rr = episodes(pathlib.Path(rerun_dir) / f"{tag}-gen{gen}", False)
        keys = sorted(k for k in st if not any(st[k]["rules"]))
        same, diff, firsts = 0, 0, []
        for k in keys:
            d = first_difference(st[k]["actions"], rr[k]["actions"])
            if d is None:
                same += 1
            else:
                diff += 1
                firsts.append((k[0].replace("llf-metaworld-", "").replace("-v2", ""), k[1], d))
        rows.append(dict(arm=f"{tag}-gen{gen}", n=len(keys), same=same, diff=diff, firsts=firsts, total=len(st)))
    return rows


def determinism_flags(tag, stored_dir, rerun_dir):
    """Per arm: number of episodes without a changed stored reply whose success flag differs (full run only)."""
    rows = []
    for gen in ("0", "1"):
        st = episodes(pathlib.Path(stored_dir) / f"{tag}-gen{gen}")
        rr = episodes(pathlib.Path(rerun_dir) / f"{tag}-gen{gen}")
        rows.append(dict(arm=f"{tag}-gen{gen}",
                         flag=sum(st[k]["success"] != rr[k]["success"] for k in st if not any(st[k]["rules"]))))
    return rows


def changed_episodes(tag, stored_dir, rerun_dir):
    rows = []
    for gen in ("0", "1"):
        st = episodes(pathlib.Path(stored_dir) / f"{tag}-gen{gen}")
        rr = episodes(pathlib.Path(rerun_dir) / f"{tag}-gen{gen}")
        keys = [k for k in sorted(st) if any(st[k]["rules"])]
        by_rule = {r: sum(r in st[k]["rules"] for k in keys) for r in ("minus", "arithmetic", "list", "no action")}
        both = sum(st[k]["success"] and rr[k]["success"] for k in keys)
        only_st = sum(st[k]["success"] and not rr[k]["success"] for k in keys)
        only_rr = sum(rr[k]["success"] and not st[k]["success"] for k in keys)
        rows.append(dict(arm=f"{tag}-gen{gen}", n=len(keys), by_rule=by_rule,
                         stored=sum(st[k]["success"] for k in keys), rerun=sum(rr[k]["success"] for k in keys),
                         both=both, only_stored=only_st, only_rerun=only_rr))
    return rows


def sentence_pair(name, x, y, p_mc, p_flip, reg):  # x: Gen-1 successes, y: Gen-0 successes
    """Sentence of the registration for the pair comparison under the corrected parser."""
    head = (f"Under the corrected parser {name} solves {x} of 288 episodes under Gen-1 and {y} under Gen-0 "
            f"(McNemar p = {p_mc:.4f}, sign-flip p = {p_flip:.4f}); registered: {reg[2]} and {reg[1]} "
            f"(McNemar p = {reg[3]:.4f}, sign-flip p = {reg[4]:.4f}). ")
    lo = (p_mc < 0.05, p_flip < 0.05)
    if not any(lo):
        mid = "Both p-values are at or above 0.05: no difference between Gen-1 and Gen-0 is shown under the corrected parser. "
    elif all(lo):
        more = "more" if x > y else "fewer"
        mid = (f"Both p-values are below 0.05 and Gen-1 solved {more} episodes than Gen-0; they are raw values, "
               f"are not Holm-adjusted and enter no family. ")
    else:
        mid = "The two tests disagree at 0.05, so a difference is not established (A4). "
    return head + mid + END


def sentence_determinism(name, rows):
    n = sum(r["n"] for r in rows)
    k = sum(r["diff"] for r in rows)
    if k == 0:
        return f"{name}: " + DET_SAME.format(n=n)
    return f"{name}: " + DET_OTHER.format(k=k, n=n)


def print_determinism(models, stored, rerun_dir):
    """Section (ii) for all models: episode counts and every first differing step; no success flag, no success count.
    Returns {tag: rows}."""
    dets = {}
    print("## Determinism (episodes without a changed stored reply; no success count is printed here)\n")
    print("For the episodes in which no stored reply changes under the corrected parser, the executed actions of the "
          "re-run are compared with the stored run; k is the number of these episodes that differ. The subset is "
          "selected by reply style and does not cover the changed episodes.\n")
    for tag in models:
        name = REGISTERED[tag][0]
        det = dets[tag] = determinism(tag, stored[tag], rerun_dir)
        print(f"### {name}\n")
        print("| Arm | episodes | same actions | other actions |\n|---|---:|---:|---:|")
        for r in det:
            print(f"| {r['arm']} | {r['n']} of {r['total']} | {r['same']} | {r['diff']} |")
        for r in det:
            if r["firsts"]:
                print(f"\nFirst differing step, {r['arm']} (task, seed, step): "
                      + "; ".join(f"{t} {s_} {d}" for t, s_, d in r["firsts"]))
        print(f"\nk = {sum(r['diff'] for r in det)} of {sum(r['n'] for r in det)} episodes differ.\n")
    return dets


def write_determinism_csv(out, dets):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "parser_sensitivity_determinism.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["arm", "episodes", "same", "different", "first_differing_steps"])
        for tag in dets:
            for r in dets[tag]:
                w.writerow([r["arm"], r["n"], r["same"], r["diff"],
                            ";".join(f"{t}:{s_}:{d}" for t, s_, d in r["firsts"])])


def write_flags_csv(out, flags):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "parser_sensitivity_determinism_flags.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["arm", "success_flag_differs"])
        for tag in flags:
            for r in flags[tag]:
                w.writerow([r["arm"], r["flag"]])


def report(models, stored, rerun_dir, expect, out=None, det_only=False):
    """Print the sections (i)-(vii) for every model. Returns the numbers for the self-test."""
    problems, loaded = [], {}
    for tag in models:
        loaded[tag] = analyze(tag, stored[tag], rerun_dir, problems, expect)
    if problems or any(v is None for v in loaded.values()):
        print("## PROBLEMS\n")
        for line in problems:
            print("- " + line)
        return None
    print("(i) Completeness: all arms hold the 288 expected episodes with the expected program hash; every re-run "
          "episode has parse_corrected true, the expected evaluator, parser and commit, and replays under the corrected "
          "parser.\n")
    dets = print_determinism(models, stored, rerun_dir)
    if det_only:
        if out:
            write_determinism_csv(out, dets)
        return {tag: dict(k=sum(r["diff"] for r in dets[tag]), det=dets[tag]) for tag in models}
    results, test_rows, task_rows = {}, [], []
    flags = {tag: determinism_flags(tag, stored[tag], rerun_dir) for tag in models}
    for tag in models:
        name, *reg = REGISTERED[tag]
        arms = loaded[tag]
        print(f"## {name}\n")
        print("### (i) Completeness\n\nBoth re-run arms and both stored arms hold the 288 expected episodes with the "
              "expected program hash; every re-run episode has parse_corrected true, the expected evaluator, parser and commit, "
              "and replays under the corrected parser.\n")
        det = dets[tag]
        k = sum(r["diff"] for r in det)
        print("### (ii) Determinism, success flags (counts and first differing steps are printed above)\n")
        print("| Arm | episodes | other actions | success flag differs |\n|---|---:|---:|---:|")
        for r, fr in zip(det, flags[tag]):
            print(f"| {r['arm']} | {r['n']} of {r['total']} | {r['diff']} | {fr['flag']} |")
        print(f"\nk = {k} of {sum(r['n'] for r in det)} episodes differ.\n")
        print("### (iii) Episodes with at least one changed stored reply\n")
        chg = changed_episodes(tag, stored[tag], rerun_dir)
        print("| Arm | episodes | minus | arithmetic | list | no action | solved, stored | solved, re-run | "
              "both | only stored | only re-run |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in chg:
            b = r["by_rule"]
            print(f"| {r['arm']} | {r['n']} | {b['minus']} | {b['arithmetic']} | {b['list']} | {b['no action']} | "
                  f"{r['stored']} | {r['rerun']} | {r['both']} | {r['only_stored']} | {r['only_rerun']} |")
        print("\nAn episode is counted under every rule that occurs in one of its replies.\n")
        g0, g1 = arms["0"]["rerun"], arms["1"]["rerun"]
        pairs, only_new, only_old, p_mc = mcnemar(g1, g0)
        layouts, diff, p_flip = sign_flip(g1, g0)
        x = sum(sum(g1[t].values()) for t in TASKS)
        y = sum(sum(g0[t].values()) for t in TASKS)
        print("### (iv) Gen-1 against Gen-0 under the corrected parser (raw p-values)\n")
        print("| Task | Gen-0 | Gen-1 | only Gen-1 / only Gen-0 |\n|---|---:|---:|---:|")
        for t in TASKS:
            tp, tn, to, _ = mcnemar(g1, g0, [t])
            print(f"| {t} | {sum(g0[t].values())} | {sum(g1[t].values())} | {tn} / {to} |")
            task_rows.append([name, t, sum(g0[t].values()), sum(g1[t].values()), tn, to, tp])
        print(f"| **nine tasks (of 288)** | **{y}** | **{x}** | **{only_new} / {only_old}** |\n")
        print(f"- Re-run: {pairs} pairs, {only_new} only Gen-1 solved, {only_old} only Gen-0 solved, McNemar p = "
              f"{p_mc:.4f}; layout-level: {layouts} layouts, sum of differences {diff:+d}, sign-flip p = {p_flip:.4f}")
        print(f"- Registered: {reg[1]} against {reg[0]}, {reg[4]} only Gen-1 solved, {reg[5]} only Gen-0 solved, "
              f"McNemar p = {reg[2]:.4f}, sign-flip p = {reg[3]:.4f}\n")
        test_rows.append([name, pairs, x, y, only_new, only_old, p_mc, layouts, diff, p_flip])
        print("### (v) Each re-run arm against its stored arm\n")
        print("| Arm | stored | re-run | only re-run solved | only stored solved |\n|---|---:|---:|---:|---:|")
        for gen in ("0", "1"):
            st, rr = arms[gen]["stored"], arms[gen]["rerun"]
            _, a, b, _ = mcnemar(rr, st)
            print(f"| {tag}-gen{gen} | {sum(sum(st[t].values()) for t in TASKS)} | "
                  f"{sum(sum(rr[t].values()) for t in TASKS)} | {a} | {b} |")
        print("\n### (vi) Invalid replies\n")
        print("| Arm | stored | re-run |\n|---|---:|---:|")
        for gen in ("0", "1"):
            s_, r_ = (invalid_share(episodes(pathlib.Path(d) / f"{tag}-gen{gen}", False)) for d in (stored[tag], rerun_dir))
            print(f"| {tag}-gen{gen} | {100 * s_:.2f}% | {100 * r_:.2f}% |")
        print("\n### (vii) Sentences of the registration\n")
        print("- " + sentence_determinism(name, det))
        print("- " + sentence_pair(name, x, y, p_mc, p_flip, (name, reg[0], reg[1], reg[2], reg[3])))
        print()
        results[tag] = dict(k=k, x=x, y=y, p_mcnemar=p_mc, p_sign_flip=p_flip, only_new=only_new, only_old=only_old,
                            changed_outcomes=sum(r["only_stored"] + r["only_rerun"] for r in chg), det=det)
    if out:
        out = pathlib.Path(out)
        out.mkdir(parents=True, exist_ok=True)

        def write(fname, header, rows):
            with open(out / fname, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(header)
                w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in row] for row in rows])
        write("parser_sensitivity_tests.csv", ["model", "pairs", "gen1", "gen0", "only_gen1", "only_gen0",
                                               "p_mcnemar", "layouts", "sum_layout_differences", "p_sign_flip"], test_rows)
        write("parser_sensitivity_per_task.csv", ["model", "task", "gen0", "gen1", "only_gen1", "only_gen0", "pairs"],
              task_rows)
        write_determinism_csv(out, dets)
        write_flags_csv(out, flags)
    return results


FAKE = dict(evaluator="0123456789ab", parser="ba9876543210", commit="c" * 40)


def selftest(stored, models):
    """Fake re-run = copies of the stored arms with the fields the evaluator writes under the flag; expect k = 0, no
    changed outcome, the registered values; then mutations that must be caught."""
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="parser_selftest_"))
    ok = True

    def expect(cond, what):
        nonlocal ok
        print(("ok   " if cond else "FAIL ") + what)
        ok = ok and cond

    def run_dir(tag, gen, key):
        st = episodes(tmp / f"{tag}-{gen}", False)
        return tmp / f"{tag}-{gen}" / "facts" / f"llf-metaworld-{key[0]}-v2" / st[key]["run"]

    def mutate(path, fn):
        """Apply fn to the parsed JSON of a file (a list of records for steps.jsonl); returns the original bytes."""
        raw = path.read_bytes()
        if path.suffix == ".jsonl":
            recs = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
            fn(recs)
            path.write_bytes(("\n".join(json.dumps(r) for r in recs) + "\n").encode("utf-8"))
        else:
            m = json.loads(raw.decode("utf-8"))
            fn(m)
            path.write_bytes(json.dumps(m, indent=2).encode("utf-8"))
        return raw

    def problems_of(tag):
        pr = []
        analyze(tag, stored[tag], tmp, pr, FAKE)
        return pr

    def quiet(fn, *a, **kw):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = fn(*a, **kw)
        return res, buf.getvalue()
    try:
        for tag in models:
            for gen in ("0", "1"):
                shutil.copytree(pathlib.Path(stored[tag]) / f"{tag}-gen{gen}", tmp / f"{tag}-gen{gen}")
        for meta in tmp.glob("*/facts/*/run_*/meta.json"):
            def set_meta(m):
                m.update(parse_corrected=True, evaluator_sha=FAKE["evaluator"], parser_sha=FAKE["parser"],
                         code_commit=FAKE["commit"])
            mutate(meta, set_meta)
        # Every step is recomputed from the stored raw_reply with the corrected parser, as the evaluator writes it with
        # the flag on. Success flags in summary.json are copied from the stored arms, so the reference case reproduces
        # the registered values by construction; an invalid step keeps the stored (hold) action.
        for steps in tmp.glob("*/facts/*/run_*/steps.jsonl"):
            max_tokens = max_tokens_of(steps.parent)

            def recompute(recs):
                for rec in recs:
                    if isinstance(rec.get("raw_reply"), str):
                        cut = is_cut(rec, max_tokens)
                        act = parse_action(rec["raw_reply"], corrected=True, cut=cut)
                        if act is not None:
                            rec["action"] = act
                        rec["invalid"] = act is None
                        reg, cor, _ = parse_changes(rec["raw_reply"], cut=cut)
                        rec["parse_changed"] = reg != cor
                        if not rec.get("completion_tokens"):      # older stored arms do not record it: not cut
                            rec["completion_tokens"] = 1
            mutate(steps, recompute)
        res = report(models, stored, tmp, FAKE)
        expect(res is not None, "fake re-run is complete")
        if res:
            for tag in models:
                name, g0, g1, p_mc, p_flip, _, _ = REGISTERED[tag]
                r = res[tag]
                expect(r["k"] == 0, f"{name}: k = 0")
                expect(r["changed_outcomes"] == 0, f"{name}: no changed outcome")
                expect((r["y"], r["x"]) == (g0, g1), f"{name}: successes {r['y']} and {r['x']}")
                expect(abs(r["p_mcnemar"] - p_mc) < 5e-5 and abs(r["p_sign_flip"] - p_flip) < 5e-5,
                       f"{name}: p-values {r['p_mcnemar']:.4f} and {r['p_sign_flip']:.4f}")
                expect((r["only_new"], r["only_old"]) == REGISTERED[tag][5:7],
                       f"{name}: discordant pairs {r['only_new']} and {r['only_old']}")
                n_un = sum(row["n"] for row in r["det"])
                expect(sentence_determinism(name, r["det"]) == f"{name}: In all {n_un} episodes in which no stored reply "
                       "changes under the corrected parser, the re-run executed the same actions as the stored run. This "
                       "subset is selected by reply style and does not cover the changed episodes.",
                       f"{name}: the k = 0 sentence is the registered sentence")
            # the pair comparison must come from the re-run arms: one flipped success flag of a re-run Gen-1 episode
            # moves the Gen-1 count by one and leaves the Gen-0 count
            tag0 = models[0]
            summ = next((tmp / f"{tag0}-gen1").glob("facts/*/run_01/summary.json"))
            was = bool(json.loads(summ.read_text(encoding="utf-8")).get("success"))
            orig = mutate(summ, lambda m: m.update(success=not m.get("success")))
            res2, _ = quiet(report, models, stored, tmp, FAKE)
            summ.write_bytes(orig)
            expect(res2 is not None and res2[tag0]["x"] == res[tag0]["x"] + (-1 if was else 1)
                   and res2[tag0]["y"] == res[tag0]["y"]
                   and res2[tag0]["only_new"] + res2[tag0]["only_old"] != res[tag0]["only_new"] + res[tag0]["only_old"],
                   "a flipped success flag of a re-run episode moves the Gen-1 count and the discordant pairs")
        tag = models[0]
        st = episodes(tmp / f"{tag}-gen0", False)
        key = next(k for k in sorted(st) if not any(st[k]["rules"]) and len(st[k]["actions"]) >= 3)
        rdir = run_dir(tag, "gen0", key)
        # determinism-only: one success flag flipped in an unchanged episode must change neither stdout nor CSV
        _, out_a = quiet(report, models, stored, tmp, FAKE, str(tmp / "_out_a"), True)
        orig = mutate(rdir / "summary.json", lambda m: m.update(success=not m.get("success")))
        _, out_b = quiet(report, models, stored, tmp, FAKE, str(tmp / "_out_b"), True)
        (rdir / "summary.json").write_bytes(orig)
        csv_a = (tmp / "_out_a" / "parser_sensitivity_determinism.csv").read_bytes()
        csv_b = (tmp / "_out_b" / "parser_sensitivity_determinism.csv").read_bytes()
        expect(out_a == out_b and csv_a == csv_b, "determinism-only: a flipped success flag changes neither stdout nor CSV")
        header = csv_a.decode("utf-8").splitlines()[0]
        expect(header == "arm,episodes,same,different,first_differing_steps" and "success" not in header,
               "determinism-only CSV has no success column")
        expect(not (tmp / "_out_a" / "parser_sensitivity_determinism_flags.csv").exists(),
               "determinism-only writes no flags file")
        # full run: the flag count is printed and written to the second file
        _, out_c = quiet(report, models, stored, tmp, FAKE, str(tmp / "_out_c"))
        orig = mutate(rdir / "summary.json", lambda m: m.update(success=not m.get("success")))
        flags = determinism_flags(tag, stored[tag], tmp)
        (rdir / "summary.json").write_bytes(orig)
        expect(flags[0]["flag"] == 1, "full run: one flipped success flag of an unchanged episode is counted")
        expect((tmp / "_out_c" / "parser_sensitivity_determinism_flags.csv").read_text(encoding="utf-8")
               .startswith("arm,success_flag_differs\n"), "full run writes parser_sensitivity_determinism_flags.csv")
        # mutation 1: change one executed action of an episode without a changed reply -> k = 1 at that step
        spath = rdir / "steps.jsonl"

        def alter(recs):
            for rec in recs:
                if rec.get("t") == 2:
                    rec["action"] = "[0.0, 0.0, 0.0, 0.0]" if rec["action"] != "[0.0, 0.0, 0.0, 0.0]" else "[1.0, 1.0, 1.0, 1.0]"
        orig = mutate(spath, alter)
        det = determinism(tag, stored[tag], tmp)
        expect(sum(r["diff"] for r in det) == 1 and det[0]["firsts"][0][2] == 2, "mutated action is found at step 2: k = 1")
        n_un = sum(r["n"] for r in det)
        expect(sentence_determinism(REGISTERED[tag][0], det) == f"{REGISTERED[tag][0]}: In 1 of {n_un} episodes in which "
               "no stored reply changes under the corrected parser, the re-run executed other actions than the stored run. "
               "Episodes with the same executed actions up to that step can therefore differ between two runs. This can "
               "come from the server itself or from server state left by other episodes that took another path; the design "
               "cannot separate the two. No difference between the re-run and the registered counts is attributed to the "
               "parser for this model.", "k = 1 gives the registered k > 0 sentence")
        spath.write_bytes(orig)
        # mutation 2: a re-run episode without parse_corrected is a problem
        meta = next((tmp / f"{tag}-gen1").glob("facts/*/run_01/meta.json"))
        orig = mutate(meta, lambda m: m.pop("parse_corrected"))
        expect(any("parse_corrected" in p for p in problems_of(tag)), "missing parse_corrected is reported")
        meta.write_bytes(orig)
        # mutation 3: wrong evaluator_sha, parser_sha, code_commit
        for field in ("evaluator_sha", "parser_sha", "code_commit"):
            orig = mutate(meta, lambda m: m.update({field: "0" * (40 if field == "code_commit" else 12)}))
            expect(any(field in p for p in problems_of(tag)), f"wrong {field} is reported")
            meta.write_bytes(orig)
        orig = mutate(meta, lambda m: m.update(max_tokens=128))
        expect(any("max_tokens" in p for p in problems_of(tag)), "a max_tokens other than 256 is reported")
        meta.write_bytes(orig)
        expect(problems_of(tag) == [], "the unmutated fake re-run has no problem")
        # mutation 4: replay
        def change_action(recs):
            for rec in recs:
                if rec.get("t") == 2 and isinstance(rec.get("raw_reply"), str):
                    rec["action"] = "[0.0, 0.0, 0.0, 0.0]" if rec["action"] != "[0.0, 0.0, 0.0, 0.0]" else "[1.0, 1.0, 1.0, 1.0]"

        def flip_changed(recs):
            for rec in recs:
                if rec.get("t") == 2 and isinstance(rec.get("raw_reply"), str):
                    rec["parse_changed"] = not rec["parse_changed"]
        for what, fn in (("an altered stored action", change_action), ("a flipped parse_changed", flip_changed)):
            orig = mutate(spath, fn)
            expect(any("replay" in p for p in problems_of(tag)), f"replay reports {what}")
            spath.write_bytes(orig)

        def drop_tokens(recs):
            for rec in recs:
                if rec.get("t") == 2:
                    rec.pop("completion_tokens", None)
        orig = mutate(spath, drop_tokens)
        expect(any("completion_tokens" in p for p in problems_of(tag)), "a step without completion_tokens is reported")
        spath.write_bytes(orig)
        expect(problems_of(tag) == [], "after the mutations are undone the fake re-run has no problem")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    expect(not tmp.exists(), "temporary folder removed")
    print("SELFTEST " + ("PASSED" if ok else "FAILED"))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stored-gemma", help="folder holding gemma-4-e4b-gen0 and -gen1")
    ap.add_argument("--stored-qwen4", help="folder holding qwen4-35b-gen0 and -gen1")
    ap.add_argument("--rerun", help="folder holding the four re-run arms <tag>-gen0|gen1")
    ap.add_argument("--models", help="comma list of tags: " + ", ".join(REGISTERED))
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--determinism-only", action="store_true",
                    help="print steps 1 and 2 for all models; no success flag is printed, written or counted")
    ap.add_argument("--expect-evaluator", help="sha256 prefix (12 hex) of run_vllm_meta.py as loaded by the re-runs")
    ap.add_argument("--expect-parser", help="sha256 prefix (12 hex) of action_parser.py as loaded by the re-runs")
    ap.add_argument("--expect-commit", help="git commit (40 hex) recorded as code_commit in meta.json of the re-runs")
    a = ap.parse_args()
    models = [m for m in (a.models or ",".join(REGISTERED)).split(",") if m]
    if not a.selftest and not a.models:
        ap.error("--models is required")
    unknown = [m for m in models if m not in REGISTERED]
    if unknown:
        ap.error(f"unknown model tags {unknown}")
    stored = {"gemma-4-e4b": a.stored_gemma, "qwen4-35b": a.stored_qwen4}
    missing = [m for m in models if not stored[m]]
    if missing:
        ap.error(f"no stored folder for {missing}")
    if a.selftest:
        sys.exit(0 if selftest(stored, models) else 1)
    if not a.rerun:
        ap.error("--rerun is required")
    if a.determinism_only and not a.models:
        ap.error("--models is required")
    for opt, n in (("expect_evaluator", 12), ("expect_parser", 12), ("expect_commit", 40)):
        v = getattr(a, opt)
        if not v or not re.fullmatch(r"[0-9a-f]{%d}" % n, v):
            ap.error(f"--{opt.replace('_', '-')} is required: {n} lowercase hex digits")
    expect = dict(evaluator=a.expect_evaluator, parser=a.expect_parser, commit=a.expect_commit)
    print("Models: " + ", ".join(models) + "\n")
    if report(models, stored, a.rerun, expect, a.out, a.determinism_only) is None:
        sys.exit(1)


if __name__ == "__main__":
    main()
