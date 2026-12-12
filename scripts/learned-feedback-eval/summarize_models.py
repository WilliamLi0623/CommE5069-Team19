"""summarize_models.py - tables and tests of results/learned-feedback-eval/gen2/EXTENSION-MODELS.md.

Gen-1 against Gen-0 on the 32 fresh-layout seeds for the added models. The loader, the two tests and the Holm
adjustment are imported from summarize_gen2.py, which is not changed.

    python summarize_models.py --check runs_fresh32 --old-tests <gen2_fresh32_tests.csv>   # must pass first
    python summarize_models.py --fresh runs_models32 --models qwen3-14b,qwen3.8-27b,qwen4-35b \
        --old-tests <gen2_fresh32_tests.csv> --out models_out

Run roots: <fresh>/<tag>-gen0 and <fresh>/<tag>-gen1. --models is the Holm family written down beforehand
(Amendment 3, G5) and has no default. A model named in --models must have both arms complete (every expected seed
finished exactly once, no other seed, the expected program hash); anything else is listed under PROBLEMS and the
script exits with status 1 without printing a test.
"""
import argparse
import csv
import json
import pathlib
import re
import sys

from summarize_gen2 import FRESH_SEEDS, SHA, TASKS, holm, load, mcnemar, sign_flip

MODELS = [("Qwen3-14B", "qwen3-14b"), ("Qwen3.8-27B-FP8", "qwen3.8-27b"), ("Qwen4-35B-A3B-FP8", "qwen4-35b")]
OLD_MODELS = [("Qwen3.5-9B", "qwen3.5-9b"), ("Gemma-4-E4B-it", "gemma-4-e4b")]
FLOOR, CEILING, MAX_INVALID = 29, 259, 0.05          # reading rule R0
_N = r"[-+]?(?:\d+\.?\d*|\.\d+)"
_ARITH = re.compile(rf"^\s*{_N}(?:\s*[-+*/]\s*{_N})+\s*$")   # number, then one or more "operator number"
_BRACKET = re.compile(r"\[([^\[\]]*)\]")
# The two patterns of run_vllm_meta.py (098bf0e319d6), copied so that this script needs no simulator import.
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_LABEL = re.compile(r"^\s*[*_`#>\-\s]*action[*_`\s]*:(.*)$", re.I)


def has_arithmetic(reply):
    """True if the first bracketed list of the reply has four comma-separated elements and at least one of them is
    an arithmetic expression (for example "0.14 - 0.05"). Plain numbers, with or without a sign, do not count."""
    if not isinstance(reply, str):
        return False
    m = _BRACKET.search(reply)
    if not m:
        return False
    parts = m.group(1).split(",")
    return len(parts) == 4 and any(_ARITH.match(p) for p in parts)


def has_label(reply):
    return any(_LABEL.match(line) for line in reply.splitlines())


def parsed_numbers(reply):
    """The four numbers that parse_action of run_vllm_meta.py reads from a reply, before clipping; None if invalid."""
    lines = reply.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        m = _LABEL.match(lines[i])
        if m:
            rest = m.group(1).strip().strip("*_` ")
            if not rest:
                rest = next((x.strip() for x in lines[i + 1:] if x.strip()), "")
            bracket = _BRACKET.search(rest)
            nums = re.findall(_NUM, bracket.group(1) if bracket else rest)
            if len(nums) == 4:
                return [float(x) for x in nums]
    nums = re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", reply)
    return [float(x) for x in nums[:4]] if len(nums) >= 4 else None


def scan(root, tasks=TASKS):
    """Reply counts over one <root>/facts tree (the given tasks, default the nine); no success field is read. Keys: steps, invalid, replies, no_label,
    clipped, arith_replies, arith_first ({(task, seed)}: first reply has arithmetic), arith_any (any reply has)."""
    out = dict(steps=0, invalid=0, replies=0, no_label=0, clipped=0, arith_replies=0, arith_first=set(),
               arith_any=set(), commits=set())
    for task in tasks:
        d = pathlib.Path(root) / "facts" / f"llf-metaworld-{task}-v2"
        for run in sorted(d.glob("run_*")):
            try:
                s = json.load(open(run / "summary.json"))
            except (OSError, ValueError):
                continue
            out["steps"] += int(s.get("steps") or 0)
            out["invalid"] += int(s.get("invalid_replies") or 0)
            try:
                out["commits"].add(str(json.load(open(run / "meta.json")).get("code_commit")))
            except (OSError, ValueError):
                out["commits"].add("unreadable")
            key, first = (task, s.get("seed")), True
            try:
                with open(run / "steps.jsonl", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        reply = json.loads(line).get("raw_reply")
                        if not isinstance(reply, str):   # the record of the start state has no reply
                            continue
                        out["replies"] += 1
                        out["no_label"] += not has_label(reply)
                        nums = parsed_numbers(reply)
                        out["clipped"] += bool(nums) and any(abs(v) > 1 for v in nums)
                        if has_arithmetic(reply):
                            out["arith_replies"] += 1
                            out["arith_any"].add(key)
                            if first:
                                out["arith_first"].add(key)
                        first = False
            except (OSError, ValueError):
                pass
    return out


def total(d):
    return sum(sum(d[t].values()) for t in TASKS)


def without(d, pairs):
    return {t: {s: ok for s, ok in d[t].items() if (t, s) not in pairs} for t in TASKS}


def reading_rule(x, y, shown, inv_new, inv_old):
    if max(inv_new, inv_old) > MAX_INVALID or max(x, y) <= FLOOR or min(x, y) >= CEILING:
        return "R0"
    if shown and x > y:
        return "R1"
    if shown and x < y:
        return "R2"
    return "R3"


def analyse(fresh, models, problems):
    rows = []
    for label, tag in models:
        new = load(fresh / f"{tag}-gen1", TASKS, FRESH_SEEDS, SHA["Gen-1"], problems, False)
        old = load(fresh / f"{tag}-gen0", TASKS, FRESH_SEEDS, SHA["Gen-0"], problems, False)
        if not (all(t in new for t in TASKS) and all(t in old for t in TASKS)):
            continue
        c_new, c_old = scan(fresh / f"{tag}-gen1"), scan(fresh / f"{tag}-gen0")
        pairs, only_new, only_old, p = mcnemar(new, old)
        layouts, diff, p_flip = sign_flip(new, old)
        drop = c_new["arith_first"] | c_old["arith_first"]
        drop_any = c_new["arith_any"] | c_old["arith_any"]
        new_d, old_d = without(new, drop), without(old, drop)
        new_a, old_a = without(new, drop_any), without(old, drop_any)
        rows.append(dict(model=label, tag=tag, new=new, old=old, x=total(new), y=total(old), pairs=pairs,
                         only_new=only_new, only_old=only_old, p=p, layouts=layouts, diff=diff, p_flip=p_flip,
                         inv_new=c_new["invalid"] / max(c_new["steps"], 1),
                         inv_old=c_old["invalid"] / max(c_old["steps"], 1), c_new=c_new, c_old=c_old,
                         arith_new=len(c_new["arith_first"]), arith_old=len(c_old["arith_first"]),
                         dropped=len(drop), x_d=total(new_d), y_d=total(old_d), pairs_d=mcnemar(new_d, old_d)[0],
                         dropped_any=len(drop_any), x_a=total(new_a), y_a=total(old_a),
                         pairs_a=mcnemar(new_a, old_a)[0]))
    adj, adj_flip = holm([r["p"] for r in rows]), holm([r["p_flip"] for r in rows])
    for r, a, b in zip(rows, adj, adj_flip):
        r["p_holm"], r["p_flip_holm"], r["family"] = a, b, len(rows)
        r["shown"] = max(r["p"], r["p_flip"], a, b) < 0.05
        r["rule"] = reading_rule(r["x"], r["y"], r["shown"], r["inv_new"], r["inv_old"])
    return rows


def read_old(path):
    """{model: (p_mcnemar, p_sign_flip, only_new, only_old)} for Gen-1 against Gen-0 in gen2_fresh32_tests.csv."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["new"] == "Gen-1" and r["old"] == "Gen-0":
                out[r["model"]] = (float(r["p_mcnemar"]), float(r["p_sign_flip"]), int(r["only_new"]),
                                   int(r["only_old"]))
    return out


def report(rows):
    for r in rows:
        print(f"### {r['model']}\n\n| Task | Gen-0 | Gen-1 | only Gen-1 | only Gen-0 |\n|---|---:|---:|---:|---:|")
        for task in TASKS:
            _, tn, to, _ = mcnemar(r["new"], r["old"], [task])
            print(f"| {task} | {sum(r['old'][task].values())}/{len(r['old'][task])} | "
                  f"{sum(r['new'][task].values())}/{len(r['new'][task])} | {tn} | {to} |")
        print(f"| **nine tasks** | **{r['y']}/{r['pairs']}** | **{r['x']}/{r['pairs']}** | {r['only_new']} | "
              f"{r['only_old']} |\n")
        print(f"- McNemar p = {r['p']:.4f} (Holm over {r['family']}: {r['p_holm']:.4f}); layout-level: "
              f"{r['layouts']} layouts, sum of differences {r['diff']:+d}, sign-flip p = {r['p_flip']:.4f} "
              f"(Holm: {r['p_flip_holm']:.4f})")
        print(f"- invalid steps: Gen-0 {r['inv_old']:.4f}, Gen-1 {r['inv_new']:.4f} of all steps")
        print(f"- first replies with arithmetic: Gen-0 {r['arith_old']}, Gen-1 {r['arith_new']}; without those "
              f"{r['dropped']} pairs: Gen-0 {r['y_d']}, Gen-1 {r['x_d']} of {r['pairs_d']}")
        print(f"- replies with arithmetic at any step: Gen-0 {r['c_old']['arith_replies']}, Gen-1 "
              f"{r['c_new']['arith_replies']}; without the {r['dropped_any']} pairs that hold one: Gen-0 "
              f"{r['y_a']}, Gen-1 {r['x_a']} of {r['pairs_a']}")
        for name, c in (("Gen-0", r["c_old"]), ("Gen-1", r["c_new"])):
            print(f"- {name}: {c['replies']} replies, {c['no_label']} without an Action label, {c['clipped']} with "
                  f"a value beyond 1 or -1 (clipped), {c['invalid']} invalid; code commit "
                  f"{', '.join(sorted(c['commits']))}")
        print(f"- reading rule: **{r['rule']}** (difference shown: {'yes' if r['shown'] else 'no'})\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", default="runs_models32")
    ap.add_argument("--models", default=None, help="comma-separated tags: the Holm family, written down beforehand")
    ap.add_argument("--old-tests", default=None, help="gen2_fresh32_tests.csv (the two models already tested)")
    ap.add_argument("--check", default=None, help="run root of the stored Qwen3.5-9B and Gemma fresh runs")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    problems = []

    if a.check:
        if not a.old_tests:
            sys.exit("--check needs --old-tests")
        want, rows = read_old(a.old_tests), analyse(pathlib.Path(a.check), OLD_MODELS, problems)
        bad = list(problems)
        for r in rows:
            p, p_flip, only_new, only_old = want[r["model"]]
            if (round(r["p"], 6), round(r["p_flip"], 6), r["only_new"], r["only_old"]) != \
                    (round(p, 6), round(p_flip, 6), only_new, only_old):
                bad.append(f"{r['model']}: tests differ from {a.old_tests}")
        got = {r["model"]: (r["arith_old"], r["arith_new"], r["y_d"], r["x_d"], r["pairs_d"]) for r in rows}
        if got != {"Qwen3.5-9B": (0, 0, 112, 133, 288), "Gemma-4-E4B-it": (0, 12, 69, 76, 276)}:
            bad.append(f"arithmetic counts differ from README.md: {got}")
        clipped = {r["model"]: (r["c_old"]["clipped"], r["c_new"]["clipped"]) for r in rows}
        if clipped != {"Qwen3.5-9B": (2, 15), "Gemma-4-E4B-it": (0, 8)}:
            bad.append(f"clipped-reply counts differ from README.md: {clipped}")
        if sum(r["c_old"]["replies"] + r["c_new"]["replies"] for r in rows) != 25636:
            bad.append("number of replies differs from README.md (25,636)")
        if sum(r["c_old"]["invalid"] + r["c_new"]["invalid"] for r in rows) != 1:
            bad.append("number of invalid replies differs from README.md (1)")
        if len(rows) != 2:
            bad.append("stored runs incomplete")
        report(rows)
        print("CHECK " + ("FAILED: " + "; ".join(bad) if bad else "passed: stored tests and arithmetic counts reproduced"))
        sys.exit(1 if bad else 0)

    if not a.models:
        sys.exit("--models is required: the Holm family, as a comma-separated list of tags")
    tags = a.models.split(",")
    unknown = [t for t in tags if t not in [tag for _, tag in MODELS]]
    if unknown or len(set(tags)) != len(tags):
        sys.exit(f"--models: unknown or repeated tag in {tags}")
    wanted = [m for m in MODELS if m[1] in tags]
    print(f"Holm family (--models): {', '.join(tag for _, tag in wanted)}\n")
    rows = analyse(pathlib.Path(a.fresh), wanted, problems)
    if problems or len(rows) != len(wanted):
        print("## PROBLEMS\n")
        for line in problems:
            print("- " + line)
        sys.exit(1)
    print(f"## Fresh-layout seeds, added models (facts; {len(FRESH_SEEDS)} seeds, nine tasks)\n")
    report(rows)
    every = []
    if a.old_tests:
        old = read_old(a.old_tests)
        names = [m for m, _ in OLD_MODELS] + [r["model"] for r in rows]
        ps = [old[m][0] for m, _ in OLD_MODELS] + [r["p"] for r in rows]
        fs = [old[m][1] for m, _ in OLD_MODELS] + [r["p_flip"] for r in rows]
        every = list(zip(names, ps, holm(ps), fs, holm(fs)))
        print(f"Descriptive, Holm over the two earlier models and this family, {len(names)} models (McNemar; "
              "sign-flip): " + "; ".join(f"{n} {a1:.4f}; {b1:.4f}" for n, _, a1, _, b1 in every) + "\n")
    if a.out:
        out = pathlib.Path(a.out)
        out.mkdir(parents=True, exist_ok=True)

        def write(name, header, body):
            with open(out / name, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(header)
                w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in row] for row in body])
        write("models_fresh32.csv", ["model", "task", "program", "successes", "seeds"],
              [[r["model"], t, g, sum(d[t].values()), len(d[t])] for r in rows for t in TASKS
               for g, d in (("Gen-0", r["old"]), ("Gen-1", r["new"]))])
        write("models_fresh32_per_task.csv", ["model", "task", "new_successes", "old_successes", "only_new",
                                              "only_old", "pairs"],
              [[r["model"], t, sum(r["new"][t].values()), sum(r["old"][t].values())]
               + list(mcnemar(r["new"], r["old"], [t])[1:3]) + [mcnemar(r["new"], r["old"], [t])[0]]
               for r in rows for t in TASKS])
        write("models_fresh32_tests.csv",
              ["model", "pairs", "gen1", "gen0", "only_new", "only_old", "p_mcnemar", "layouts",
               "sum_layout_differences", "p_sign_flip", "p_mcnemar_holm", "p_sign_flip_holm", "family_size",
               "invalid_share_gen0", "invalid_share_gen1", "arith_first_replies_gen0", "arith_first_replies_gen1",
               "pairs_without_arith", "gen0_without_arith", "gen1_without_arith", "pairs_without_arith_any",
               "gen0_without_arith_any", "gen1_without_arith_any", "reading_rule"],
              [[r["model"], r["pairs"], r["x"], r["y"], r["only_new"], r["only_old"], r["p"], r["layouts"],
                r["diff"], r["p_flip"], r["p_holm"], r["p_flip_holm"], r["family"], r["inv_old"], r["inv_new"],
                r["arith_old"], r["arith_new"], r["pairs_d"], r["y_d"], r["x_d"], r["pairs_a"], r["y_a"],
                r["x_a"], r["rule"]] for r in rows])
        write("models_fresh32_replies.csv",
              ["model", "program", "replies", "no_action_label", "clipped", "invalid", "steps",
               "arith_replies", "arith_first_reply_episodes", "arith_any_reply_episodes", "code_commit"],
              [[r["model"], g, c["replies"], c["no_label"], c["clipped"], c["invalid"], c["steps"],
                c["arith_replies"], len(c["arith_first"]), len(c["arith_any"]), " ".join(sorted(c["commits"]))]
               for r in rows for g, c in (("Gen-0", r["c_old"]), ("Gen-1", r["c_new"]))])
        if every:
            write("models_fresh32_all_models_holm.csv",
                  ["model", "p_mcnemar", "p_mcnemar_holm_all", "p_sign_flip", "p_sign_flip_holm_all"],
                  [list(x) for x in every])


if __name__ == "__main__":
    main()
