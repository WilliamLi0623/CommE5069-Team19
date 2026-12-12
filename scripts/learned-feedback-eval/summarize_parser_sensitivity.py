"""summarize_parser_sensitivity.py - the three analysis steps of the parser sensitivity analysis (Extension E-P).

    python summarize_parser_sensitivity.py --stored runs_fresh32 --rerun runs_fresh32_parserfix [--out DIR]

Stored runs (registered parser):   <stored>/<tag>-gen0, <stored>/<tag>-gen1
Re-runs (--parse_arithmetic):      <rerun>/<tag>-gen0 (P-0), <rerun>/<tag>-gen1 (P-1)

1. Determinism check: every P-0 episode and every P-1 episode outside the 12 registered ones, action sequence and
   success flag against the stored run.
2. The 12 episodes whose stored first reply holds arithmetic: before and after.
3. P-1 against P-0 (the one comparison of this analysis) and P-1 against the stored Gen-0 run (descriptive), with
   the exact McNemar test and the layout-level sign-flip test of summarize_gen2.py. The p-values are raw; the Holm
   family of Amendment 1 is not extended, and the registered numbers are printed beside them.

An arm is used only if it is complete and written by the expected program file (the checks of summarize_gen2.py).
Any defect is listed under PROBLEMS, nothing is analysed, and the exit status is 1.
--dry-run accepts re-run trees without the flag (for example the stored runs on both sides: k must be 0 and the
tests must equal the registered ones).
"""
import argparse
import json
import pathlib
import sys

from action_parser import parse_action
from check_parse_corpus import looks_like_arithmetic
from summarize_gen2 import FRESH_SEEDS, MODELS, SHA, TASKS, complete, load, mcnemar, sign_flip

# (task, seed) of the 12 stored Gemma-4-E4B-it Gen-1 episodes whose first reply holds arithmetic
TWELVE = sorted([("drawer-close", s) for s in (205, 206, 218, 233, 248, 257, 258, 267, 283, 326, 355)]
                + [("reach", 201)])


def episodes(root):
    """{(task, seed): episode} of one arm: executed actions, replies, steps whose parse the rule changed."""
    out = {}
    for task in TASKS:
        for run in sorted((pathlib.Path(root) / "facts" / f"llf-metaworld-{task}-v2").glob("run_*")):
            try:
                meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
                summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
                rows = [json.loads(line) for line in (run / "steps.jsonl").read_text(encoding="utf-8").splitlines()
                        if line.strip()]
            except (OSError, ValueError):
                continue
            rows = [r for r in rows if r.get("raw_reply") is not None]
            out[(task, meta.get("seed"))] = dict(
                actions=[r.get("action") for r in rows],
                replies=[r.get("raw_reply") for r in rows],
                rule_changes=[r.get("t") for r in rows
                              if parse_action(r["raw_reply"], True) != parse_action(r["raw_reply"], False)],
                flag=bool(meta.get("parse_arithmetic")),
                success=bool(summary.get("success")), steps=summary.get("steps"))
    return out


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b), 1):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b)) + 1


def pair(new, old):
    pairs, only_new, only_old, p = mcnemar(new, old)
    layouts, diff, p_flip = sign_flip(new, old)
    return dict(successes_new=sum(sum(v.values()) for v in new.values()),
                successes_old=sum(sum(v.values()) for v in old.values()),
                pairs=pairs, only_new=only_new, only_old=only_old, p_mcnemar=p,
                layouts=layouts, sum_layout_differences=diff, p_sign_flip=p_flip)


def analyse(stored, rerun, tag, dry_run=False):
    stored, rerun = pathlib.Path(stored), pathlib.Path(rerun)
    label = next((m[0] for m in MODELS if m[2] == tag), tag)
    problems = []
    roots = {"stored Gen-0": (stored / f"{tag}-gen0", "Gen-0"), "stored Gen-1": (stored / f"{tag}-gen1", "Gen-1"),
             "P-0": (rerun / f"{tag}-gen0", "Gen-0"), "P-1": (rerun / f"{tag}-gen1", "Gen-1")}
    ok, eps = {}, {}
    for name, (root, prog) in roots.items():
        ok[name] = load(root, TASKS, FRESH_SEEDS, SHA[prog], problems, False)
        eps[name] = episodes(root)
        if not complete(ok[name]):
            continue
        flagged = sum(e["flag"] for e in eps[name].values())
        if name.startswith("stored") and flagged:
            problems.append(f"{root}: {flagged} stored episodes were written with parse_arithmetic")
        if name.startswith("P-") and not dry_run and flagged != len(eps[name]):
            problems.append(f"{root}: {len(eps[name]) - flagged} episodes do not record parse_arithmetic "
                            "(not a re-run with the flag)")
    result = dict(model=label, dry_run=dry_run, problems=problems)
    if problems or not all(complete(d) for d in ok.values()):
        return result

    stored_changed = sorted(k for k, e in eps["stored Gen-1"].items() if e["rule_changes"])
    if stored_changed != TWELVE:
        problems.append(f"{roots['stored Gen-1'][0]}: the stored episodes with an arithmetic reply are not the "
                        f"registered 12 ({len(stored_changed)} found)")
    stored0_changed = sorted(k for k, e in eps["stored Gen-0"].items() if e["rule_changes"])
    if stored0_changed:
        problems.append(f"{roots['stored Gen-0'][0]}: {len(stored0_changed)} stored Gen-0 episodes hold an "
                        "arithmetic reply (none registered)")
    if problems:
        return result

    # 1. determinism
    differing, checked = [], 0
    for arm, base in (("P-0", "stored Gen-0"), ("P-1", "stored Gen-1")):
        for key in sorted(eps[arm]):
            if arm == "P-1" and key in TWELVE:
                continue
            checked += 1
            new, old = eps[arm][key], eps[base][key]
            step = first_difference(new["actions"], old["actions"])
            if step is not None:
                differing.append(dict(arm=arm, task=key[0], seed=key[1], first_differing_step=step,
                                      success_differs=new["success"] != old["success"]))
    k0 = sum(d["arm"] == "P-0" for d in differing)
    flag_only = sum(eps[arm][key]["success"] != eps[base][key]["success"]
                    for arm, base in (("P-0", "stored Gen-0"), ("P-1", "stored Gen-1"))
                    for key in eps[arm] if not (arm == "P-1" and key in TWELVE))
    result["determinism"] = dict(checked=checked, identical=checked - len(differing), k=len(differing), k0=k0,
                                 k1=len(differing) - k0, success_differs=flag_only, differing=differing)

    # 2. the 12 episodes, and anything else the rule touched or left alone in the re-run
    result["twelve"] = [dict(
        task=t, seed=s, success_before=eps["stored Gen-1"][(t, s)]["success"],
        success_after=eps["P-1"][(t, s)]["success"], steps_before=eps["stored Gen-1"][(t, s)]["steps"],
        steps_after=eps["P-1"][(t, s)]["steps"], first_action_before=eps["stored Gen-1"][(t, s)]["actions"][0],
        first_action_after=eps["P-1"][(t, s)]["actions"][0],
        later_rule_changes=[x for x in eps["P-1"][(t, s)]["rule_changes"] if x != 1]) for t, s in TWELVE]
    result["new_parse_changed"] = [
        dict(arm=arm, task=key[0], seed=key[1], steps=eps[arm][key]["rule_changes"])
        for arm in ("P-0", "P-1") for key in sorted(eps[arm])
        if eps[arm][key]["rule_changes"] and not (arm == "P-1" and key in TWELVE)]
    result["outside_grammar"] = [
        dict(arm=arm, task=key[0], seed=key[1], step=i, reply=reply)
        for arm in ("P-0", "P-1") for key in sorted(eps[arm])
        for i, reply in enumerate(eps[arm][key]["replies"], 1)
        if looks_like_arithmetic(reply) and parse_action(reply, True) == parse_action(reply, False)]

    # 3. pair comparison
    result["p1_vs_p0"] = pair(ok["P-1"], ok["P-0"])
    result["p1_vs_stored_gen0"] = pair(ok["P-1"], ok["stored Gen-0"])
    result["p0_vs_stored_gen0"] = dict(pair(ok["P-0"], ok["stored Gen-0"]), action_sequences_differ=k0)
    reg = pair(ok["stored Gen-1"], ok["stored Gen-0"])
    result["registered"] = dict(gen0=reg["successes_old"], gen1=reg["successes_new"], p_mcnemar=reg["p_mcnemar"],
                                p_sign_flip=reg["p_sign_flip"])
    if result["determinism"]["k"] == 0 and result["p1_vs_p0"]["p_mcnemar"] < 0.05 and not dry_run:
        problems.append("McNemar p below 0.05 with k = 0 contradicts the bound of the registration; check the inputs")
    return result


def sentences(r):
    """The reading rules, in their fixed order: determinism first."""
    d, t, reg, model = r["determinism"], r["p1_vs_p0"], r["registered"], r["model"]
    n0 = sum(1 for x in r["determinism"]["differing"] if x["arm"] == "P-0")
    total0 = 288
    total1 = d["checked"] - total0
    out = []
    if d["k"] == 0:
        out.append(f"Of {d['checked']} {model} episodes with no arithmetic reply, {d['identical']} reproduced action "
                   "for action under a second run, so at temperature 0 the pipeline is deterministic in this setup "
                   "and every difference below comes from the parser.")
    else:
        out.append(f"The pipeline is not deterministic at temperature 0: {d['k']} of {d['checked']} episodes "
                   f"({n0} of {total0} under Gen-0, {d['k1']} of {total1} under Gen-1) differ from the stored run, "
                   f"in {d['success_differs']} of them the success flag. A difference in the 12 episodes cannot be "
                   "attributed to the parser alone; the sensitivity result is a second sample of the same design.")
        p0 = r["p0_vs_stored_gen0"]
        out.append(f"Run-to-run variation under Gen-0: {p0['successes_new']} of {p0['pairs']} in the re-run against "
                   f"{p0['successes_old']} in the stored run ({p0['only_new'] + p0['only_old']} discordant pairs, "
                   f"{p0['action_sequences_differ']} episodes with another action sequence).")
    numbers = (f"{model} solves {t['successes_new']} of {t['pairs']} under Gen-1 and {t['successes_old']} under "
               f"Gen-0 (McNemar p = {t['p_mcnemar']:.4f}, sign-flip p = {t['p_sign_flip']:.4f})")
    if t["p_mcnemar"] < 0.05:
        out.append(f"In the re-run {numbers}; with episodes that differ between two runs of the same design, this "
                   "is described as a difference between two runs and is not used as a finding.")
    elif t["p_sign_flip"] < 0.05:
        out.append(f"Under the corrected parser {numbers}; the two tests disagree, so the difference is described "
                   "as not established (Amendment 1, A4).")
    else:
        out.append(f"With the arithmetic in 12 replies evaluated, {numbers}; no difference is shown, as in the "
                   "registered result.")
    after = sum(e["success_after"] for e in r["twelve"])
    before = sum(e["success_before"] for e in r["twelve"])
    out.append(f"The parser correction changes the executed first action in 12 episodes; {after} of them are "
               f"solved after the correction ({before} before).")
    n = len(r["outside_grammar"])
    out.append(f"{n} replies in the re-run contain an operator form outside the grammar (listed); they are read as "
               "in the registered parser." if n else
               "No reply in the re-run contains an operator form outside the grammar.")
    out.append(f"The registered result stands (Gen-0 {reg['gen0']}, Gen-1 {reg['gen1']} of 288; McNemar p = "
               f"{reg['p_mcnemar']:.4f}, sign-flip p = {reg['p_sign_flip']:.4f}). This analysis was added after the "
               "fresh-layout results were read.")
    return out


def render(r):
    lines = [f"# Parser sensitivity: {r['model']}" + (" (DRY RUN)" if r["dry_run"] else ""), ""]
    if "determinism" in r:
        d = r["determinism"]
        lines += ["## 1. Determinism check", "",
                  f"- episodes compared: {d['checked']} (P-0: 288, P-1 outside the 12: {d['checked'] - 288})",
                  f"- identical action sequence: {d['identical']}; different: {d['k']} (P-0 {d['k0']}, P-1 {d['k1']})",
                  f"- success flag differs: {d['success_differs']}"]
        lines += [f"  - {x['arm']} {x['task']} seed {x['seed']}: first differing step {x['first_differing_step']}"
                  + (", success flag differs" if x["success_differs"] else "") for x in d["differing"]]
        lines += ["", "## 2. The 12 episodes", "",
                  "| Task | Seed | Solved before | Solved after | Steps before | Steps after | Later arithmetic |",
                  "|---|---:|---|---|---:|---:|---|"]
        lines += [f"| {e['task']} | {e['seed']} | {'yes' if e['success_before'] else 'no'} | "
                  f"{'yes' if e['success_after'] else 'no'} | {e['steps_before']} | {e['steps_after']} | "
                  f"{e['later_rule_changes'] or 'none'} |" for e in r["twelve"]]
        lines += ["", f"Other re-run episodes with a reply the rule changed: {len(r['new_parse_changed'])}"]
        lines += [f"- {x['arm']} {x['task']} seed {x['seed']}: steps {x['steps']}" for x in r["new_parse_changed"]]
        lines += [f"Replies with an operator form outside the grammar: {len(r['outside_grammar'])}"]
        lines += [f"- {x['arm']} {x['task']} seed {x['seed']} step {x['step']}: {x['reply']!r}"
                  for x in r["outside_grammar"]]
        lines += ["", "## 3. Pair comparison (raw p-values, not part of the Holm family of Amendment 1)", "",
                  "| Comparison | New | Old | Pairs | Only new | Only old | McNemar p | Layouts | Sum of differences "
                  "| Sign-flip p |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, key in (("P-1 vs P-0", "p1_vs_p0"), ("P-1 vs stored Gen-0 (descriptive)", "p1_vs_stored_gen0"),
                          ("P-0 vs stored Gen-0 (run-to-run)", "p0_vs_stored_gen0")):
            t = r[key]
            lines.append(f"| {name} | {t['successes_new']} | {t['successes_old']} | {t['pairs']} | {t['only_new']} | "
                         f"{t['only_old']} | {t['p_mcnemar']:.4f} | {t['layouts']} | "
                         f"{t['sum_layout_differences']:+d} | {t['p_sign_flip']:.4f} |")
        reg = r["registered"]
        lines += [f"| registered: Gen-1 vs Gen-0 | {reg['gen1']} | {reg['gen0']} | 288 | | | {reg['p_mcnemar']:.4f} "
                  f"| 32 | | {reg['p_sign_flip']:.4f} |"]
        if not r["problems"]:
            lines += ["", "## Reading", ""] + ["- " + s for s in sentences(r)]
    if r["problems"]:
        lines += ["", "## PROBLEMS", ""] + ["- " + p for p in r["problems"]]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stored", default="runs_fresh32")
    ap.add_argument("--rerun", default="runs_fresh32_parserfix")
    ap.add_argument("--tag", default="gemma-4-e4b")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true", help="accept re-run trees that were made without the flag")
    a = ap.parse_args()
    r = analyse(a.stored, a.rerun, a.tag, a.dry_run)
    print(render(r), end="")
    if a.out and not r["problems"]:
        out = pathlib.Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "parser_sensitivity.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    return 1 if r["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
