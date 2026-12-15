"""summarize_gen4_large.py - pre-read check, tables, and tests of GEN4-LARGE-MODELS.md.

Evaluates Gen-4 vs Gen-1 on the 20 fresh layout seeds of F-C across the 27 external STAY tasks:
  - Qwen3.8-27B-FP8 (n = 1 run per arm, {press} -> feedback_mw_gen4_e4b.py)
  - Qwen4-35B-A3B-FP8 (n = 3 replicates r1..r3 per arm, {press, rotate} -> feedback_mw_gen4_q4.py)

    python summarize_gen4_large.py --runs runs_gen4_large --expect-commit <40-hex> --precheck
    python summarize_gen4_large.py --runs runs_gen4_large --expect-commit <40-hex> --out gen4_large_out
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import pathlib
import re

from fresh_layout_seeds import fresh_seeds
from newtasks_bed import BED_GROUPS, BED_SEEDS, plan_of
from summarize_distill_matched import (
    ALPHA,
    CONSTANT_START_EXCLUDED,
    COVERED_24,
    MAX_INVALID,
    MIN_NONZERO,
    STAY_TASKS,
    compare_pair,
    flip_p,
    load_level,
    total,
)
from summarize_followups import (
    MAX_SAME_TEXT_DIFF,
    STAY_WITHOUT_PSS,
    fc_same_text_divergence,
    precheck_arm,
    reading_fc,
    sign,
)
from summarize_gen2 import SHA, holm, mcnemar
from summarize_qwen4_replicates import REPS, first_difference, exchanges, run_dirs, sample_sd

FRESH_SEEDS = fresh_seeds(BED_SEEDS, 1)[0][:20]
LARGE_MODELS = [("Qwen3.8-27B-FP8", "qwen3.8-27b"), ("Qwen4-35B-A3B-FP8", "qwen4-35b")]
GEN4_SHA = {"qwen3.8-27b": "8d003cfdb967", "qwen4-35b": "7bac159ab3a6"}
GEN4_CHANGED = {
    "qwen3.8-27b": set(BED_GROUPS["press plan"]),
    "qwen4-35b": set(BED_GROUPS["press plan"]) | set(BED_GROUPS["rotate plan"]),
}
GEN4_SAME_TEXT = {tag: [t for t in STAY_TASKS if t not in chg] for tag, chg in GEN4_CHANGED.items()}
STAY_WITHOUT_CONST3 = [t for t in STAY_TASKS if t not in CONSTANT_START_EXCLUDED]
OUT_FILES = [
    "gen4_large_summary.json",
    "gen4_large_tests.csv",
    "gen4_large_per_task.csv",
    "gen4_large_plan_groups.csv",
    "gen4_large_resources.csv",
    "gen4_large_determinism.csv",
]


def _check_vllm_ver(root: pathlib.Path, want_sub: str, problems: list[str]) -> None:
    base = root / "facts"
    if not base.is_dir():
        return
    for tdir in sorted(base.iterdir()):
        if not tdir.is_dir():
            continue
        for run in sorted(tdir.glob("run_*")):
            try:
                m = json.loads((run / "meta.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            vver = m.get("vllm_version") or m.get("server_version")
            if vver is not None and want_sub not in str(vver):
                problems.append(f"{run}: vllm version {vver!r} missing {want_sub!r}")
            tk = m.get("template_kwargs")
            if isinstance(tk, dict) and tk.get("enable_thinking") is not False:
                problems.append(f"{run}: enable_thinking {tk.get('enable_thinking')!r}")


def compare_q4_replicates(reps_new: dict[int, dict], reps_old: dict[int, dict],
                          inv_new: float, inv_old: float, tasks: list[str]) -> dict:
    dt_scaled = {
        t: sum(int(reps_new[r][t][s]) - int(reps_old[r][t][s]) for r in REPS for s in FRESH_SEEDS)
        for t in tasks
    }
    dl_scaled = {
        s: sum(int(reps_new[r][t][s]) - int(reps_old[r][t][s]) for r in REPS for t in tasks)
        for s in FRESH_SEEDS
    }
    sum_d_scaled, p1 = flip_p([dt_scaled[t] for t in tasks])
    sum_l_scaled, p2 = flip_p([dl_scaled[s] for s in FRESH_SEEDS])

    maj_new = {t: {s: sum(int(reps_new[r][t][s]) for r in REPS) >= 2 for s in FRESH_SEEDS} for t in tasks}
    maj_old = {t: {s: sum(int(reps_old[r][t][s]) for r in REPS) >= 2 for s in FRESH_SEEDS} for t in tasks}
    pairs, maj_only_new, maj_only_old, p3 = mcnemar(maj_new, maj_old, tasks)

    pooled_new = sum(reps_new[r][t][s] for r in REPS for t in tasks for s in FRESH_SEEDS)
    pooled_old = sum(reps_old[r][t][s] for r in REPS for t in tasks for s in FRESH_SEEDS)
    pooled_only_new = sum(1 for r in REPS for t in tasks for s in FRESH_SEEDS if reps_new[r][t][s] and not reps_old[r][t][s])
    pooled_only_old = sum(1 for r in REPS for t in tasks for s in FRESH_SEEDS if reps_old[r][t][s] and not reps_new[r][t][s])

    return {
        "dt": {t: dt_scaled[t] / len(REPS) for t in tasks},
        "dt_scaled": dt_scaled,
        "dl": dl_scaled,
        "sum_d": sum_d_scaled / len(REPS),
        "p1": p1,
        "sum_l": sum_l_scaled / len(REPS),
        "sum_l_scaled": sum_l_scaled,
        "p2": p2,
        "pairs": pairs,
        "new": pooled_new / len(REPS),
        "old": pooled_old / len(REPS),
        "maj_new_solved": sum(maj_new[t][s] for t in tasks for s in FRESH_SEEDS),
        "maj_old_solved": sum(maj_old[t][s] for t in tasks for s in FRESH_SEEDS),
        "only_new": maj_only_new,
        "only_old": maj_only_old,
        "p3": p3,
        "pooled_new": pooled_new,
        "pooled_old": pooled_old,
        "pooled_only_new": pooled_only_new,
        "pooled_only_old": pooled_only_old,
        "nonzero": sum(1 for v in dt_scaled.values() if v != 0),
        "layouts_nonzero": sum(1 for v in dl_scaled.values() if v != 0),
        "any_success": sum(1 for t in tasks if any(reps_new[r][t][s] or reps_old[r][t][s] for r in REPS for s in FRESH_SEEDS)),
        "inv_new": inv_new,
        "inv_old": inv_old,
    }


def reading_q4_gen4(comp: dict, prompt_defect: int) -> str:
    layouts_nonzero = comp["layouts_nonzero"]
    invalid = max(comp["inv_new"], comp["inv_old"]) > MAX_INVALID
    if layouts_nonzero < MIN_NONZERO:
        return f"no reading: only {layouts_nonzero} layouts have a mean difference (fewer than {MIN_NONZERO})"
    if invalid:
        return f"no reading: invalid replies above {MAX_INVALID:.0%} of the steps in an arm"
    if prompt_defect > 0:
        return f"no reading: {prompt_defect} same-text pairs showed prompt_first difference"
    if comp["p2"] >= ALPHA and comp["p3"] >= ALPHA:
        return "no difference shown"
    concordant = (
        len({sign(comp["sum_l_scaled"]), sign(comp["only_new"] - comp["only_old"])}) == 1
        and comp["sum_l_scaled"] != 0
    )
    if max(comp["p2"], comp["p2_holm"], comp["p3"]) < ALPHA and concordant:
        more = "more" if comp["sum_l_scaled"] > 0 else "fewer"
        return (
            f"established: across 3 replicates on these 27 tasks and 20 fresh layouts, Gen-4 solved a mean of "
            f"{comp['new']:.2f}/{comp['pairs']} ({comp['maj_new_solved']}/{comp['pairs']} majority) against "
            f"{comp['old']:.2f}/{comp['pairs']} ({comp['maj_old_solved']}/{comp['pairs']} majority) for Gen-1 "
            f"(T2 below 0.05 raw and after Holm, majority McNemar T3 below 0.05); Gen-4 solved {more}."
        )
    return "not established"


def run_precheck(runs: pathlib.Path, wanted: list[tuple[str, str]],
                 expect_commit: str) -> tuple[list[str], dict]:
    problems, report = [], {}
    for label, tag in wanted:
        mres = {}
        if tag == "qwen3.8-27b":
            for arm_k, suf, sha in (("gen1", "gen1-fresh", SHA["Gen-1"]), ("gen4", "gen4-fresh", GEN4_SHA[tag])):
                rdir = runs / f"{tag}-{suf}"
                mres[arm_k] = precheck_arm(rdir, "facts", STAY_TASKS, FRESH_SEEDS, sha, expect_commit, "team", True, problems)
        elif tag == "qwen4-35b":
            for arm_k, suf, sha in (("gen1", "gen1-fresh", SHA["Gen-1"]), ("gen4", "gen4-fresh", GEN4_SHA[tag])):
                for rep in REPS:
                    rdir = runs / f"{tag}-{suf}-r{rep}"
                    mres[f"{arm_k}_r{rep}"] = precheck_arm(
                        rdir, "facts", STAY_TASKS, FRESH_SEEDS, sha, expect_commit, "team", False, problems
                    )
                    _check_vllm_ver(rdir, "0.35.0", problems)
        report[tag] = {"label": label, "arms": mres}
    return problems, report


def _q4_determinism(roots: dict[str, dict[int, pathlib.Path]], tag: str, problems: list[str]) -> tuple[list, int]:
    same_tasks = GEN4_SAME_TEXT[tag]
    pos_tasks = [t for t in STAY_TASKS if t not in same_tasks]
    ex_cache = {}
    for arm in ("gen1", "gen4"):
        for r in REPS:
            dirs = {t: run_dirs(roots[arm][r], t) for t in STAY_TASKS}
            for t in STAY_TASKS:
                for s in FRESH_SEEDS:
                    try:
                        ex = exchanges(dirs[t][s])
                    except (OSError, ValueError, KeyError) as e:
                        problems.append(f"{arm}-r{r} {t} seed {s}: unreadable steps.jsonl ({type(e).__name__})")
                        continue
                    ex_cache[(arm, r, t, s)] = ex
    if problems:
        return [], 0

    rows, prompt_defect = [], 0
    def cmp_pair(a1, r1, a2, r2, ptype):
        nonlocal prompt_defect
        for grp, tlist in (("same text", same_tasks), ("position", pos_tasks)):
            kc = collections.Counter()
            for t in tlist:
                for s in FRESH_SEEDS:
                    kc[first_difference(ex_cache[(a1, r1, t, s)], ex_cache[(a2, r2, t, s)])] += 1
            if grp == "same text":
                prompt_defect += kc["prompt"]
            rows.append([
                tag, ptype, f"{a1}-r{r1}", f"{a2}-r{r2}", grp, len(tlist) * len(FRESH_SEEDS),
                kc["same"], kc["prompt"], kc["reply"], kc["length"],
            ])

    for arm in ("gen1", "gen4"):
        for r1, r2 in ((1, 2), (1, 3), (2, 3)):
            cmp_pair(arm, r1, arm, r2, "within_arm")
    for r4 in REPS:
        for r1 in REPS:
            cmp_pair("gen4", r4, "gen1", r1, "cross_gen4_vs_gen1")
    return rows, prompt_defect


def analyse(runs: pathlib.Path, wanted: list[tuple[str, str]], expect_commit: str) -> dict:
    problems = []
    per_model = {}
    det_rows = []

    for label, tag in wanted:
        entry = {"model": label, "tag": tag, "arms": {}, "groups": {}}
        if tag == "qwen3.8-27b":
            g4, r4 = load_level(runs / f"{tag}-gen4-fresh", "facts", STAY_TASKS, FRESH_SEEDS,
                                GEN4_SHA[tag], expect_commit, "team", problems)
            g1, r1 = load_level(runs / f"{tag}-gen1-fresh", "facts", STAY_TASKS, FRESH_SEEDS,
                                SHA["Gen-1"], expect_commit, "team", problems)
            if not problems:
                entry["arms"] = {"gen1": (g1, r1), "gen4": (g4, r4)}
                comp = compare_pair(g4, g1, r4, r1, STAY_TASKS, FRESH_SEEDS)
                comp["layouts_nonzero"] = sum(1 for v in comp["dl"].values() if v != 0)
                entry["comp"] = comp
                entry["no_pss"] = compare_pair(g4, g1, r4, r1, STAY_WITHOUT_PSS, FRESH_SEEDS)
                entry["no_const3"] = compare_pair(g4, g1, r4, r1, STAY_WITHOUT_CONST3, FRESH_SEEDS)
                entry["changed"] = compare_pair(g4, g1, r4, r1, [t for t in STAY_TASKS if t in GEN4_CHANGED[tag]], FRESH_SEEDS)
                rep = fc_same_text_divergence(
                    runs / f"{tag}-gen4-fresh", runs / f"{tag}-gen1-fresh",
                    GEN4_SAME_TEXT[tag], FRESH_SEEDS, g4, g1, problems,
                )
                entry["same_text_rep"] = rep
                det_rows.append([
                    tag, "cross_gen4_vs_gen1", "gen4-r1", "gen1-r1", "same text", rep["pairs"],
                    rep["identical"], rep["prompt_first"], rep["reply_first"], 0,
                ])
                entry["groups"] = {
                    g: compare_pair(g4, g1, r4, r1, [t for t in ts if t in STAY_TASKS], FRESH_SEEDS)
                    for g, ts in BED_GROUPS.items()
                    if any(t in STAY_TASKS for t in ts)
                }
        elif tag == "qwen4-35b":
            data, res_d, roots = {"gen1": {}, "gen4": {}}, {"gen1": {}, "gen4": {}}, {"gen1": {}, "gen4": {}}
            for arm_k, suf, sha in (("gen1", "gen1-fresh", SHA["Gen-1"]), ("gen4", "gen4-fresh", GEN4_SHA[tag])):
                for rep in REPS:
                    rroot = runs / f"{tag}-{suf}-r{rep}"
                    roots[arm_k][rep] = rroot
                    d, r = load_level(rroot, "facts", STAY_TASKS, FRESH_SEEDS, sha, expect_commit, "team", problems)
                    data[arm_k][rep] = d
                    res_d[arm_k][rep] = r
                    entry["arms"][f"{arm_k}_r{rep}"] = (d, r)
            if not problems:
                inv = {}
                for arm_k in ("gen1", "gen4"):
                    ti = sum(res_d[arm_k][rep]["invalid"] for rep in REPS)
                    ts = sum(res_d[arm_k][rep]["steps"] for rep in REPS)
                    inv[arm_k] = ti / max(ts, 1)
                entry["comp"] = compare_q4_replicates(data["gen4"], data["gen1"], inv["gen4"], inv["gen1"], STAY_TASKS)
                entry["no_pss"] = compare_q4_replicates(data["gen4"], data["gen1"], inv["gen4"], inv["gen1"], STAY_WITHOUT_PSS)
                entry["no_const3"] = compare_q4_replicates(data["gen4"], data["gen1"], inv["gen4"], inv["gen1"], STAY_WITHOUT_CONST3)
                entry["changed"] = compare_q4_replicates(
                    data["gen4"], data["gen1"], inv["gen4"], inv["gen1"], [t for t in STAY_TASKS if t in GEN4_CHANGED[tag]]
                )
                entry["groups"] = {
                    g: compare_q4_replicates(data["gen4"], data["gen1"], inv["gen4"], inv["gen1"], [t for t in ts if t in STAY_TASKS])
                    for g, ts in BED_GROUPS.items()
                    if any(t in STAY_TASKS for t in ts)
                }
                q4_det, prompt_def = _q4_determinism(roots, tag, problems)
                det_rows.extend(q4_det)
                entry["prompt_defect"] = prompt_def
                entry["rep_totals"] = {
                    arm_k: {
                        "replicates": [total(data[arm_k][rep], STAY_TASKS) for rep in REPS],
                        "mean": sum(total(data[arm_k][rep], STAY_TASKS) for rep in REPS) / 3.0,
                        "sd": sample_sd([total(data[arm_k][rep], STAY_TASKS) for rep in REPS]),
                    }
                    for arm_k in ("gen1", "gen4")
                }
        per_model[tag] = entry

    if problems:
        raise RuntimeError("\n".join(problems))

    m_list = [per_model[tag] for _, tag in wanted]
    h2 = holm([m["comp"]["p2"] for m in m_list])
    for m, p2h in zip(m_list, h2):
        c = m["comp"]
        c["p2_holm"] = p2h
        if m["tag"] == "qwen3.8-27b":
            c["reading"] = reading_fc(c, m["same_text_rep"], "Gen-4", "Gen-1")
        else:
            c["reading"] = reading_q4_gen4(c, m["prompt_defect"])

    return {"models": m_list, "det_rows": det_rows, "expect_commit": expect_commit}


def write_outputs(out: pathlib.Path, res: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)

    def write_csv(name, header, body):
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in row] for row in body])

    test_rows, pt_rows, grp_rows, res_rows = [], [], [], []
    summary = {"outcome": "complete", "expect_commit": res["expect_commit"], "models": {}}

    for m in res["models"]:
        tag, label, c = m["tag"], m["model"], m["comp"]
        test_rows.append([
            label, len(STAY_TASKS), c["pairs"], c["new"], c["old"], c["any_success"],
            c["nonzero"], c["sum_d"], c["p1"], c["layouts_nonzero"], c["sum_l"],
            c["p2"], c["p2_holm"], c["only_new"], c["only_old"], c["p3"],
            len(res["models"]), c["reading"],
        ])
        msum = {
            "comp": {k: v for k, v in c.items() if k not in ("dt", "dl", "dt_scaled")},
            "no_pss": {k: v for k, v in m["no_pss"].items() if k not in ("dt", "dl", "dt_scaled")},
            "no_const3": {k: v for k, v in m["no_const3"].items() if k not in ("dt", "dl", "dt_scaled")},
            "changed": {k: v for k, v in m["changed"].items() if k not in ("dt", "dl", "dt_scaled")},
        }
        if "same_text_rep" in m:
            msum["same_text_rep"] = m["same_text_rep"]
        if "rep_totals" in m:
            msum["rep_totals"] = m["rep_totals"]
            msum["prompt_defect"] = m["prompt_defect"]
        summary["models"][tag] = msum

        for t in STAY_TASKS:
            pt_rows.append([label, plan_of(t), t, "changed" if t in GEN4_CHANGED[tag] else "same_text", c["dt"][t]])
        for g, gc in m["groups"].items():
            grp_rows.append([label, g, gc["pairs"], gc["new"], gc["old"], gc["sum_d"], gc["only_new"], gc["only_old"]])
        for aname, (d, r) in sorted(m["arms"].items()):
            tot_tok = r["prompt_tokens"] + r["completion_tokens"]
            res_rows.append([
                label, aname, total(d, STAY_TASKS), sum(len(v) for v in d.values()),
                r["steps"], r["invalid"], r["replies"], r["no_label"], r["clipped"],
                r["arith_replies"], r["prompt_tokens"], r["completion_tokens"], tot_tok, r["wall_s"],
                " ".join(sorted(r["commits"])),
            ])

    write_csv(
        "gen4_large_tests.csv",
        ["model", "tasks", "pairs", "gen4_successes", "gen1_successes", "tasks_any_success",
         "tasks_nonzero", "sum_d_desc", "p_t1_desc", "layouts_nonzero", "sum_layout_differences",
         "p_t2", "p_t2_holm", "only_gen4_mcnemar", "only_gen1_mcnemar", "p_t3_mcnemar", "family_size", "reading"],
        test_rows,
    )
    write_csv("gen4_large_per_task.csv", ["model", "plan", "task", "subset", "gen4_minus_gen1"], pt_rows)
    write_csv(
        "gen4_large_plan_groups.csv",
        ["model", "plan_group", "pairs", "gen4_successes", "gen1_successes", "diff", "only_gen4", "only_gen1"],
        grp_rows,
    )
    write_csv(
        "gen4_large_resources.csv",
        ["model", "arm", "solved", "episodes", "steps", "invalid", "replies", "no_action_label",
         "clipped", "arith_replies", "prompt_tokens", "completion_tokens", "total_tokens", "eval_wall_s", "code_commit"],
        res_rows,
    )
    write_csv(
        "gen4_large_determinism.csv",
        ["model_tag", "pair_type", "arm_a", "arm_b", "subset", "pairs", "same", "prompt_first", "reply_first", "length_diff"],
        res["det_rows"],
    )
    (out / "gen4_large_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="runs_gen4_large")
    ap.add_argument("--models", default="qwen3.8-27b,qwen4-35b")
    ap.add_argument("--expect-commit", required=True)
    ap.add_argument("--precheck", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    if not re.fullmatch(r"[0-9a-f]{40}", a.expect_commit):
        ap.error("--expect-commit must be 40 lowercase hex digits")
    tags = a.models.split(",")
    known = {tag for _, tag in LARGE_MODELS}
    if any(t not in known for t in tags) or len(set(tags)) != len(tags):
        raise SystemExit(f"--models: unknown or duplicate tag in {tags}")
    wanted = [m for m in LARGE_MODELS if m[1] in tags]

    runs = pathlib.Path(a.runs)
    problems, pre = run_precheck(runs, wanted, a.expect_commit)
    if problems:
        print("## PROBLEMS\n")
        for p in problems:
            print("- " + p)
        return 1

    print(f"## Gen-4 large-model pre-read check passed ({', '.join(t for _, t in wanted)})\n")
    for tag, info in pre.items():
        for aname, r in sorted(info["arms"].items()):
            print(f"- {tag} {aname}: {r['episodes']} eps, {r['steps']} steps, {r['invalid']} invalid, "
                  f"{r['think_replies']} <think>, {r['prompt_tokens'] + r['completion_tokens']} tok")
    if a.precheck:
        return 0

    res = analyse(runs, wanted, a.expect_commit)
    print(f"\n## Gen-4 large-model results (Holm family: {', '.join(t for _, t in wanted)})\n")
    for m in res["models"]:
        c = m["comp"]
        print(f"- {m['model']}: {c['new']} vs {c['old']} / {c['pairs']}, "
              f"T2 p={c['p2']:.4f} (Holm {c['p2_holm']:.4f}), "
              f"T3 {c['only_new']}/{c['only_old']} p={c['p3']:.4f} -> **{c['reading']}**")
    if a.out:
        write_outputs(pathlib.Path(a.out), res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
