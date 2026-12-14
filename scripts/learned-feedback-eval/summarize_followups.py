"""summarize_followups.py - pre-read check, tables, and tests of results/learned-feedback-eval/gen2/FOLLOWUPS.md.

Covers the three follow-up experiments on the 27 STAY tasks for Gemma-4-E4B-it and Qwen3.5-9B:
  - F-A:  matched-32 student + Gen-1 facts text vs stored matched-32 student (no text)
  - F-B1: 27B-taught student vs stored program-taught matched-32 student
  - F-B2: 27B-taught student vs stored untrained model (no text, team style)
  - F-C:  per-model Gen-4 vs Gen-1 on the 20 fresh layout seeds

    python summarize_followups.py --runs runs_followups --distill-runs runs_distill_matched \
        --facts-runs runs_newtasks --models gemma-4-e4b,qwen3.5-9b --expect-commit <40-hex> --precheck
    python summarize_followups.py --runs runs_followups --distill-runs runs_distill_matched \
        --facts-runs runs_newtasks --models gemma-4-e4b,qwen3.5-9b --expect-commit <40-hex> [--out DIR]
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import re
import sys

from fresh_layout_seeds import fresh_seeds
from newtasks_bed import BED_GROUPS, BED_SEEDS, plan_of
from summarize_distill_matched import (
    ALPHA,
    CONSTANT_START_EXCLUDED,
    COVERED_24,
    MAX_INVALID,
    MIN_NONZERO,
    MODELS,
    STAY_TASKS,
    compare_pair,
    load_level,
    reading,
    total,
)
from summarize_gen2 import SHA, holm
from summarize_models import has_arithmetic, has_label, parsed_numbers

FRESH_SEEDS = fresh_seeds(BED_SEEDS, 1)[0][:20]
GEN4_SHA = {"gemma-4-e4b": "8d003cfdb967", "qwen3.5-9b": "eed2e580d5c6"}
GEN4_CHANGED = {
    "gemma-4-e4b": set(BED_GROUPS["press plan"]),
    "qwen3.5-9b": {"plate-slide", "plate-slide-side", "coffee-push"}
    | set(BED_GROUPS["press plan"])
    | set(BED_GROUPS["linear plan"]),
}
GEN4_SAME_TEXT = {tag: [t for t in STAY_TASKS if t not in changed] for tag, changed in GEN4_CHANGED.items()}
STAY_WITHOUT_PSS = [t for t in STAY_TASKS if t != "plate-slide-side"]
MAX_SAME_TEXT_DIFF = 0.02
VALID_COMPS = ("fa", "fb1", "fb2", "fc")
OUT_FILES = [
    "followups_summary.json",
    "followups_tests.csv",
    "followups_per_task.csv",
    "followups_resources.csv",
    "followups_fc_plan_groups.csv",
]


def sign(x: int) -> int:
    return (x > 0) - (x < 0)


def precheck_arm(root: pathlib.Path, level: str, tasks: list[str], seeds: list[int],
                 expected_sha: str | None, expected_commit: str | None,
                 expected_eval_style: str, check_vllm: bool, problems: list[str]) -> dict:
    """Validate one arm without reading summary['success']."""
    res = dict(episodes=0, steps=0, invalid=0, think_replies=0, prompt_tokens=0, completion_tokens=0, wall_s=0.0)
    base = root / level
    if not base.is_dir():
        problems.append(f"{root}/{level}: missing directory")
        return res
    expected_dirs = {f"llf-metaworld-{t}-v2" for t in tasks}
    extra_dirs = sorted(d.name for d in base.iterdir() if d.is_dir() and d.name not in expected_dirs)
    if extra_dirs:
        problems.append(f"{base}: unexpected task folders: {', '.join(extra_dirs[:4])}")
    for task in tasks:
        tdir = base / f"llf-metaworld-{task}-v2"
        bad, seen_seeds = [], set()
        run_dirs = sorted(tdir.glob("run_*")) if tdir.is_dir() else []
        for run in run_dirs:
            try:
                s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
                m = json.loads((run / "meta.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                bad.append(f"{run.name}: unreadable summary/meta")
                continue
            seed = s.get("seed")
            if not s.get("finished_normally"):
                bad.append(f"{run.name}: seed {seed} not finished")
                continue
            if seed not in seeds:
                bad.append(f"{run.name}: unexpected seed {seed}")
                continue
            if seed in seen_seeds:
                bad.append(f"{run.name}: duplicate seed {seed}")
                continue
            seen_seeds.add(seed)
            if m.get("feedback_program_sha") != expected_sha:
                bad.append(f"{run.name}: sha {m.get('feedback_program_sha')!r} != {expected_sha!r}")
            if expected_commit is not None and m.get("code_commit") != expected_commit:
                bad.append(f"{run.name}: commit {m.get('code_commit')!r} != {expected_commit!r}")
            if m.get("eval_style") != expected_eval_style:
                bad.append(f"{run.name}: eval_style {m.get('eval_style')!r} != {expected_eval_style!r}")
            if m.get("feedback_level") != level:
                bad.append(f"{run.name}: feedback_level {m.get('feedback_level')!r} != {level!r}")
            if check_vllm:
                vver = m.get("vllm_version") or m.get("server_version")
                if vver is not None and "0.34.0" not in str(vver):
                    bad.append(f"{run.name}: vllm version {vver!r} != 0.34.0")
                tk = m.get("template_kwargs")
                if isinstance(tk, dict) and tk.get("enable_thinking") is not False:
                    bad.append(f"{run.name}: enable_thinking {tk.get('enable_thinking')!r}")
            steps_path = run / "steps.jsonl"
            try:
                with steps_path.open(encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        rep = json.loads(line).get("raw_reply")
                        if isinstance(rep, str) and "<think>" in rep:
                            res["think_replies"] += 1
            except (OSError, ValueError):
                bad.append(f"{run.name}: unreadable steps.jsonl")
                continue
            res["episodes"] += 1
            res["steps"] += int(s.get("steps") or 0)
            res["invalid"] += int(s.get("invalid_replies") or 0)
            res["prompt_tokens"] += int(s.get("prompt_tokens") or 0)
            res["completion_tokens"] += int(s.get("completion_tokens") or 0)
            res["wall_s"] += float(s.get("wall_s") or 0.0)
        missing = [sd for sd in seeds if sd not in seen_seeds]
        if missing:
            bad.append(f"{len(missing)} of {len(seeds)} seeds missing")
        if res["think_replies"]:
            bad.append(f"{res['think_replies']} replies contain <think>")
        if bad:
            problems.append(f"{tdir}: " + "; ".join(bad[:4]) + (f"; ... {len(bad)} defects" if len(bad) > 4 else ""))
    return res


def check_training_info(sft_dir: pathlib.Path, tag: str, problems: list[str]) -> dict | None:
    p = sft_dir / f"{tag}-teacher27b-lora" / "sft_info.json"
    if not p.is_file():
        return None
    try:
        info = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        problems.append(f"{p}: unreadable json")
        return None
    val_before = info.get("eval_loss_before") or info.get("val_loss_before")
    val_after = info.get("eval_loss_after") or info.get("val_loss_after") or info.get("eval_loss")
    if isinstance(val_before, (int, float)) and isinstance(val_after, (int, float)):
        if not (val_after < val_before):
            problems.append(f"{p}: validation loss did not decrease ({val_before} -> {val_after})")
    return info


def fc_same_text_divergence(g4_root: pathlib.Path, g1_root: pathlib.Path, tasks: list[str], seeds: list[int],
                             g4_succ: dict, g1_succ: dict, problems: list[str]) -> dict:
    """Measure prompt-first / reply-first / binary success discordance on same-text F-C pairs."""
    by_seed_g4 = {}
    by_seed_g1 = {}
    for root, store in ((g4_root / "facts", by_seed_g4), (g1_root / "facts", by_seed_g1)):
        for task in tasks:
            tdir = root / f"llf-metaworld-{task}-v2"
            for run in sorted(tdir.glob("run_*")):
                s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
                sd = int(s["seed"])
                if sd not in seeds:
                    continue
                rows = [json.loads(l) for l in (run / "steps.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
                store[(task, sd)] = rows

    prompt_first = reply_first = identical = succ_diff = 0
    for task in tasks:
        for sd in seeds:
            if g4_succ[task][sd] != g1_succ[task][sd]:
                succ_diff += 1
            r4, r1 = by_seed_g4.get((task, sd), []), by_seed_g1.get((task, sd), [])
            if not r4 or not r1:
                problems.append(f"missing steps for same-text pair {task} seed {sd}")
                continue
            diff = None
            for a, b in zip(r4[1:], r1[1:]):
                if a.get("prompt") != b.get("prompt"):
                    diff = "prompt_first"
                    break
                if a.get("raw_reply") != b.get("raw_reply"):
                    diff = "reply_first"
                    break
            if diff is None and len(r4) != len(r1):
                diff = "prompt_first"
            if diff == "prompt_first":
                prompt_first += 1
            elif diff == "reply_first":
                reply_first += 1
            else:
                identical += 1
    total_pairs = len(tasks) * len(seeds)
    return {
        "tasks": len(tasks),
        "pairs": total_pairs,
        "succ_diff": succ_diff,
        "succ_diff_rate": succ_diff / max(total_pairs, 1),
        "prompt_first": prompt_first,
        "reply_first": reply_first,
        "identical": identical,
    }


def reading_fc(comp: dict, rep: dict, new_name: str, old_name: str) -> str:
    """Registered F-C reading rule in fixed precedence:
    floor (<6 layouts) -> invalid (>5%) -> repeatability (>2% same-text diff or prompt-first>0) -> tests."""
    layouts_nonzero = sum(1 for v in comp["dl"].values() if v != 0)
    invalid = max(comp["inv_new"], comp["inv_old"]) > MAX_INVALID
    not_rep = rep["succ_diff_rate"] > MAX_SAME_TEXT_DIFF or rep["prompt_first"] > 0
    if layouts_nonzero < MIN_NONZERO:
        return f"no reading: only {layouts_nonzero} layouts have a difference (fewer than {MIN_NONZERO})"
    if invalid:
        return f"no reading: invalid replies above {MAX_INVALID:.0%} of the steps in an arm"
    if not_rep:
        return (f"no reading: same-text pairs not repeatable ({rep['succ_diff']}/{rep['pairs']} "
                f"differ in success, prompt-first {rep['prompt_first']})")
    if comp["p2"] >= ALPHA and comp["p3"] >= ALPHA:
        return "no difference shown"
    concordant = (
        len({sign(comp["sum_l"]), sign(comp["only_new"] - comp["only_old"])}) == 1
        and comp["sum_l"] != 0
    )
    if max(comp["p2"], comp["p2_holm"], comp["p3"]) < ALPHA and concordant:
        more = "more" if comp["sum_l"] > 0 else "fewer"
        return (f"established: on these 27 tasks and 20 fresh layouts, {new_name} solved {comp['new']} of "
                f"{comp['pairs']} episodes against {comp['old']} for {old_name} (T2 below 0.05 raw and after Holm, "
                f"T3 below 0.05); {new_name} solved {more}. This says nothing about other tasks or models.")
    return "not established"


def run_precheck(runs: pathlib.Path, distill_runs: pathlib.Path, facts_runs: pathlib.Path,
                 wanted: list[tuple[str, str]], comps: list[str], expect_commit: str,
                 sft_info_dir: pathlib.Path | None) -> tuple[list[str], dict]:
    problems, report = [], {}
    for label, tag in wanted:
        mres = {}
        if "fa" in comps:
            mres["fa_new"] = precheck_arm(runs / f"{tag}-m32-gen1facts", "facts", STAY_TASKS, BED_SEEDS,
                                          SHA["Gen-1"], expect_commit, "multiturn_sft", True, problems)
            mres["fa_old"] = precheck_arm(distill_runs / f"{tag}-m32-stay27", "none", STAY_TASKS, BED_SEEDS,
                                          None, None, "multiturn_sft", False, problems)
        if "fb1" in comps or "fb2" in comps:
            mres["fb_new"] = precheck_arm(runs / f"{tag}-t27b-stay27", "none", STAY_TASKS, BED_SEEDS,
                                          None, expect_commit, "multiturn_sft", True, problems)
            if sft_info_dir is not None:
                info = check_training_info(sft_info_dir, tag, problems)
                if info is not None:
                    mres["sft_info"] = info
        if "fb1" in comps:
            mres["fb1_old"] = precheck_arm(distill_runs / f"{tag}-m32-stay27", "none", STAY_TASKS, BED_SEEDS,
                                           None, None, "multiturn_sft", False, problems)
        if "fb2" in comps:
            mres["fb2_old"] = precheck_arm(distill_runs / f"{tag}-none-stay27", "none", STAY_TASKS, BED_SEEDS,
                                           None, None, "team", False, problems)
        if "fc" in comps:
            mres["fc_g4"] = precheck_arm(runs / f"{tag}-gen4-fresh", "facts", STAY_TASKS, FRESH_SEEDS,
                                         GEN4_SHA[tag], expect_commit, "team", True, problems)
            mres["fc_g1"] = precheck_arm(runs / f"{tag}-gen1-fresh", "facts", STAY_TASKS, FRESH_SEEDS,
                                         SHA["Gen-1"], expect_commit, "team", True, problems)
        report[tag] = {"label": label, "arms": mres}
    return problems, report


def analyse(runs: pathlib.Path, distill_runs: pathlib.Path, facts_runs: pathlib.Path,
            wanted: list[tuple[str, str]], comps: list[str], expect_commit: str) -> dict:
    problems = []
    per_model = {}

    # Load stored 27B Gen-1 arm once if fb1 or fb2 is requested (for descriptive comparison only)
    t27_ref = None
    if ("fb1" in comps or "fb2" in comps) and (facts_runs / "qwen3.8-27b-gen1" / "facts").is_dir():
        t27_d, t27_r = load_level(facts_runs / "qwen3.8-27b-gen1", "facts", STAY_TASKS, BED_SEEDS,
                                  SHA["Gen-1"], None, "team", problems)
        t27_ref = (t27_d, t27_r)

    for label, tag in wanted:
        entry = {"model": label, "tag": tag, "comps": {}, "arms": {}}
        if "fa" in comps:
            fa_new, r_fan = load_level(runs / f"{tag}-m32-gen1facts", "facts", STAY_TASKS, BED_SEEDS,
                                       SHA["Gen-1"], expect_commit, "multiturn_sft", problems)
            fa_old, r_fao = load_level(distill_runs / f"{tag}-m32-stay27", "none", STAY_TASKS, BED_SEEDS,
                                       None, None, "multiturn_sft", problems)
            if not problems:
                entry["arms"]["fa_new"] = (fa_new, r_fan)
                entry["arms"]["fa_old"] = (fa_old, r_fao)
                entry["comps"]["fa"] = compare_pair(fa_new, fa_old, r_fan, r_fao, STAY_TASKS, BED_SEEDS)
                entry["comps"]["fa_const3"] = compare_pair(
                    fa_new, fa_old, r_fan, r_fao, sorted(CONSTANT_START_EXCLUDED), BED_SEEDS
                )
        if "fb1" in comps or "fb2" in comps:
            fb_new, r_fbn = load_level(runs / f"{tag}-t27b-stay27", "none", STAY_TASKS, BED_SEEDS,
                                       None, expect_commit, "multiturn_sft", problems)
            if not problems:
                entry["arms"]["fb_new"] = (fb_new, r_fbn)
                if t27_ref is not None:
                    entry["comps"]["fb_vs_27b_desc"] = compare_pair(
                        fb_new, t27_ref[0], r_fbn, t27_ref[1], STAY_TASKS, BED_SEEDS
                    )
                if (facts_runs / f"{tag}-gen1" / "facts").is_dir():
                    g1_d, g1_r = load_level(facts_runs / f"{tag}-gen1", "facts", STAY_TASKS, BED_SEEDS,
                                            SHA["Gen-1"], None, "team", problems)
                    if not problems:
                        entry["comps"]["fb_vs_gen1_desc"] = compare_pair(
                            fb_new, g1_d, r_fbn, g1_r, STAY_TASKS, BED_SEEDS
                        )
        if "fb1" in comps:
            fb1_old, r_fb1o = load_level(distill_runs / f"{tag}-m32-stay27", "none", STAY_TASKS, BED_SEEDS,
                                         None, None, "multiturn_sft", problems)
            if not problems:
                entry["arms"]["fb1_old"] = (fb1_old, r_fb1o)
                entry["comps"]["fb1"] = compare_pair(fb_new, fb1_old, r_fbn, r_fb1o, STAY_TASKS, BED_SEEDS)
                entry["comps"]["fb1_cov24"] = compare_pair(fb_new, fb1_old, r_fbn, r_fb1o, COVERED_24, BED_SEEDS)
                entry["comps"]["fb1_const3"] = compare_pair(
                    fb_new, fb1_old, r_fbn, r_fb1o, sorted(CONSTANT_START_EXCLUDED), BED_SEEDS
                )
        if "fb2" in comps:
            fb2_old, r_fb2o = load_level(distill_runs / f"{tag}-none-stay27", "none", STAY_TASKS, BED_SEEDS,
                                         None, None, "team", problems)
            if not problems:
                entry["arms"]["fb2_old"] = (fb2_old, r_fb2o)
                entry["comps"]["fb2"] = compare_pair(fb_new, fb2_old, r_fbn, r_fb2o, STAY_TASKS, BED_SEEDS)
                entry["comps"]["fb2_cov24"] = compare_pair(fb_new, fb2_old, r_fbn, r_fb2o, COVERED_24, BED_SEEDS)
                entry["comps"]["fb2_const3"] = compare_pair(
                    fb_new, fb2_old, r_fbn, r_fb2o, sorted(CONSTANT_START_EXCLUDED), BED_SEEDS
                )
        if "fc" in comps:
            fc_g4, r_g4 = load_level(runs / f"{tag}-gen4-fresh", "facts", STAY_TASKS, FRESH_SEEDS,
                                     GEN4_SHA[tag], expect_commit, "team", problems)
            fc_g1, r_g1 = load_level(runs / f"{tag}-gen1-fresh", "facts", STAY_TASKS, FRESH_SEEDS,
                                     SHA["Gen-1"], expect_commit, "team", problems)
            if not problems:
                entry["arms"]["fc_g4"] = (fc_g4, r_g4)
                entry["arms"]["fc_g1"] = (fc_g1, r_g1)
                entry["comps"]["fc"] = compare_pair(fc_g4, fc_g1, r_g4, r_g1, STAY_TASKS, FRESH_SEEDS)
                entry["comps"]["fc_no_pss"] = compare_pair(fc_g4, fc_g1, r_g4, r_g1, STAY_WITHOUT_PSS, FRESH_SEEDS)
                entry["comps"]["fc_cov24"] = compare_pair(fc_g4, fc_g1, r_g4, r_g1, COVERED_24, FRESH_SEEDS)
                entry["comps"]["fc_changed"] = compare_pair(
                    fc_g4, fc_g1, r_g4, r_g1, [t for t in STAY_TASKS if t in GEN4_CHANGED[tag]], FRESH_SEEDS
                )
                entry["comps"]["fc_same_text_rep"] = fc_same_text_divergence(
                    runs / f"{tag}-gen4-fresh", runs / f"{tag}-gen1-fresh",
                    GEN4_SAME_TEXT[tag], FRESH_SEEDS, fc_g4, fc_g1, problems,
                )
                entry["fc_groups"] = {
                    g: compare_pair(fc_g4, fc_g1, r_g4, r_g1, [t for t in ts if t in STAY_TASKS], FRESH_SEEDS)
                    for g, ts in BED_GROUPS.items()
                    if any(t in STAY_TASKS for t in ts)
                }
        per_model[tag] = entry

    if problems:
        raise RuntimeError("\n".join(problems))

    m_list = [per_model[tag] for _, tag in wanted]
    for ckey, new_n, old_n in (
        ("fa", "Matched-32 + Gen-1 text", "Matched-32 (no text)"),
        ("fb1", "27B-taught student", "Program-taught student"),
        ("fb2", "27B-taught student", "Untrained (no text, team)"),
    ):
        if ckey in comps:
            h1 = holm([m["comps"][ckey]["p1"] for m in m_list])
            h2 = holm([m["comps"][ckey]["p2"] for m in m_list])
            for m, p1h, p2h in zip(m_list, h1, h2):
                c = m["comps"][ckey]
                c["p1_holm"], c["p2_holm"] = p1h, p2h
                c["reading"] = reading(c, new_n, old_n, len(STAY_TASKS))

    if "fc" in comps:
        h2 = holm([m["comps"]["fc"]["p2"] for m in m_list])
        for m, p2h in zip(m_list, h2):
            c = m["comps"]["fc"]
            c["p2_holm"] = p2h
            c["reading"] = reading_fc(c, m["comps"]["fc_same_text_rep"], "Gen-4", "Gen-1")

    return {"models": m_list, "comps": comps, "expect_commit": expect_commit}


def write_outputs(out: pathlib.Path, res: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)

    def write_csv(name, header, body):
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in row] for row in body])

    test_rows = []
    per_task_rows = []
    res_rows = []
    fc_grp_rows = []
    summary = {"outcome": "complete", "expect_commit": res["expect_commit"], "models": {}}

    for m in res["models"]:
        tag, label = m["tag"], m["model"]
        msum = {}
        for ckey in res["comps"]:
            c = m["comps"][ckey]
            is_fc = ckey == "fc"
            test_rows.append([
                label, ckey, len(STAY_TASKS), c["pairs"], c["new"], c["old"], c["any_success"],
                c["nonzero"], c["sum_d"], "" if is_fc else c["p1"], "" if is_fc else c.get("p1_holm", ""),
                len(c["dl"]), c["sum_l"], c["p2"], c.get("p2_holm", ""), c["only_new"], c["only_old"],
                c["p3"], len(res["models"]), c["reading"],
            ])
            msum[ckey] = {k: v for k, v in c.items() if k not in ("dt", "dl")}
            if is_fc:
                msum["fc_same_text_rep"] = m["comps"]["fc_same_text_rep"]
                msum["fc_no_pss"] = {k: v for k, v in m["comps"]["fc_no_pss"].items() if k not in ("dt", "dl")}
                msum["fc_cov24"] = {k: v for k, v in m["comps"]["fc_cov24"].items() if k not in ("dt", "dl")}
                msum["fc_changed"] = {k: v for k, v in m["comps"]["fc_changed"].items() if k not in ("dt", "dl")}
                for g, gc in m["fc_groups"].items():
                    fc_grp_rows.append([label, g, gc["pairs"], gc["new"], gc["old"], gc["sum_d"], gc["only_new"], gc["only_old"]])
            elif ckey in ("fb1", "fb2"):
                msum[f"{ckey}_cov24"] = {k: v for k, v in m["comps"][f"{ckey}_cov24"].items() if k not in ("dt", "dl")}
                msum[f"{ckey}_const3"] = {k: v for k, v in m["comps"][f"{ckey}_const3"].items() if k not in ("dt", "dl")}
            elif ckey == "fa":
                msum["fa_const3"] = {k: v for k, v in m["comps"]["fa_const3"].items() if k not in ("dt", "dl")}
        for ckey in ("fb_vs_27b_desc", "fb_vs_gen1_desc"):
            if ckey in m["comps"]:
                c = m["comps"][ckey]
                msum[ckey] = {k: v for k, v in c.items() if k not in ("dt", "dl")}

        for t in STAY_TASKS:
            row = [label, plan_of(t), t]
            for ckey in VALID_COMPS:
                if ckey in m["comps"]:
                    row.append(m["comps"][ckey]["dt"][t])
                else:
                    row.append("")
            per_task_rows.append(row)

        for aname, (d, r) in sorted(m["arms"].items()):
            tot_tok = r["prompt_tokens"] + r["completion_tokens"]
            res_rows.append([
                label, aname, total(d, STAY_TASKS), sum(len(v) for v in d.values()),
                r["steps"], r["invalid"], r["replies"], r["no_label"], r["clipped"],
                r["arith_replies"], r["prompt_tokens"], r["completion_tokens"], tot_tok, r["wall_s"],
                " ".join(sorted(r["commits"])),
            ])
        summary["models"][tag] = msum

    write_csv(
        "followups_tests.csv",
        ["model", "comparison", "tasks", "pairs", "new_successes", "old_successes", "tasks_any_success",
         "tasks_nonzero", "sum_d", "p_t1", "p_t1_holm", "layouts", "sum_layout_differences",
         "p_t2", "p_t2_holm", "only_new", "only_old", "p_t3_mcnemar", "family_size", "reading"],
        test_rows,
    )
    write_csv("followups_per_task.csv", ["model", "plan", "task", "fa_dt", "fb1_dt", "fb2_dt", "fc_dt"], per_task_rows)
    write_csv(
        "followups_resources.csv",
        ["model", "arm", "solved", "episodes", "steps", "invalid", "replies", "no_action_label",
         "clipped", "arith_replies", "prompt_tokens", "completion_tokens", "total_tokens", "eval_wall_s", "code_commit"],
        res_rows,
    )
    write_csv(
        "followups_fc_plan_groups.csv",
        ["model", "plan_group", "pairs", "gen4_successes", "gen1_successes", "diff", "only_gen4", "only_gen1"],
        fc_grp_rows,
    )
    (out / "followups_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="runs_followups")
    ap.add_argument("--distill-runs", default="runs_distill_matched")
    ap.add_argument("--facts-runs", default="runs_newtasks")
    ap.add_argument("--models", default="gemma-4-e4b,qwen3.5-9b")
    ap.add_argument("--comparisons", default="fa,fb1,fb2,fc")
    ap.add_argument("--expect-commit", required=True)
    ap.add_argument("--sft-info-dir", default=None)
    ap.add_argument("--precheck", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    if not re.fullmatch(r"[0-9a-f]{40}", a.expect_commit):
        ap.error("--expect-commit must be 40 lowercase hex digits")
    tags = a.models.split(",")
    known = {tag for _, tag in MODELS}
    if any(t not in known for t in tags) or len(set(tags)) != len(tags):
        raise SystemExit(f"--models: unknown or duplicate tag in {tags}")
    wanted = [m for m in MODELS if m[1] in tags]
    comps = a.comparisons.split(",")
    if any(c not in VALID_COMPS for c in comps) or len(set(comps)) != len(comps):
        raise SystemExit(f"--comparisons: invalid in {comps}")

    runs = pathlib.Path(a.runs)
    d_runs = pathlib.Path(a.distill_runs)
    f_runs = pathlib.Path(a.facts_runs)
    sft_dir = pathlib.Path(a.sft_info_dir) if a.sft_info_dir else None

    problems, pre = run_precheck(runs, d_runs, f_runs, wanted, comps, a.expect_commit, sft_dir)
    if problems:
        print("## PROBLEMS\n")
        for p in problems:
            print("- " + p)
        return 1

    print(f"## Follow-up pre-read check passed ({', '.join(t for _, t in wanted)}; {', '.join(comps)})\n")
    for tag, info in pre.items():
        for aname, r in sorted(info["arms"].items()):
            if isinstance(r, dict) and "episodes" in r:
                print(f"- {tag} {aname}: {r['episodes']} eps, {r['steps']} steps, {r['invalid']} invalid, "
                      f"{r['think_replies']} <think>, {r['prompt_tokens'] + r['completion_tokens']} tok")
    if a.precheck:
        return 0

    res = analyse(runs, d_runs, f_runs, wanted, comps, a.expect_commit)
    print(f"\n## Follow-up results (Holm family: {', '.join(t for _, t in wanted)})\n")
    for m in res["models"]:
        print(f"### {m['model']}")
        for ckey in comps:
            c = m["comps"][ckey]
            if ckey == "fc":
                rep = m["comps"]["fc_same_text_rep"]
                print(f"- F-C (Gen-4 vs Gen-1, fresh): {c['new']} vs {c['old']} / {c['pairs']}, "
                      f"T2 p={c['p2']:.4f} (Holm {c['p2_holm']:.4f}), T3 {c['only_new']}/{c['only_old']} p={c['p3']:.4f}, "
                      f"same-text diff {rep['succ_diff']}/{rep['pairs']} (prompt_first {rep['prompt_first']}) -> **{c['reading']}**")
            else:
                print(f"- {ckey.upper()}: {c['new']} vs {c['old']} / {c['pairs']}, "
                      f"T1 p={c['p1']:.4f} (Holm {c['p1_holm']:.4f}), "
                      f"T2 p={c['p2']:.4f} (Holm {c['p2_holm']:.4f}), "
                      f"T3 {c['only_new']}/{c['only_old']} p={c['p3']:.4f} -> **{c['reading']}**")
    if a.out:
        write_outputs(pathlib.Path(a.out), res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
