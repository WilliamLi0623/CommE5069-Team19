"""summarize_distill_matched.py - matched-coverage 32-task distillation evaluation.

Compares Matched-32 LoRA SFT (trained on feedback_mw.py self-play demos across 32 tasks
= Original 8 + 24 STAY tasks on disjoint initial observations; 3 single-start-state tasks
plate-slide-back, plate-slide-side, plate-slide-back-side excluded for zero start-obs overlap) against:
  - 8-task Unmatched SFT (existing ckpt/<tag>-mt-lora)
  - Unconditional base model (none)
  - Stored Gen-0 / Gen-1 / Gen-3 in-context facts arms

    python summarize_distill_matched.py --runs runs_distill_matched --facts-runs runs_newtasks \
        --models gemma-4-e4b,qwen3.5-9b --expect-commit <40-hex> [--out dm_out]
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import re
import sys

from newtasks_bed import BED_GROUPS, BED_SEEDS, plan_of
from summarize_gen2 import DEV_SEEDS, SHA, holm, mcnemar
from summarize_models import parsed_numbers, has_label, has_arithmetic

MODELS = [("Gemma-4-E4B-it", "gemma-4-e4b"), ("Qwen3.5-9B", "qwen3.5-9b")]
ORIG8 = [
    "reach", "hand-insert", "assembly", "push",
    "button-press-topdown", "drawer-open", "door-open", "stick-push",
]
ORIG8_SEEN_IN_U8 = {"reach", "button-press-topdown"}
STAY_TASKS = [t for ts in BED_GROUPS.values() for t in ts if t != "dial-turn"]
CONSTANT_START_EXCLUDED = {"plate-slide-back", "plate-slide-side", "plate-slide-back-side"}
COVERED_24 = [t for t in STAY_TASKS if t not in CONSTANT_START_EXCLUDED]
U8_SEEN_IN_STAY27 = {"plate-slide", "coffee-push", "window-open", "door-lock", "faucet-open"}
U8_UNSEEN_IN_STAY27 = [t for t in STAY_TASKS if t not in U8_SEEN_IN_STAY27]
U8_UNSEEN_COVERED_19 = [t for t in COVERED_24 if t not in U8_SEEN_IN_STAY27]
SAME_TEXT_TASKS = [
    "reach-wall", "bin-picking", "shelf-place", "pick-out-of-hole", "peg-insert-side",
    "push-back", "sweep", "sweep-into", "plate-slide-back", "plate-slide-back-side",
]
POSITION_TASKS = [t for t in STAY_TASKS if t not in SAME_TEXT_TASKS]
GEN3_SHA = "3450d61bfd17"
ALPHA = 0.05
MIN_NONZERO = 6
MAX_INVALID = 0.05
OUT_FILES = [
    "distill_matched_summary.json",
    "distill_matched_per_task_stay27.csv",
    "distill_matched_per_task_orig8.csv",
    "distill_matched_tests.csv",
    "distill_matched_resources.csv",
]


def sign(x: int) -> int:
    return (x > 0) - (x < 0)


def flip_p(diffs: list[int]) -> tuple[int, float]:
    observed = sum(diffs)
    dist = {0: 1}
    for d in diffs:
        if d:
            nxt = collections.Counter()
            for tot, cnt in dist.items():
                nxt[tot + d] += cnt
                nxt[tot - d] += cnt
            dist = nxt
    hits = sum(c for tot, c in dist.items() if abs(tot) >= abs(observed))
    return observed, hits / sum(dist.values())


def load_level(root: pathlib.Path, level: str, tasks: list[str], seeds: list[int],
               expected_sha: str | None, expected_commit: str | None,
               expected_eval_style: str | None, problems: list[str]):
    """Load successes + resource stats from <root>/<level>/llf-metaworld-<task>-v2/run_*."""
    out = {}
    res = dict(steps=0, invalid=0, replies=0, no_label=0, clipped=0, arith_replies=0,
               prompt_tokens=0, completion_tokens=0, wall_s=0.0, commits=set())
    base = root / level
    if not base.is_dir():
        problems.append(f"{root}/{level}: missing directory")
        return out, res

    for task in tasks:
        tdir = base / f"llf-metaworld-{task}-v2"
        runs, bad = {}, []
        for run in sorted(tdir.glob("run_*")):
            try:
                s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
                m = json.loads((run / "meta.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                bad.append(f"{run.name}: unreadable summary/meta")
                continue
            seed = s.get("seed")
            if not s.get("finished_normally"):
                bad.append(f"{run.name}: seed {seed} not finished")
            elif seed not in seeds:
                bad.append(f"{run.name}: unexpected seed {seed}")
            elif seed in runs:
                bad.append(f"{run.name}: duplicate seed {seed}")
            else:
                runs[seed] = bool(s["success"])

            if expected_sha is not None and m.get("feedback_program_sha") != expected_sha:
                bad.append(f"{run.name}: sha {m.get('feedback_program_sha')} != {expected_sha}")
            if expected_commit is not None and m.get("code_commit") != expected_commit:
                bad.append(f"{run.name}: commit {m.get('code_commit')} != {expected_commit}")
            if expected_eval_style is not None and m.get("eval_style") != expected_eval_style:
                bad.append(f"{run.name}: eval_style {m.get('eval_style')} != {expected_eval_style}")

            res["commits"].add(str(m.get("code_commit")))
            res["steps"] += int(s.get("steps") or 0)
            res["invalid"] += int(s.get("invalid_replies") or 0)
            res["prompt_tokens"] += int(s.get("prompt_tokens") or 0)
            res["completion_tokens"] += int(s.get("completion_tokens") or 0)
            res["wall_s"] += float(s.get("wall_s") or 0.0)
            try:
                with (run / "steps.jsonl").open(encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        rep = json.loads(line).get("raw_reply")
                        if not isinstance(rep, str):
                            continue
                        res["replies"] += 1
                        res["no_label"] += not has_label(rep)
                        nums = parsed_numbers(rep)
                        res["clipped"] += bool(nums) and any(abs(v) > 1 for v in nums)
                        if has_arithmetic(rep):
                            res["arith_replies"] += 1
            except (OSError, ValueError):
                bad.append(f"{run.name}: unreadable steps.jsonl")

        missing = [sd for sd in seeds if sd not in runs]
        if missing:
            bad.append(f"{len(missing)} of {len(seeds)} seeds missing")
        if bad:
            problems.append(f"{tdir}: " + "; ".join(bad[:4]) + (f"; ... {len(bad)} defects" if len(bad) > 4 else ""))
        else:
            out[task] = runs
    return out, res


def total(d: dict, tasks: list[str]) -> int:
    return sum(sum(d[t].values()) for t in tasks)


def compare_pair(new: dict, old: dict, r_new: dict, r_old: dict, tasks: list[str], seeds: list[int]):
    dt = {t: sum(new[t][s] for s in seeds) - sum(old[t][s] for s in seeds) for t in tasks}
    dl = {s: sum(new[t][s] for t in tasks) - sum(old[t][s] for t in tasks) for s in seeds}
    sum_d, p1 = flip_p([dt[t] for t in tasks])
    sum_l, p2 = flip_p([dl[s] for s in seeds])
    pairs, only_new, only_old, p3 = mcnemar(new, old, tasks)
    return {
        "new": total(new, tasks),
        "old": total(old, tasks),
        "pairs": pairs,
        "dt": dt,
        "dl": dl,
        "sum_d": sum_d,
        "p1": p1,
        "sum_l": sum_l,
        "p2": p2,
        "only_new": only_new,
        "only_old": only_old,
        "p3": p3,
        "nonzero": sum(1 for v in dt.values() if v != 0),
        "up": sum(1 for v in dt.values() if v > 0),
        "down": sum(1 for v in dt.values() if v < 0),
        "any_success": sum(1 for t in tasks if sum(new[t].values()) + sum(old[t].values()) > 0),
        "inv_new": r_new["invalid"] / max(r_new["steps"], 1),
        "inv_old": r_old["invalid"] / max(r_old["steps"], 1),
    }


def reading(comp: dict, new_name: str, old_name: str, n_tasks: int) -> str:
    invalid = max(comp["inv_new"], comp["inv_old"]) > MAX_INVALID
    if comp["nonzero"] < MIN_NONZERO:
        return (f"floor rule: only {comp['nonzero']} tasks have d_t != 0 (fewer than {MIN_NONZERO}); the tests "
                "are listed without a reading" + (f" (invalid replies also > {MAX_INVALID:.0%})" if invalid else ""))
    if invalid:
        return f"invalid replies above {MAX_INVALID:.0%} of the steps in an arm: the tests are listed without a reading"
    if all(p >= ALPHA for p in (comp["p1"], comp["p2"], comp["p3"])):
        return "no difference shown"
    concordant = (
        len({sign(comp["sum_d"]), sign(comp["sum_l"]), sign(comp["only_new"] - comp["only_old"])}) == 1
        and comp["sum_d"] != 0
    )
    if max(comp["p1"], comp["p1_holm"], comp["p2"], comp["p2_holm"], comp["p3"]) < ALPHA and concordant:
        more = "more" if comp["sum_d"] > 0 else "fewer"
        eq = n_tasks - comp["nonzero"]
        return (f"established: on these {n_tasks} tasks, {new_name} solved {comp['new']} of {comp['pairs']} episodes "
                f"against {comp['old']} for {old_name} (T1, T2 below 0.05 raw and after Holm, T3 below 0.05); "
                f"{new_name} solved {more} ({comp['up']} tasks up, {comp['down']} down, {eq} equal). "
                "This says nothing about other tasks.")
    return "not established"


def not_made(reasons: list[str], out: pathlib.Path | None):
    print("## PROBLEMS\n")
    for r in reasons:
        print("- " + r)
    print("\nOutcome: NOT MADE.")
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "distill_matched_summary.json").write_text(
            json.dumps({"outcome": "not made", "reasons": reasons[:50]}, indent=2), encoding="utf-8"
        )
    raise SystemExit(1)


def analyse(runs: pathlib.Path, facts_runs: pathlib.Path, wanted: list[tuple[str, str]],
            expect_commit: str, out: pathlib.Path | None):
    problems = []
    models_data = []

    for label, tag in wanted:
        m32_27, r_m32_27 = load_level(runs / f"{tag}-m32-stay27", "none", STAY_TASKS, BED_SEEDS, None, expect_commit, "multiturn_sft", problems)
        u8_27, r_u8_27 = load_level(runs / f"{tag}-u8-stay27", "none", STAY_TASKS, BED_SEEDS, None, expect_commit, "multiturn_sft", problems)
        none_27, r_none_27 = load_level(runs / f"{tag}-none-stay27", "none", STAY_TASKS, BED_SEEDS, None, expect_commit, "team", problems)
        m32_o8, r_m32_o8 = load_level(runs / f"{tag}-m32-orig8", "none", ORIG8, DEV_SEEDS, None, expect_commit, "multiturn_sft", problems)

        g0_27, r_g0_27 = load_level(facts_runs / f"{tag}-gen0", "facts", STAY_TASKS, BED_SEEDS, SHA["Gen-0"], None, "team", problems)
        g1_27, r_g1_27 = load_level(facts_runs / f"{tag}-gen1", "facts", STAY_TASKS, BED_SEEDS, SHA["Gen-1"], None, "team", problems)
        g3_27, r_g3_27 = load_level(facts_runs / f"{tag}-gen3", "facts", STAY_TASKS, BED_SEEDS, GEN3_SHA, None, "team", problems)

        if problems:
            continue

        dq1 = compare_pair(m32_27, u8_27, r_m32_27, r_u8_27, STAY_TASKS, BED_SEEDS)
        dq2 = compare_pair(m32_27, g1_27, r_m32_27, r_g1_27, STAY_TASKS, BED_SEEDS)
        dq1_cov24 = compare_pair(m32_27, u8_27, r_m32_27, r_u8_27, COVERED_24, BED_SEEDS)
        dq2_cov24 = compare_pair(m32_27, g1_27, r_m32_27, r_g1_27, COVERED_24, BED_SEEDS)
        vs_none = compare_pair(m32_27, none_27, r_m32_27, r_none_27, STAY_TASKS, BED_SEEDS)
        vs_g0 = compare_pair(m32_27, g0_27, r_m32_27, r_g0_27, STAY_TASKS, BED_SEEDS)
        vs_g3 = compare_pair(m32_27, g3_27, r_m32_27, r_g3_27, STAY_TASKS, BED_SEEDS)

        models_data.append({
            "model": label,
            "tag": tag,
            "stay27": {
                "none": (none_27, r_none_27),
                "u8": (u8_27, r_u8_27),
                "m32": (m32_27, r_m32_27),
                "gen0": (g0_27, r_g0_27),
                "gen1": (g1_27, r_g1_27),
                "gen3": (g3_27, r_g3_27),
            },
            "orig8_m32": (m32_o8, r_m32_o8),
            "dq1": dq1,
            "dq2": dq2,
            "dq1_cov24": dq1_cov24,
            "dq2_cov24": dq2_cov24,
            "vs_none": vs_none,
            "vs_g0": vs_g0,
            "vs_g3": vs_g3,
        })

    if problems or len(models_data) != len(wanted):
        not_made(problems or ["incomplete runs"], out)

    for qkey, new_n, old_n, n_t in (
        ("dq1", "Matched-32 SFT", "Unmatched-8 SFT", len(STAY_TASKS)),
        ("dq2", "Matched-32 SFT", "Gen-1 facts", len(STAY_TASKS)),
        ("dq1_cov24", "Matched-32 SFT", "Unmatched-8 SFT", len(COVERED_24)),
        ("dq2_cov24", "Matched-32 SFT", "Gen-1 facts", len(COVERED_24)),
    ):
        h1 = holm([m[qkey]["p1"] for m in models_data])
        h2 = holm([m[qkey]["p2"] for m in models_data])
        for i, m in enumerate(models_data):
            m[qkey]["p1_holm"] = h1[i]
            m[qkey]["p2_holm"] = h2[i]
            m[qkey]["reading"] = reading(m[qkey], new_n, old_n, n_t)

    return models_data


def write_outputs(out: pathlib.Path, models_data: list[dict], expect_commit: str) -> None:
    out.mkdir(parents=True, exist_ok=True)

    def write_csv(name, header, body):
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in row] for row in body])

    pt27_rows = []
    for m in models_data:
        s27 = m["stay27"]
        for t in STAY_TASKS:
            in_u8 = "u8_seen_5" if t in U8_SEEN_IN_STAY27 else ("const_start_excl_3" if t in CONSTANT_START_EXCLUDED else "u8_unseen_cov_19")
            grp = "same text" if t in SAME_TEXT_TASKS else "position"
            pt27_rows.append([
                m["model"], plan_of(t), grp, in_u8, t,
                sum(s27["none"][0][t].values()),
                sum(s27["u8"][0][t].values()),
                sum(s27["m32"][0][t].values()),
                sum(s27["gen0"][0][t].values()),
                sum(s27["gen1"][0][t].values()),
                sum(s27["gen3"][0][t].values()),
                m["dq1"]["dt"][t], m["dq2"]["dt"][t], 20,
            ])
    write_csv(
        "distill_matched_per_task_stay27.csv",
        ["model", "plan", "group", "u8_coverage", "task", "none", "u8_sft", "m32_sft",
         "gen0_facts", "gen1_facts", "gen3_facts", "d_t_m32_vs_u8", "d_t_m32_vs_gen1", "pairs"],
        pt27_rows,
    )

    pto8_rows = []
    for m in models_data:
        o8_d = m["orig8_m32"][0]
        for t in ORIG8:
            cov = "seen_in_u8" if t in ORIG8_SEEN_IN_U8 else "newly_covered_unseen6"
            pto8_rows.append([m["model"], cov, t, sum(o8_d[t].values()), len(DEV_SEEDS)])
    write_csv("distill_matched_per_task_orig8.csv", ["model", "u8_coverage", "task", "m32_sft_solved", "pairs"], pto8_rows)

    test_rows = []
    n_m = len(models_data)
    for m in models_data:
        for qname, key, n_t, is_prim in (
            ("DQ1_m32_vs_u8_stay27", "dq1", len(STAY_TASKS), True),
            ("DQ2_m32_vs_gen1_stay27", "dq2", len(STAY_TASKS), True),
            ("Desc_DQ1_m32_vs_u8_cov24", "dq1_cov24", len(COVERED_24), False),
            ("Desc_DQ2_m32_vs_gen1_cov24", "dq2_cov24", len(COVERED_24), False),
            ("Desc_m32_vs_none_stay27", "vs_none", len(STAY_TASKS), False),
            ("Desc_m32_vs_gen0_stay27", "vs_g0", len(STAY_TASKS), False),
            ("Desc_m32_vs_gen3_stay27", "vs_g3", len(STAY_TASKS), False),
        ):
            q = m[key]
            test_rows.append([
                m["model"], qname, n_t, q["pairs"], q["new"], q["old"], q["any_success"],
                q["nonzero"], q["sum_d"], q["p1"], q.get("p1_holm", ""), len(q["dl"]), q["sum_l"],
                q["p2"], q.get("p2_holm", ""), q["only_new"], q["only_old"], q["p3"],
                n_m if is_prim else 1, q.get("reading", "descriptive only"),
            ])
    write_csv(
        "distill_matched_tests.csv",
        ["model", "comparison", "tasks", "pairs", "new_successes", "old_successes", "tasks_any_success",
         "tasks_nonzero", "sum_d", "p_t1", "p_t1_holm", "layouts", "sum_layout_differences",
         "p_t2", "p_t2_holm", "only_new", "only_old", "p_t3_mcnemar", "family_size", "reading"],
        test_rows,
    )

    res_rows = []
    for m in models_data:
        arms_list = [
            ("stay27", "none", m["stay27"]["none"]),
            ("stay27", "u8_sft", m["stay27"]["u8"]),
            ("stay27", "m32_sft", m["stay27"]["m32"]),
            ("stay27", "gen0_facts", m["stay27"]["gen0"]),
            ("stay27", "gen1_facts", m["stay27"]["gen1"]),
            ("stay27", "gen3_facts", m["stay27"]["gen3"]),
            ("orig8", "m32_sft", m["orig8_m32"]),
        ]
        for suite, arm_label, (d, r) in arms_list:
            tot_tok = r["prompt_tokens"] + r["completion_tokens"]
            res_rows.append([
                m["model"], suite, arm_label, sum(sum(v.values()) for v in d.values()),
                sum(len(v) for v in d.values()), r["steps"], r["invalid"], r["replies"],
                r["no_label"], r["clipped"], r["arith_replies"],
                r["prompt_tokens"], r["completion_tokens"], tot_tok, r["wall_s"],
                " ".join(sorted(r["commits"])),
            ])
    write_csv(
        "distill_matched_resources.csv",
        ["model", "suite", "arm", "solved", "episodes", "steps", "invalid", "replies",
         "no_action_label", "clipped", "arith_replies", "prompt_tokens", "completion_tokens",
         "total_tokens", "eval_wall_s", "code_commit"],
        res_rows,
    )

    def qdict(q, prim=True):
        d = {
            "new": q["new"], "old": q["old"], "pairs": q["pairs"],
            "sum_d": q["sum_d"], "p_t1": q["p1"], "sum_l": q["sum_l"], "p_t2": q["p2"],
            "only_new": q["only_new"], "only_old": q["only_old"], "p_t3": q["p3"],
            "nonzero": q["nonzero"], "up": q["up"], "down": q["down"],
        }
        if prim:
            d["p_t1_holm"] = q["p1_holm"]
            d["p_t2_holm"] = q["p2_holm"]
            d["reading"] = q["reading"]
        return d

    summary = {
        "outcome": "complete",
        "expect_commit": expect_commit,
        "family": [m["tag"] for m in models_data],
        "models": {},
    }
    for m in models_data:
        s27 = m["stay27"]
        o8 = m["orig8_m32"][0]
        summary["models"][m["tag"]] = {
            "stay27_totals": {k: total(v[0], STAY_TASKS) for k, v in s27.items()},
            "stay27_covered24": {k: total(v[0], COVERED_24) for k, v in s27.items()},
            "stay27_const_start3": {k: total(v[0], sorted(CONSTANT_START_EXCLUDED)) for k, v in s27.items()},
            "stay27_u8_seen5": {k: total(v[0], sorted(U8_SEEN_IN_STAY27)) for k, v in s27.items()},
            "stay27_u8_unseen22": {k: total(v[0], U8_UNSEEN_IN_STAY27) for k, v in s27.items()},
            "stay27_u8_unseen_cov19": {k: total(v[0], U8_UNSEEN_COVERED_19) for k, v in s27.items()},
            "stay27_position17": {k: total(v[0], POSITION_TASKS) for k, v in s27.items()},
            "stay27_same_text10": {k: total(v[0], SAME_TEXT_TASKS) for k, v in s27.items()},
            "orig8_m32_total": total(o8, ORIG8),
            "orig8_m32_seen2": total(o8, sorted(ORIG8_SEEN_IN_U8)),
            "orig8_m32_unseen6": total(o8, [t for t in ORIG8 if t not in ORIG8_SEEN_IN_U8]),
            "dq1_m32_vs_u8": qdict(m["dq1"], True),
            "dq2_m32_vs_gen1": qdict(m["dq2"], True),
            "dq1_cov24_desc": qdict(m["dq1_cov24"], True),
            "dq2_cov24_desc": qdict(m["dq2_cov24"], True),
            "desc_m32_vs_none": qdict(m["vs_none"], False),
            "desc_m32_vs_gen0": qdict(m["vs_g0"], False),
            "desc_m32_vs_gen3": qdict(m["vs_g3"], False),
        }
    (out / "distill_matched_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="runs_distill_matched")
    ap.add_argument("--facts-runs", default="runs_newtasks")
    ap.add_argument("--models", required=True, help="comma-separated Holm family tags: gemma-4-e4b,qwen3.5-9b")
    ap.add_argument("--expect-commit", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    tags = a.models.split(",")
    unknown = [t for t in tags if t not in [tag for _, tag in MODELS]]
    if unknown or len(set(tags)) != len(tags):
        print(f"--models: unknown or repeated tag in {tags}", file=sys.stderr)
        raise SystemExit(2)
    if not re.fullmatch(r"[0-9a-f]{40}", a.expect_commit):
        ap.error("--expect-commit must be 40 lowercase hex digits")

    wanted = [m for m in MODELS if m[1] in tags]
    out = pathlib.Path(a.out) if a.out else None
    if out is not None:
        for name in OUT_FILES:
            (out / name).unlink(missing_ok=True)

    models_data = analyse(pathlib.Path(a.runs), pathlib.Path(a.facts_runs), wanted, a.expect_commit, out)
    print(f"## Matched-coverage 32-task distillation (Holm family: {', '.join(t for _, t in wanted)})\n")
    for m in models_data:
        s27 = m["stay27"]
        o8 = m["orig8_m32"][0]
        print(f"### {m['model']}")
        print(f"- 27 STAY (/540): none={total(s27['none'][0], STAY_TASKS)}, u8_sft={total(s27['u8'][0], STAY_TASKS)}, "
              f"m32_sft={total(s27['m32'][0], STAY_TASKS)}, Gen-0={total(s27['gen0'][0], STAY_TASKS)}, "
              f"Gen-1={total(s27['gen1'][0], STAY_TASKS)}, Gen-3={total(s27['gen3'][0], STAY_TASKS)}")
        print(f"- Covered-24 (/480): m32_sft={total(s27['m32'][0], COVERED_24)}, u8_sft={total(s27['u8'][0], COVERED_24)}, "
              f"Gen-1={total(s27['gen1'][0], COVERED_24)}")
        print(f"- Orig 8 m32_sft: {total(o8, ORIG8)}/240 (Seen-2 {total(o8, sorted(ORIG8_SEEN_IN_U8))}/60, "
              f"Unseen-6 {total(o8, [t for t in ORIG8 if t not in ORIG8_SEEN_IN_U8])}/180)")
        print(f"- D-Q1 (m32 vs u8): sum d {m['dq1']['sum_d']:+d}, T1 p={m['dq1']['p1']:.4f} (Holm {m['dq1']['p1_holm']:.4f}), "
              f"T2 p={m['dq1']['p2']:.4f} (Holm {m['dq1']['p2_holm']:.4f}), T3 {m['dq1']['only_new']}/{m['dq1']['only_old']} p={m['dq1']['p3']:.4f} -> **{m['dq1']['reading']}**")
        print(f"- D-Q2 (m32 vs Gen-1): sum d {m['dq2']['sum_d']:+d}, T1 p={m['dq2']['p1']:.4f} (Holm {m['dq2']['p1_holm']:.4f}), "
              f"T2 p={m['dq2']['p2']:.4f} (Holm {m['dq2']['p2_holm']:.4f}), T3 {m['dq2']['only_new']}/{m['dq2']['only_old']} p={m['dq2']['p3']:.4f} -> **{m['dq2']['reading']}**\n")
    if out is not None:
        write_outputs(out, models_data, a.expect_commit)


if __name__ == "__main__":
    main()
