"""summarize_opus_teacher.py - pre-read check, tables, and tests for FOLLOWUP-OPUS-TEACHER.md.

Supports two independent model families (--family):
  - small (default): Gemma-4-E4B-it, Qwen3.5-9B (ob1 vs m32, ob2 vs t27b, ob3 vs none)
  - large (Amendment 1): Qwen3.8-27B-FP8, Qwen4-35B-A3B-FP8 (oq1 vs m32, oq2 vs none; all under --runs)

    python summarize_opus_teacher.py --family small --runs runs_opus_teacher --distill-runs runs_distill_matched \
        --followup-runs runs_followups --facts-runs runs_newtasks --api-runs runs_api \
        --sft-info-dir ckpt --expect-commit <40-hex> --precheck
    python summarize_opus_teacher.py --family large --runs runs_opus_teacher --facts-runs runs_newtasks \
        --api-runs runs_api --sft-info-dir ckpt --expect-commit <40-hex> --precheck
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re

from newtasks_bed import BED_SEEDS, plan_of
from summarize_distill_matched import (
    CONSTANT_START_EXCLUDED,
    COVERED_24,
    MODELS,
    STAY_TASKS,
    compare_pair,
    load_level,
    reading,
    total,
)
from summarize_followups import precheck_arm
from summarize_gen2 import SHA, holm

LARGE_MODELS = [("Qwen3.8-27B-FP8", "qwen3.8-27b"), ("Qwen4-35B-A3B-FP8", "qwen4-35b")]
VALID_COMPS_SMALL = ("ob1", "ob2", "ob3")
VALID_COMPS_LARGE = ("oq1", "oq2")
OUT_FILES = [
    "opus_teacher_summary.json",
    "opus_teacher_tests.csv",
    "opus_teacher_per_task.csv",
    "opus_teacher_resources.csv",
]
LARGE_OUT_FILES = [
    "opus_teacher_large_summary.json",
    "opus_teacher_large_tests.csv",
    "opus_teacher_large_per_task.csv",
    "opus_teacher_large_resources.csv",
]


def _check_sft_info(sft_dir: pathlib.Path, ckpt_name: str, problems: list[str]) -> dict | None:
    p = sft_dir / ckpt_name / "sft_info.json"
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


def _check_vllm_sub(root: pathlib.Path, want_sub: str, problems: list[str]) -> None:
    base = root / "none"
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


def run_precheck(runs: pathlib.Path, distill_runs: pathlib.Path, followup_runs: pathlib.Path,
                 wanted: list[tuple[str, str]], comps: list[str], expect_commit: str,
                 sft_info_dir: pathlib.Path | None, family: str = "small") -> tuple[list[str], dict]:
    problems, report = [], {}
    for label, tag in wanted:
        mres = {}
        is_q4 = (tag == "qwen4-35b")
        mres["ob_new" if family == "small" else "oq_new"] = precheck_arm(
            runs / f"{tag}-opus55-stay27", "none", STAY_TASKS, BED_SEEDS,
            None, expect_commit, "multiturn_sft", not is_q4, problems,
        )
        if is_q4:
            _check_vllm_sub(runs / f"{tag}-opus55-stay27", "0.35.0", problems)
        if sft_info_dir is not None:
            info = _check_sft_info(sft_info_dir, f"{tag}-opus55-lora", problems)
            if info is not None:
                mres["sft_info_opus55"] = info
            if family == "large" and "oq1" in comps:
                minfo = _check_sft_info(sft_info_dir, f"{tag}-m32-lora", problems)
                if minfo is not None:
                    mres["sft_info_m32"] = minfo

        if family == "small":
            if "ob1" in comps:
                mres["ob1_old"] = precheck_arm(
                    distill_runs / f"{tag}-m32-stay27", "none", STAY_TASKS, BED_SEEDS,
                    None, None, "multiturn_sft", False, problems,
                )
            if "ob2" in comps:
                mres["ob2_old"] = precheck_arm(
                    followup_runs / f"{tag}-t27b-stay27", "none", STAY_TASKS, BED_SEEDS,
                    None, None, "multiturn_sft", True, problems,
                )
            if "ob3" in comps:
                mres["ob3_old"] = precheck_arm(
                    distill_runs / f"{tag}-none-stay27", "none", STAY_TASKS, BED_SEEDS,
                    None, None, "team", False, problems,
                )
        else:
            if "oq1" in comps:
                mres["oq1_old"] = precheck_arm(
                    runs / f"{tag}-m32-stay27", "none", STAY_TASKS, BED_SEEDS,
                    None, expect_commit, "multiturn_sft", not is_q4, problems,
                )
                if is_q4:
                    _check_vllm_sub(runs / f"{tag}-m32-stay27", "0.35.0", problems)
            if "oq2" in comps:
                mres["oq2_old"] = precheck_arm(
                    runs / f"{tag}-none-stay27", "none", STAY_TASKS, BED_SEEDS,
                    None, expect_commit, "team", not is_q4, problems,
                )
                if is_q4:
                    _check_vllm_sub(runs / f"{tag}-none-stay27", "0.35.0", problems)
        report[tag] = {"label": label, "arms": mres}
    return problems, report


def analyse(runs: pathlib.Path, distill_runs: pathlib.Path, followup_runs: pathlib.Path,
            facts_runs: pathlib.Path, api_runs: pathlib.Path,
            wanted: list[tuple[str, str]], comps: list[str], expect_commit: str,
            family: str = "small") -> dict:
    problems = []
    per_model = {}

    desc_refs = {}
    for key, path in (
        ("vs_opus_gen1", api_runs / "claude-opus-5-5-gen1"),
        ("vs_opus_gen0", api_runs / "claude-opus-5-5-gen0"),
        ("vs_27b_gen1", facts_runs / "qwen3.8-27b-gen1"),
    ):
        sha = SHA["Gen-0"] if "gen0" in key else SHA["Gen-1"]
        if (path / "facts").is_dir():
            d, r = load_level(path, "facts", STAY_TASKS, BED_SEEDS, sha, None, "team", problems)
            desc_refs[key] = (d, r)

    new_arm_key = "ob_new" if family == "small" else "oq_new"
    for label, tag in wanted:
        entry = {"model": label, "tag": tag, "comps": {}, "arms": {}}
        arm_new, r_new = load_level(
            runs / f"{tag}-opus55-stay27", "none", STAY_TASKS, BED_SEEDS,
            None, expect_commit, "multiturn_sft", problems,
        )
        if not problems:
            entry["arms"][new_arm_key] = (arm_new, r_new)
            for rk, (rd, rr) in desc_refs.items():
                entry["comps"][f"ob_{rk}_desc" if family == "small" else f"oq_{rk}_desc"] = compare_pair(
                    arm_new, rd, r_new, rr, STAY_TASKS, BED_SEEDS
                )
            if (facts_runs / f"{tag}-gen1" / "facts").is_dir():
                gd, gr = load_level(
                    facts_runs / f"{tag}-gen1", "facts", STAY_TASKS, BED_SEEDS,
                    SHA["Gen-1"], None, "team", problems,
                )
                if not problems:
                    k = "ob_vs_gen1_desc" if family == "small" else "oq_vs_gen1_desc"
                    entry["comps"][k] = compare_pair(arm_new, gd, r_new, gr, STAY_TASKS, BED_SEEDS)

        if family == "small":
            specs = (
                ("ob1", distill_runs / f"{tag}-m32-stay27", None, "multiturn_sft", "ob1_old"),
                ("ob2", followup_runs / f"{tag}-t27b-stay27", None, "multiturn_sft", "ob2_old"),
                ("ob3", distill_runs / f"{tag}-none-stay27", None, "team", "ob3_old"),
            )
        else:
            specs = (
                ("oq1", runs / f"{tag}-m32-stay27", expect_commit, "multiturn_sft", "oq1_old"),
                ("oq2", runs / f"{tag}-none-stay27", expect_commit, "team", "oq2_old"),
            )

        for ckey, path, c_commit, style, arm_k in specs:
            if ckey not in comps:
                continue
            old_d, old_r = load_level(path, "none", STAY_TASKS, BED_SEEDS, None, c_commit, style, problems)
            if not problems:
                entry["arms"][arm_k] = (old_d, old_r)
                entry["comps"][ckey] = compare_pair(arm_new, old_d, r_new, old_r, STAY_TASKS, BED_SEEDS)
                entry["comps"][f"{ckey}_cov24"] = compare_pair(arm_new, old_d, r_new, old_r, COVERED_24, BED_SEEDS)
                entry["comps"][f"{ckey}_const3"] = compare_pair(
                    arm_new, old_d, r_new, old_r, sorted(CONSTANT_START_EXCLUDED), BED_SEEDS
                )

        if family == "large" and not problems and "oq1_old" in entry["arms"] and "oq2_old" in entry["arms"]:
            m32_d, m32_r = entry["arms"]["oq1_old"]
            none_d, none_r = entry["arms"]["oq2_old"]
            entry["comps"]["oq_m32_vs_none_desc"] = compare_pair(m32_d, none_d, m32_r, none_r, STAY_TASKS, BED_SEEDS)
        per_model[tag] = entry

    if problems:
        raise RuntimeError("\n".join(problems))

    m_list = [per_model[tag] for _, tag in wanted]
    comp_defs = (
        ("ob1", "Opus-5.5-taught student", "Program-taught student"),
        ("ob2", "Opus-5.5-taught student", "27B-taught student"),
        ("ob3", "Opus-5.5-taught student", "Untrained (no text, team)"),
        ("oq1", "Opus-5.5-taught student", "Program-taught student"),
        ("oq2", "Opus-5.5-taught student", "Untrained (no text, team)"),
    )
    for ckey, new_n, old_n in comp_defs:
        if ckey in comps:
            h1 = holm([m["comps"][ckey]["p1"] for m in m_list])
            h2 = holm([m["comps"][ckey]["p2"] for m in m_list])
            for m, p1h, p2h in zip(m_list, h1, h2):
                c = m["comps"][ckey]
                c["p1_holm"], c["p2_holm"] = p1h, p2h
                c["reading"] = reading(c, new_n, old_n, len(STAY_TASKS))

    return {"models": m_list, "comps": comps, "expect_commit": expect_commit, "family": family}


def write_outputs(out: pathlib.Path, res: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    family = res["family"]
    prefix = "opus_teacher" if family == "small" else "opus_teacher_large"
    all_comps = VALID_COMPS_SMALL if family == "small" else VALID_COMPS_LARGE

    def write_csv(name, header, body):
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in row] for row in body])

    test_rows, per_task_rows, res_rows = [], [], []
    summary = {"outcome": "complete", "family": family, "expect_commit": res["expect_commit"], "models": {}}

    for m in res["models"]:
        tag, label = m["tag"], m["model"]
        msum = {}
        for ckey in res["comps"]:
            c = m["comps"][ckey]
            test_rows.append([
                label, ckey, len(STAY_TASKS), c["pairs"], c["new"], c["old"], c["any_success"],
                c["nonzero"], c["sum_d"], c["p1"], c.get("p1_holm", ""),
                len(c["dl"]), c["sum_l"], c["p2"], c.get("p2_holm", ""),
                c["only_new"], c["only_old"], c["p3"], len(res["models"]), c["reading"],
            ])
            msum[ckey] = {k: v for k, v in c.items() if k not in ("dt", "dl")}
            msum[f"{ckey}_cov24"] = {k: v for k, v in m["comps"][f"{ckey}_cov24"].items() if k not in ("dt", "dl")}
            msum[f"{ckey}_const3"] = {k: v for k, v in m["comps"][f"{ckey}_const3"].items() if k not in ("dt", "dl")}
        for ckey in sorted(k for k in m["comps"] if k.endswith("_desc")):
            msum[ckey] = {k: v for k, v in m["comps"][ckey].items() if k not in ("dt", "dl")}

        for t in STAY_TASKS:
            row = [label, plan_of(t), t]
            for ckey in all_comps:
                row.append(m["comps"][ckey]["dt"][t] if ckey in m["comps"] else "")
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
        f"{prefix}_tests.csv",
        ["model", "comparison", "tasks", "pairs", "new_successes", "old_successes", "tasks_any_success",
         "tasks_nonzero", "sum_d", "p_t1", "p_t1_holm", "layouts", "sum_layout_differences",
         "p_t2", "p_t2_holm", "only_new", "only_old", "p_t3_mcnemar", "family_size", "reading"],
        test_rows,
    )
    write_csv(f"{prefix}_per_task.csv", ["model", "plan", "task", *(f"{c}_dt" for c in all_comps)], per_task_rows)
    write_csv(
        f"{prefix}_resources.csv",
        ["model", "arm", "solved", "episodes", "steps", "invalid", "replies", "no_action_label",
         "clipped", "arith_replies", "prompt_tokens", "completion_tokens", "total_tokens", "eval_wall_s", "code_commit"],
        res_rows,
    )
    (out / f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--family", choices=["small", "large"], default="small")
    ap.add_argument("--runs", default="runs_opus_teacher")
    ap.add_argument("--distill-runs", default="runs_distill_matched")
    ap.add_argument("--followup-runs", default="runs_followups")
    ap.add_argument("--facts-runs", default="runs_newtasks")
    ap.add_argument("--api-runs", default="runs_api")
    ap.add_argument("--models", default=None)
    ap.add_argument("--comparisons", default=None)
    ap.add_argument("--expect-commit", required=True)
    ap.add_argument("--sft-info-dir", default=None)
    ap.add_argument("--precheck", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    if not re.fullmatch(r"[0-9a-f]{40}", a.expect_commit):
        ap.error("--expect-commit must be 40 lowercase hex digits")

    pool = MODELS if a.family == "small" else LARGE_MODELS
    valid_comps = VALID_COMPS_SMALL if a.family == "small" else VALID_COMPS_LARGE
    models_str = a.models if a.models is not None else ",".join(t for _, t in pool)
    comps_str = a.comparisons if a.comparisons is not None else ",".join(valid_comps)

    tags = models_str.split(",")
    known = {tag for _, tag in pool}
    if any(t not in known for t in tags) or len(set(tags)) != len(tags):
        raise SystemExit(f"--models: unknown or duplicate tag in {tags} for family {a.family}")
    wanted = [m for m in pool if m[1] in tags]
    comps = comps_str.split(",")
    if any(c not in valid_comps for c in comps) or len(set(comps)) != len(comps):
        raise SystemExit(f"--comparisons: invalid in {comps} for family {a.family}")

    runs = pathlib.Path(a.runs)
    d_runs = pathlib.Path(a.distill_runs)
    fu_runs = pathlib.Path(a.followup_runs)
    f_runs = pathlib.Path(a.facts_runs)
    api_runs = pathlib.Path(a.api_runs)
    sft_dir = pathlib.Path(a.sft_info_dir) if a.sft_info_dir else None

    problems, pre = run_precheck(runs, d_runs, fu_runs, wanted, comps, a.expect_commit, sft_dir, family=a.family)
    if problems:
        print("## PROBLEMS\n")
        for p in problems:
            print("- " + p)
        return 1

    print(f"## Opus-teacher pre-read check passed ({a.family}; {', '.join(t for _, t in wanted)}; {', '.join(comps)})\n")
    for tag, info in pre.items():
        for aname, r in sorted(info["arms"].items()):
            if isinstance(r, dict) and "episodes" in r:
                print(f"- {tag} {aname}: {r['episodes']} eps, {r['steps']} steps, {r['invalid']} invalid, "
                      f"{r['think_replies']} <think>, {r['prompt_tokens'] + r['completion_tokens']} tok")
    if a.precheck:
        return 0

    res = analyse(runs, d_runs, fu_runs, f_runs, api_runs, wanted, comps, a.expect_commit, family=a.family)
    print(f"\n## Opus-teacher results ({a.family}; Holm family: {', '.join(t for _, t in wanted)})\n")
    for m in res["models"]:
        print(f"### {m['model']}")
        for ckey in comps:
            c = m["comps"][ckey]
            print(f"- {ckey.upper()}: {c['new']} vs {c['old']} / {c['pairs']}, "
                  f"T1 p={c['p1']:.4f} (Holm {c['p1_holm']:.4f}), "
                  f"T2 p={c['p2']:.4f} (Holm {c['p2_holm']:.4f}), "
                  f"T3 {c['only_new']}/{c['only_old']} p={c['p3']:.4f} -> **{c['reading']}**")
    if a.out:
        write_outputs(pathlib.Path(a.out), res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
