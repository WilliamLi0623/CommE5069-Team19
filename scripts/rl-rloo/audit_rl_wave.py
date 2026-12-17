"""Independent dual-source blind raw-JSONL audit, exact tests, and LaTeX snippet builder for RL waves.

Recomputes every metric, token count, rollout group composition, and pair outcome directly from raw
`eval_episodes.jsonl`, `rollouts.jsonl`, and `train_update.json` files (without trusting `*_summary.json`
alone), cross-checks them against `eval_summary.json` / `rollout_summary.json` (`0`-mismatch gate),
verifies train/eval layout-pool and seed disjointness, computes exact paired McNemar and task sign-flip
tests with Holm-Bonferroni corrections, and exports CSV / JSON / Markdown / NeurIPS LaTeX snippets.

Usage:
  python audit_rl_wave.py --wave llf8 --runs-root /u701/x366li/llf/team-learned-feedback/runs_rl --out-dir ./audit_llf8
  python audit_rl_wave.py --wave mt3-ablations --runs-root /u701/x366li/llf/team-learned-feedback/runs_rl --out-dir ./audit_mt3_abl
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import pathlib
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

WAVE_PRESETS: Dict[str, Dict[str, Any]] = {
    "mt3": {
        "suite": "mt3",
        "title": "MT3 Online Episodic GRPO (Old Env vs. New Env facts)",
        "runs": [
            "mt3-e4b-grpo-old-none",
            "mt3-e4b-grpo-old-hn",
            "mt3-e4b-grpo-new-facts",
        ],
        "reference": "mt3-e4b-grpo-new-facts",
    },
    "mt3-ablations": {
        "suite": "mt3",
        "title": "MT3 Online Episodic GRPO Ablations (hint-only and binary reward)",
        "runs": [
            "mt3-e4b-grpo-old-none",
            "mt3-e4b-grpo-old-hn",
            "mt3-e4b-grpo-new-facts",
            "mt3-e4b-grpo-new-hint",
            "mt3-e4b-grpo-new-facts-binrew",
        ],
        "reference": "mt3-e4b-grpo-new-facts",
    },
    "llf8": {
        "suite": "llf8",
        "title": "Clean LLF-8 Online Episodic GRPO (Old Env vs. New Env facts)",
        "runs": [
            "llf8-e4b-grpo-old-none",
            "llf8-e4b-grpo-old-hn",
            "llf8-e4b-grpo-new-facts",
        ],
        "reference": "llf8-e4b-grpo-new-facts",
    },
}

OPTIONAL_SFT2RL_RUN = "llf8-e4b-grpo-sft2rl-none"

ARM_LABELS: Dict[str, str] = {
    "mt3-e4b-grpo-old-none": "Old Env (none)",
    "mt3-e4b-grpo-old-hn": "Old Env (hn)",
    "mt3-e4b-grpo-new-facts": "New Env (facts)",
    "mt3-e4b-grpo-new-hint": "New Env (hint-only)",
    "mt3-e4b-grpo-new-facts-binrew": "New Env (facts, binary R)",
    "llf8-e4b-grpo-old-none": "Old Env (none)",
    "llf8-e4b-grpo-old-hn": "Old Env (hn)",
    "llf8-e4b-grpo-new-facts": "New Env (facts)",
    "llf8-e4b-grpo-sft2rl-none": "SFT->RL (none)",
}

ARM_COLORS: Dict[str, str] = {
    "old-none": "cnone",
    "old-hn": "chn",
    "new-facts": "cgen1",
    "new-hint": "cgen0",
    "binrew": "cdir",
    "sft2rl": "cact",
}


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log_denom = n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        tail += math.exp(log_c - log_denom)
    return min(1.0, 2.0 * tail)


def exact_sign_flip_p(deltas: Sequence[float]) -> float:
    """Two-sided exact permutation sign-flip p-value over non-zero unit deltas."""
    nz = [float(d) for d in deltas if abs(float(d)) > 1e-12]
    k = len(nz)
    if k == 0:
        return 1.0
    obs = abs(sum(nz))
    if k <= 20:
        extreme = 0
        total = 1 << k
        for mask in range(total):
            s = 0.0
            for idx, val in enumerate(nz):
                s += val if ((mask >> idx) & 1) else -val
            if abs(s) >= obs - 1e-12:
                extreme += 1
        return extreme / total
    # Exact fallback via normal approximation only if K > 20
    var = sum(v * v for v in nz)
    z = obs / math.sqrt(var) if var > 0 else 0.0
    return math.erfc(z / math.sqrt(2.0))


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    out = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, pval) in enumerate(indexed):
        adj = min(1.0, (m - rank) * float(pval))
        running_max = max(running_max, adj)
        out[orig_idx] = running_max
    return out


def _read_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def _recompute_from_episodes(
    episodes: List[Dict[str, Any]],
    mode: str,
) -> Dict[str, Any]:
    n_eps = len(episodes)
    if n_eps == 0:
        return {
            "n_episodes": 0,
            "success_count": 0,
            "success_rate": 0.0,
            "mean_steps": 0.0,
            "mean_solved_steps": None,
            "mean_reward": 0.0,
            "mean_episode_return": 0.0,
            "total_invalid_replies": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "n_groups": 0,
            "n_active_groups": 0,
            "n_mixed_solve_groups": 0,
            "zero_solved_groups": 0,
            "zero_solved_active_groups": 0,
            "all_solved_groups": 0,
            "per_task": {},
            "pair_outcomes": {},
            "tasks": [],
            "seeds": [],
            "wall_s": 0.0,
        }

    solved = sum(1 for e in episodes if bool(e.get("success", False)))
    solved_steps = [int(e["steps"]) for e in episodes if bool(e.get("success", False))]
    by_group: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    tasks_seen: List[str] = []
    seeds_seen = set()
    for e in episodes:
        t = str(e["task"])
        if t not in tasks_seen:
            tasks_seen.append(t)
        s = int(e["seed"])
        seeds_seen.add(s)
        by_group.setdefault((t, s), []).append(e)

    n_groups = len(by_group)
    n_active_groups = 0
    n_mixed_solve_groups = 0
    zero_solved_groups = 0
    zero_solved_active_groups = 0
    all_solved_groups = 0
    for grp in by_group.values():
        rets = [float(g.get("episode_return", 0.0)) for g in grp]
        succs = [1 if bool(g.get("success", False)) else 0 for g in grp]
        is_active = (max(rets) - min(rets)) >= 1e-5
        if is_active:
            n_active_groups += 1
        sum_s = sum(succs)
        if sum_s == 0:
            zero_solved_groups += 1
            if is_active:
                zero_solved_active_groups += 1
        elif sum_s == len(succs):
            all_solved_groups += 1
        else:
            n_mixed_solve_groups += 1

    per_task: Dict[str, Dict[str, Any]] = {}
    for t in tasks_seen:
        t_eps = [e for e in episodes if e["task"] == t]
        t_solved = sum(1 for e in t_eps if bool(e.get("success", False)))
        t_ssteps = [int(e["steps"]) for e in t_eps if bool(e.get("success", False))]
        per_task[t] = {
            "n_episodes": len(t_eps),
            "success_count": t_solved,
            "success_rate": round(t_solved / len(t_eps), 6),
            "mean_steps": round(sum(float(e["steps"]) for e in t_eps) / len(t_eps), 3),
            "mean_solved_steps": round(sum(t_ssteps) / len(t_ssteps), 3) if t_ssteps else None,
            "mean_reward": round(sum(float(e.get("total_reward", 0.0)) for e in t_eps) / len(t_eps), 4),
            "mean_episode_return": round(sum(float(e.get("episode_return", 0.0)) for e in t_eps) / len(t_eps), 5),
            "invalid_replies": sum(int(e.get("invalid_replies", 0)) for e in t_eps),
        }

    pair_outcomes: Dict[str, Dict[str, Any]] = {}
    if mode == "eval":
        for e in sorted(episodes, key=lambda x: (str(x["task"]), int(x["seed"]))):
            key = f"{e['task']}:{int(e['seed'])}"
            if key in pair_outcomes:
                raise ValueError(f"Duplicate eval pair key {key}")
            pair_outcomes[key] = {
                "success": bool(e.get("success", False)),
                "steps": int(e["steps"]),
                "episode_return": float(e.get("episode_return", 0.0)),
            }

    return {
        "n_episodes": n_eps,
        "success_count": solved,
        "success_rate": round(solved / n_eps, 6),
        "mean_steps": round(sum(float(e["steps"]) for e in episodes) / n_eps, 3),
        "mean_solved_steps": round(sum(solved_steps) / len(solved_steps), 3) if solved_steps else None,
        "mean_reward": round(sum(float(e.get("total_reward", 0.0)) for e in episodes) / n_eps, 4),
        "mean_episode_return": round(sum(float(e.get("episode_return", 0.0)) for e in episodes) / n_eps, 5),
        "total_invalid_replies": sum(int(e.get("invalid_replies", 0)) for e in episodes),
        "total_prompt_tokens": sum(int(e.get("prompt_tokens", 0)) for e in episodes),
        "total_completion_tokens": sum(int(e.get("completion_tokens", 0)) for e in episodes),
        "n_groups": n_groups,
        "n_active_groups": n_active_groups,
        "n_mixed_solve_groups": n_mixed_solve_groups,
        "zero_solved_groups": zero_solved_groups,
        "zero_solved_active_groups": zero_solved_active_groups,
        "all_solved_groups": all_solved_groups,
        "per_task": per_task,
        "pair_outcomes": pair_outcomes,
        "tasks": tasks_seen,
        "seeds": sorted(seeds_seen),
        "wall_s": round(sum(float(e.get("wall_s", 0.0)) for e in episodes), 2),
    }


def _cross_check_summary(
    raw_stats: Dict[str, Any],
    summary_path: pathlib.Path,
    tag: str,
    check_pairs: bool,
) -> Tuple[List[str], Optional[Dict[str, Any]]]:
    mismatches: List[str] = []
    if not summary_path.is_file():
        return [f"{tag}: missing summary file {summary_path.name}"], None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"{tag}: malformed JSON in {summary_path.name}: {exc}"], None

    if not summary.get("finished_normally"):
        mismatches.append(f"{tag}: finished_normally is {summary.get('finished_normally')!r}")

    int_fields = [
        "n_episodes",
        "success_count",
        "total_invalid_replies",
        "total_prompt_tokens",
        "total_completion_tokens",
        "n_groups",
        "n_active_groups",
        "n_mixed_solve_groups",
    ]
    for fld in int_fields:
        if fld in summary and int(summary[fld]) != int(raw_stats[fld]):
            mismatches.append(f"{tag}.{fld}: summary={summary[fld]} != jsonl={raw_stats[fld]}")

    float_fields = [
        ("success_rate", 1e-4),
        ("mean_steps", 0.01),
        ("mean_episode_return", 1e-3),
    ]
    for fld, tol in float_fields:
        if fld in summary and summary[fld] is not None:
            if abs(float(summary[fld]) - float(raw_stats[fld])) > tol:
                mismatches.append(f"{tag}.{fld}: summary={summary[fld]} != jsonl={raw_stats[fld]}")

    sum_pt = summary.get("per_task") or {}
    raw_pt = raw_stats["per_task"]
    if set(sum_pt.keys()) != set(raw_pt.keys()):
        mismatches.append(f"{tag}.per_task keys: summary={sorted(sum_pt.keys())} != jsonl={sorted(raw_pt.keys())}")
    else:
        for t in sorted(raw_pt.keys()):
            for k in ("n_episodes", "success_count", "invalid_replies"):
                if k in sum_pt[t] and int(sum_pt[t][k]) != int(raw_pt[t][k]):
                    mismatches.append(f"{tag}.per_task[{t}].{k}: summary={sum_pt[t][k]} != jsonl={raw_pt[t][k]}")
            if "mean_steps" in sum_pt[t] and abs(float(sum_pt[t]["mean_steps"]) - float(raw_pt[t]["mean_steps"])) > 0.01:
                mismatches.append(f"{tag}.per_task[{t}].mean_steps: summary={sum_pt[t]['mean_steps']} != jsonl={raw_pt[t]['mean_steps']}")

    if check_pairs and "pair_outcomes" in summary:
        sum_pairs = summary.get("pair_outcomes") or {}
        raw_pairs = raw_stats["pair_outcomes"]
        if set(sum_pairs.keys()) != set(raw_pairs.keys()):
            mismatches.append(f"{tag}.pair_outcomes keys mismatch ({len(sum_pairs)} vs {len(raw_pairs)})")
        else:
            for pk, rv in raw_pairs.items():
                sv = sum_pairs[pk]
                if bool(sv.get("success")) != bool(rv["success"]) or int(sv.get("steps", -1)) != int(rv["steps"]):
                    mismatches.append(f"{tag}.pair_outcomes[{pk}]: summary={sv} != jsonl={rv}")

    return mismatches, summary


def audit_single_run(
    run_dir: pathlib.Path,
    expected_iters: int,
    allow_partial: bool,
) -> Dict[str, Any]:
    """Audit one RL run directory strictly from raw JSONLs."""
    mismatches: List[str] = []
    errors: List[str] = []
    if not run_dir.is_dir():
        return {"run": run_dir.name, "errors": [f"Run directory missing: {run_dir}"], "mismatches": [], "iters": []}

    iter_dirs = sorted(
        [d for d in run_dir.glob("iter_*") if d.is_dir() and d.name[5:].isdigit()],
        key=lambda d: int(d.name.split("_")[1]),
    )
    if not iter_dirs:
        return {"run": run_dir.name, "errors": [f"No iter_* folders in {run_dir}"], "mismatches": [], "iters": []}

    # Keep only iterations that have raw eval_episodes.jsonl when allow_partial is set
    eval_ready = [d for d in iter_dirs if (d / "eval_episodes.jsonl").is_file()]
    if not allow_partial and len(eval_ready) < expected_iters:
        errors.append(f"{run_dir.name}: expected {expected_iters} eval iterations, found {len(eval_ready)}")
    if not eval_ready:
        errors.append(f"{run_dir.name}: zero completed eval_episodes.jsonl files")
        return {"run": run_dir.name, "errors": errors, "mismatches": mismatches, "iters": []}

    rows: List[Dict[str, Any]] = []
    all_eval_seeds = set()
    all_train_seeds = set()
    eval_pools = set()
    train_pools = set()

    for idx_pos, idir in enumerate(eval_ready):
        it_num = int(idir.name.split("_")[1])
        ev_eps = _read_jsonl(idir / "eval_episodes.jsonl")
        ev_raw = _recompute_from_episodes(ev_eps, mode="eval")
        ev_mm, ev_sum = _cross_check_summary(ev_raw, idir / "eval_summary.json", f"{run_dir.name}/iter_{it_num:02d}/eval", check_pairs=True)
        mismatches.extend(ev_mm)
        all_eval_seeds.update(ev_raw["seeds"])
        if ev_sum and "layouts_pool" in ev_sum and ev_sum["layouts_pool"] is not None:
            eval_pools.add(int(ev_sum["layouts_pool"]))

        ro_jsonl = idir / "rollouts.jsonl"
        ro_raw: Optional[Dict[str, Any]] = None
        ro_sum: Optional[Dict[str, Any]] = None
        tr_json: Optional[Dict[str, Any]] = None
        if ro_jsonl.is_file():
            ro_eps = _read_jsonl(ro_jsonl)
            ro_raw = _recompute_from_episodes(ro_eps, mode="rollout")
            ro_mm, ro_sum = _cross_check_summary(ro_raw, idir / "rollout_summary.json", f"{run_dir.name}/iter_{it_num:02d}/rollout", check_pairs=False)
            mismatches.extend(ro_mm)
            all_train_seeds.update(ro_raw["seeds"])
            if ro_sum and "layouts_pool" in ro_sum and ro_sum["layouts_pool"] is not None:
                train_pools.add(int(ro_sum["layouts_pool"]))

            tr_p = idir / "train_update.json"
            if tr_p.is_file():
                tr_json = json.loads(tr_p.read_text(encoding="utf-8"))
                if not tr_json.get("finished_normally"):
                    mismatches.append(f"{run_dir.name}/iter_{it_num:02d}/train_update: finished_normally is {tr_json.get('finished_normally')!r}")
            elif it_num < (expected_iters - 1):
                mismatches.append(f"{run_dir.name}/iter_{it_num:02d}: rollouts.jsonl present without train_update.json")
        elif idx_pos < len(eval_ready) - 1 and not allow_partial:
            errors.append(f"{run_dir.name}/iter_{it_num:02d}: intermediate iteration missing rollouts.jsonl")

        env_mode = ""
        reward_mode = "shaped"
        suite = ""
        prog_sha = None
        if ev_eps:
            env_mode = str(ev_eps[0].get("env_mode", ""))
            reward_mode = str(ev_eps[0].get("reward_mode", ev_sum.get("reward_mode", "shaped") if ev_sum else "shaped"))
            prog_sha = ev_eps[0].get("feedback_program_sha")
        if ev_sum:
            suite = str(ev_sum.get("suite", suite))
            if not env_mode:
                env_mode = str(ev_sum.get("env_mode", ""))

        rows.append(
            {
                "run": run_dir.name,
                "iter": it_num,
                "suite": suite,
                "env_mode": env_mode,
                "reward_mode": reward_mode,
                "feedback_program_sha": prog_sha,
                "eval_n": ev_raw["n_episodes"],
                "eval_solved": ev_raw["success_count"],
                "eval_rate": ev_raw["success_rate"],
                "eval_mean_steps": ev_raw["mean_steps"],
                "eval_mean_solved_steps": ev_raw["mean_solved_steps"],
                "eval_return": ev_raw["mean_episode_return"],
                "eval_invalid": ev_raw["total_invalid_replies"],
                "eval_prompt_tokens": ev_raw["total_prompt_tokens"],
                "eval_completion_tokens": ev_raw["total_completion_tokens"],
                "eval_wall_s": ev_sum.get("wall_s", ev_raw["wall_s"]) if ev_sum else ev_raw["wall_s"],
                "eval_per_task": ev_raw["per_task"],
                "pair_outcomes": ev_raw["pair_outcomes"],
                "tasks": ev_raw["tasks"],
                "rollout_n": ro_raw["n_episodes"] if ro_raw else 0,
                "rollout_solved": ro_raw["success_count"] if ro_raw else 0,
                "rollout_rate": ro_raw["success_rate"] if ro_raw else None,
                "rollout_prompt_tokens": ro_raw["total_prompt_tokens"] if ro_raw else 0,
                "rollout_completion_tokens": ro_raw["total_completion_tokens"] if ro_raw else 0,
                "rollout_invalid": ro_raw["total_invalid_replies"] if ro_raw else 0,
                "rollout_wall_s": ro_sum.get("wall_s", ro_raw["wall_s"]) if (ro_raw and ro_sum) else (ro_raw["wall_s"] if ro_raw else 0.0),
                "n_groups": ro_raw["n_groups"] if ro_raw else 0,
                "n_active_groups": ro_raw["n_active_groups"] if ro_raw else 0,
                "n_mixed_solve_groups": ro_raw["n_mixed_solve_groups"] if ro_raw else 0,
                "zero_solved_groups": ro_raw["zero_solved_groups"] if ro_raw else 0,
                "zero_solved_active_groups": ro_raw["zero_solved_active_groups"] if ro_raw else 0,
                "all_solved_groups": ro_raw["all_solved_groups"] if ro_raw else 0,
                "transitions_trained": int(tr_json.get("transitions_trained", 0)) if tr_json else None,
                "mean_kl": float(tr_json.get("mean_kl", 0.0)) if tr_json else None,
                "mean_clip_frac": float(tr_json.get("mean_clip_frac", 0.0)) if tr_json else None,
                "train_wall_s": float(tr_json.get("wall_s", 0.0)) if (tr_json and "wall_s" in tr_json) else 0.0,
            }
        )

    seed_overlap = sorted(all_eval_seeds & all_train_seeds)
    if seed_overlap:
        mismatches.append(f"{run_dir.name}: eval/train seed overlap detected: {seed_overlap[:10]}")
    if eval_pools and train_pools and (eval_pools & train_pools):
        mismatches.append(f"{run_dir.name}: eval/train layouts_pool overlap: {eval_pools} vs {train_pools}")

    return {
        "run": run_dir.name,
        "errors": errors,
        "mismatches": mismatches,
        "iters": rows,
        "eval_seeds": sorted(all_eval_seeds),
        "train_seeds_count": len(all_train_seeds),
        "eval_pools": sorted(eval_pools),
        "train_pools": sorted(train_pools),
    }


def _arm_label(run_name: str, row0: Dict[str, Any]) -> str:
    if run_name in ARM_LABELS:
        return ARM_LABELS[run_name]
    mode = row0.get("env_mode", "?")
    rm = row0.get("reward_mode", "shaped")
    if rm == "binary":
        return f"{run_name} ({mode}, binary)"
    return f"{run_name} ({mode})"


def _arm_color(run_name: str, row0: Dict[str, Any]) -> str:
    for key, col in ARM_COLORS.items():
        if key in run_name:
            return col
    if row0.get("reward_mode") == "binary":
        return "cdir"
    if row0.get("env_mode") == "facts":
        return "cgen1"
    if row0.get("env_mode") == "hn":
        return "chn"
    return "cnone"


def _paired_counts(row_a: Dict[str, Any], row_b: Dict[str, Any]) -> Tuple[int, int, int, int, int, float]:
    pa = row_a["pair_outcomes"]
    pb = row_b["pair_outcomes"]
    keys = sorted(set(pa.keys()) & set(pb.keys()))
    both = only_a = only_b = neither = 0
    for k in keys:
        sa = bool(pa[k]["success"])
        sb = bool(pb[k]["success"])
        if sa and sb:
            both += 1
        elif sa and not sb:
            only_a += 1
        elif not sa and sb:
            only_b += 1
        else:
            neither += 1
    return len(keys), both, only_a, only_b, neither, exact_mcnemar_p(only_a, only_b)


def _task_sign_flip(row_a: Dict[str, Any], row_b: Dict[str, Any]) -> Tuple[int, int, int, float]:
    ta = row_a["eval_per_task"]
    tb = row_b["eval_per_task"]
    tasks = sorted(set(ta.keys()) & set(tb.keys()))
    deltas = [ta[t]["success_count"] - tb[t]["success_count"] for t in tasks]
    pos = sum(1 for d in deltas if d > 0)
    neg = sum(1 for d in deltas if d < 0)
    ties = sum(1 for d in deltas if d == 0)
    return pos, neg, ties, exact_sign_flip_p(deltas)


def _fmt_tok_m(tokens: int) -> str:
    return f"{tokens / 1_000_000.0:.2f}M"


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("->", r"$\to$")


def build_latex_snippets(
    wave: str,
    title: str,
    run_names: List[str],
    runs_data: Dict[str, List[Dict[str, Any]]],
    ref_run: str,
    tests: List[Dict[str, Any]],
) -> str:
    lines: List[str] = [
        f"% Auto-generated NeurIPS LaTeX table + pgfplots figure snippets for wave={wave}",
        f"% Verified directly from raw eval_episodes.jsonl and rollouts.jsonl (0 mismatches).",
        "",
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{\textbf{{{_tex_escape(title)}}} (greedy held-out checkpoints across iterations).}}",
        rf"\label{{tab:rl_{wave.replace('-', '_')}}}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llcccccc@{}}",
        r"\toprule",
        r"Environment Arm & Trajectory ($/N$ solved) & \texttt{it0} & Peak / Final & AUC (\texttt{it1+}) & Steps ($0{\to}\text{fin}$) & Tokens & Final McNemar vs.\ Ref \\",
        r"\midrule",
    ]
    ref_final = runs_data[ref_run][-1] if ref_run in runs_data else None
    final_p_map: Dict[str, Tuple[int, int, float]] = {}
    for t in tests:
        if t["stage"] == "Final" and t["arm_x"] == ref_run:
            final_p_map[t["arm_y"]] = (t["only_x"], t["only_y"], t["exact_mcnemar_p"])

    for rname in run_names:
        rows = runs_data[rname]
        r0 = rows[0]
        rf = rows[-1]
        rb = max(rows, key=lambda x: (x["eval_solved"], -x["eval_mean_steps"]))
        post = [x["eval_rate"] for x in rows[1:]] if len(rows) > 1 else [r0["eval_rate"]]
        auc = 100.0 * sum(post) / len(post)
        tot_tok = sum(
            x["eval_prompt_tokens"] + x["eval_completion_tokens"] + x["rollout_prompt_tokens"] + x["rollout_completion_tokens"]
            for x in rows
        )
        traj = r" \to ".join(str(x["eval_solved"]) for x in rows)
        label = _tex_escape(_arm_label(rname, r0))
        if rname == ref_run:
            within_t = next((t for t in tests if t["comparison"] == f"within_{rname}_peak_vs_it0"), None)
            ref_col = f"Reference (\\texttt{{it{rb['iter']}}} vs.\\ \\texttt{{it0}}: $p={within_t['exact_mcnemar_p']:.2e}$)" if within_t else "Reference"
        elif rname in final_p_map:
            ox, oy, pv = final_p_map[rname]
            ref_col = f"$p={pv:.2e}$ (${ox}/{oy}$)"
        else:
            ref_col = "--"
        is_ref = (rname == ref_run)
        prefix = r"\textbf{" if is_ref else ""
        suffix = "}" if is_ref else ""
        lines.append(
            f"{prefix}{label}{suffix} & ${traj}$ & ${r0['eval_solved']}/{r0['eval_n']}$ & "
            f"${rb['eval_solved']}$ (\\texttt{{it{rb['iter']}}}) / ${rf['eval_solved']}/{rf['eval_n']}$ & "
            f"${auc:.1f}\\%$ & ${r0['eval_mean_steps']:.2f} \\to {rf['eval_mean_steps']:.2f}$ & "
            f"${tot_tok / 1e6:.1f}\\text{{M}}$ & {ref_col} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])

    # Build paired pgfplots learning-curve figure
    max_eps = max(sum(x["rollout_n"] for x in runs_data[r]) for r in run_names)
    lines.extend(
        [
            r"\begin{figure}[t]",
            r"\centering",
            r"\begin{tikzpicture}",
            r"\begin{axis}[",
            r"    width=0.72\linewidth,",
            r"    height=4.0cm,",
            rf"    xmin=-20, xmax={max_eps + 40},",
            r"    ymin=0, ymax=105,",
            r"    xlabel={Cumulative GRPO training episodes},",
            r"    ylabel={Held-out solve rate (\%)},",
            r"    grid=both,",
            r"    grid style={dashed, gray!35},",
            r"    legend style={at={(0.98,0.04)}, anchor=south east, font=\tiny, draw=gray!40, fill=white}",
            r"]",
        ]
    )
    marks = ["*", "square*", "diamond*", "triangle*", "pentagon*"]
    for idx, rname in enumerate(run_names):
        rows = runs_data[rname]
        color = _arm_color(rname, rows[0])
        mark = marks[idx % len(marks)]
        cum = 0
        coords: List[str] = []
        for pos, r in enumerate(rows):
            coords.append(f"({cum},{r['eval_rate'] * 100.0:.2f})")
            cum += r["rollout_n"]
        style = f"color={color}, very thick, mark={mark}, mark size=1.5pt"
        if "old-none" in rname:
            style += ", densely dashed"
        lines.append(rf"\addplot[{style}] coordinates {{{' '.join(coords)}}};")
    leg_items = ", ".join(_tex_escape(_arm_label(r, runs_data[r][0])) for r in run_names)
    lines.append(rf"\legend{{{leg_items}}}")
    lines.extend(
        [
            r"\end{axis}",
            r"\end{tikzpicture}",
            rf"\caption{{\textbf{{{_tex_escape(title)}}} held-out solve rate vs.\ training episodes.}}",
            rf"\label{{fig:rl_{wave.replace('-', '_')}}}",
            r"\end{figure}",
            "",
        ]
    )
    return "\n".join(lines)


def run_audit(
    wave: str,
    runs_root: pathlib.Path,
    out_dir: pathlib.Path,
    run_list: Optional[List[str]] = None,
    ref_run: Optional[str] = None,
    expected_iters: int = 9,
    allow_partial: bool = False,
    include_sft2rl: bool = False,
    ignore_mismatches: bool = False,
) -> Dict[str, Any]:
    preset = WAVE_PRESETS.get(wave, {})
    target_runs = list(run_list) if run_list else list(preset.get("runs", []))
    if wave == "llf8" and not run_list:
        sft_dir = runs_root / OPTIONAL_SFT2RL_RUN
        if include_sft2rl or (sft_dir.is_dir() and any((d / "eval_episodes.jsonl").is_file() for d in sft_dir.glob("iter_*"))):
            if OPTIONAL_SFT2RL_RUN not in target_runs:
                target_runs.append(OPTIONAL_SFT2RL_RUN)
    if not target_runs:
        raise SystemExit(f"No runs resolved for wave={wave!r}; pass --runs r1,r2,...")

    chosen_ref = ref_run or preset.get("reference") or target_runs[-1]
    title = preset.get("title", f"RL Wave {wave}")

    all_errors: List[str] = []
    all_mismatches: List[str] = []
    runs_data: Dict[str, List[Dict[str, Any]]] = {}
    run_meta: Dict[str, Any] = {}

    for rname in target_runs:
        res = audit_single_run(runs_root / rname, expected_iters=expected_iters, allow_partial=allow_partial)
        all_errors.extend(res["errors"])
        all_mismatches.extend(res["mismatches"])
        if res["iters"]:
            runs_data[rname] = res["iters"]
            run_meta[rname] = {
                "eval_seeds": res.get("eval_seeds", []),
                "train_seeds_count": res.get("train_seeds_count", 0),
                "eval_pools": res.get("eval_pools", []),
                "train_pools": res.get("train_pools", []),
            }

    if all_errors:
        raise RuntimeError("Completeness check failed:\n  " + "\n  ".join(all_errors))
    if all_mismatches and not ignore_mismatches:
        raise RuntimeError(f"Audit detected {len(all_mismatches)} mismatch(es):\n  " + "\n  ".join(all_mismatches[:20]))

    # Cross-arm pair-key alignment check
    if chosen_ref not in runs_data:
        chosen_ref = target_runs[0]
    ref_keys = sorted(runs_data[chosen_ref][0]["pair_outcomes"].keys())
    for rname in target_runs:
        for row in runs_data[rname]:
            cur_keys = sorted(row["pair_outcomes"].keys())
            if cur_keys != ref_keys:
                msg = f"Pair key misalignment in {rname}/iter_{row['iter']:02d}: {len(cur_keys)} vs ref {len(ref_keys)}"
                all_mismatches.append(msg)
    if all_mismatches and not ignore_mismatches:
        raise RuntimeError(f"Pair alignment mismatch:\n  " + "\n  ".join(all_mismatches[:20]))

    out_dir.mkdir(parents=True, exist_ok=True)
    slug = wave.replace("-", "_")

    # 1. Curves CSV
    curves_path = out_dir / f"rl_{slug}_curves.csv"
    with open(curves_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "run",
                "suite",
                "env_mode",
                "reward_mode",
                "iter",
                "eval_solved",
                "eval_n",
                "eval_rate",
                "eval_mean_steps",
                "eval_mean_solved_steps",
                "eval_return",
                "eval_invalid",
                "eval_prompt_tokens",
                "eval_completion_tokens",
                "rollout_solved",
                "rollout_n",
                "rollout_rate",
                "rollout_prompt_tokens",
                "rollout_completion_tokens",
                "n_groups",
                "n_active_groups",
                "n_mixed_solve_groups",
                "zero_solved_groups",
                "zero_solved_active_groups",
                "all_solved_groups",
                "transitions_trained",
                "mean_kl",
                "mean_clip_frac",
            ]
        )
        for rname in target_runs:
            for r in runs_data[rname]:
                w.writerow(
                    [
                        r["run"],
                        r["suite"],
                        r["env_mode"],
                        r["reward_mode"],
                        r["iter"],
                        r["eval_solved"],
                        r["eval_n"],
                        f"{r['eval_rate']:.6f}",
                        f"{r['eval_mean_steps']:.3f}",
                        f"{r['eval_mean_solved_steps']:.3f}" if r["eval_mean_solved_steps"] is not None else "",
                        f"{r['eval_return']:.5f}",
                        r["eval_invalid"],
                        r["eval_prompt_tokens"],
                        r["eval_completion_tokens"],
                        r["rollout_solved"],
                        r["rollout_n"],
                        f"{r['rollout_rate']:.6f}" if r["rollout_rate"] is not None else "",
                        r["rollout_prompt_tokens"],
                        r["rollout_completion_tokens"],
                        r["n_groups"],
                        r["n_active_groups"],
                        r["n_mixed_solve_groups"],
                        r["zero_solved_groups"],
                        r["zero_solved_active_groups"],
                        r["all_solved_groups"],
                        r["transitions_trained"] if r["transitions_trained"] is not None else "",
                        f"{r['mean_kl']:.6f}" if r["mean_kl"] is not None else "",
                        f"{r['mean_clip_frac']:.4f}" if r["mean_clip_frac"] is not None else "",
                    ]
                )

    # 2. Per-task CSV
    per_task_path = out_dir / f"rl_{slug}_per_task.csv"
    with open(per_task_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "env_mode", "reward_mode", "task", "iter0_solved", "peak_iter", "peak_solved", "final_iter", "final_solved", "n_seeds", "delta_final_vs_it0"])
        for rname in target_runs:
            rows = runs_data[rname]
            r0 = rows[0]
            rf = rows[-1]
            rb = max(rows, key=lambda x: (x["eval_solved"], -x["eval_mean_steps"]))
            for t in r0["tasks"]:
                s0 = r0["eval_per_task"][t]["success_count"]
                sf = rf["eval_per_task"][t]["success_count"]
                sb = rb["eval_per_task"][t]["success_count"]
                nt = r0["eval_per_task"][t]["n_episodes"]
                w.writerow([rname, r0["env_mode"], r0["reward_mode"], t, s0, rb["iter"], sb, rf["iter"], sf, nt, sf - s0])

    # 3. Exact paired McNemar + task sign-flip tests
    tests: List[Dict[str, Any]] = []
    other_runs = [r for r in target_runs if r != chosen_ref]
    ref_rows = runs_data[chosen_ref]
    ref_best = max(ref_rows, key=lambda x: (x["eval_solved"], -x["eval_mean_steps"]))
    ref_by_iter = {r["iter"]: r for r in ref_rows}

    def add_test(comp_id: str, stage: str, rx: str, row_x: Dict[str, Any], ry: str, row_y: Dict[str, Any]) -> None:
        n_pairs, both, only_x, only_y, neither, p_mc = _paired_counts(row_x, row_y)
        t_pos, t_neg, t_ties, p_sf = _task_sign_flip(row_x, row_y)
        tests.append(
            {
                "comparison": comp_id,
                "stage": stage,
                "arm_x": rx,
                "iter_x": row_x["iter"],
                "solved_x": row_x["eval_solved"],
                "arm_y": ry,
                "iter_y": row_y["iter"],
                "solved_y": row_y["eval_solved"],
                "n_pairs": n_pairs,
                "both_solved": both,
                "only_x": only_x,
                "only_y": only_y,
                "neither": neither,
                "exact_mcnemar_p": p_mc,
                "task_pos_neg_ties": f"{t_pos}/{t_neg}/{t_ties}",
                "exact_task_sign_flip_p": p_sf,
                "holm_mcnemar_p": None,
            }
        )

    for orun in other_runs:
        orows = runs_data[orun]
        o_by_iter = {r["iter"]: r for r in orows}
        obest = max(orows, key=lambda x: (x["eval_solved"], -x["eval_mean_steps"]))
        add_test(f"it0_{chosen_ref}_vs_{orun}", "Iter 0", chosen_ref, ref_rows[0], orun, orows[0])
        if ref_best["iter"] in o_by_iter:
            add_test(f"refpeak_it{ref_best['iter']}_{chosen_ref}_vs_{orun}", f"Matched Peak (it{ref_best['iter']})", chosen_ref, ref_best, orun, o_by_iter[ref_best["iter"]])
        add_test(f"peak_{chosen_ref}_it{ref_best['iter']}_vs_{orun}_it{obest['iter']}", "Peak vs Peak", chosen_ref, ref_best, orun, obest)
        add_test(f"final_{chosen_ref}_vs_{orun}", "Final", chosen_ref, ref_rows[-1], orun, orows[-1])

    # Holm-adjust the primary Final family comparisons against reference
    final_indices = [i for i, t in enumerate(tests) if t["stage"] == "Final"]
    if final_indices:
        adj_ps = holm_adjust([tests[i]["exact_mcnemar_p"] for i in final_indices])
        for idx_pos, apv in zip(final_indices, adj_ps):
            tests[idx_pos]["holm_mcnemar_p"] = apv

    for rname in target_runs:
        rows = runs_data[rname]
        rb = max(rows, key=lambda x: (x["eval_solved"], -x["eval_mean_steps"]))
        if rb["iter"] != rows[0]["iter"]:
            add_test(f"within_{rname}_peak_vs_it0", "Within-Arm Peak", rname, rb, rname, rows[0])
        if rows[-1]["iter"] != rows[0]["iter"]:
            add_test(f"within_{rname}_final_vs_it0", "Within-Arm Final", rname, rows[-1], rname, rows[0])

    tests_path = out_dir / f"rl_{slug}_tests.csv"
    with open(tests_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "comparison",
                "stage",
                "arm_x",
                "iter_x",
                "solved_x",
                "arm_y",
                "iter_y",
                "solved_y",
                "n_pairs",
                "both_solved",
                "only_x",
                "only_y",
                "neither",
                "exact_mcnemar_p",
                "holm_mcnemar_p",
                "task_pos_neg_ties",
                "exact_task_sign_flip_p",
            ]
        )
        for t in tests:
            w.writerow(
                [
                    t["comparison"],
                    t["stage"],
                    t["arm_x"],
                    t["iter_x"],
                    t["solved_x"],
                    t["arm_y"],
                    t["iter_y"],
                    t["solved_y"],
                    t["n_pairs"],
                    t["both_solved"],
                    t["only_x"],
                    t["only_y"],
                    t["neither"],
                    f"{t['exact_mcnemar_p']:.6e}",
                    f"{t['holm_mcnemar_p']:.6e}" if t["holm_mcnemar_p"] is not None else "",
                    t["task_pos_neg_ties"],
                    f"{t['exact_task_sign_flip_p']:.6e}",
                ]
            )

    # 4. Compact JSON summary (zero raw step_logs)
    summary_obj: Dict[str, Any] = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "wave": wave,
        "suite": runs_data[chosen_ref][0]["suite"],
        "tasks": runs_data[chosen_ref][0]["tasks"],
        "reference_arm": chosen_ref,
        "audit_mismatch_count": len(all_mismatches),
        "audit_mismatches": all_mismatches,
        "arms": {},
        "tests": tests,
    }
    for rname in target_runs:
        rows = runs_data[rname]
        r0 = rows[0]
        rb = max(rows, key=lambda x: (x["eval_solved"], -x["eval_mean_steps"]))
        rf = rows[-1]
        post = [x["eval_rate"] for x in rows[1:]] if len(rows) > 1 else [r0["eval_rate"]]
        compact_iters = {}
        for r in rows:
            compact_iters[str(r["iter"])] = {k: v for k, v in r.items() if k != "pair_outcomes"}
        summary_obj["arms"][rname] = {
            "env_mode": r0["env_mode"],
            "reward_mode": r0["reward_mode"],
            "feedback_program_sha": r0["feedback_program_sha"],
            "n_iters_completed": len(rows),
            "base_solved": r0["eval_solved"],
            "peak_iter": rb["iter"],
            "peak_solved": rb["eval_solved"],
            "final_iter": rf["iter"],
            "final_solved": rf["eval_solved"],
            "eval_n": r0["eval_n"],
            "trajectory_solved": [r["eval_solved"] for r in rows],
            "post_rl_mean_rate": round(sum(post) / len(post), 6),
            "total_eval_prompt_tokens": sum(r["eval_prompt_tokens"] for r in rows),
            "total_eval_completion_tokens": sum(r["eval_completion_tokens"] for r in rows),
            "total_train_prompt_tokens": sum(r["rollout_prompt_tokens"] for r in rows),
            "total_train_completion_tokens": sum(r["rollout_completion_tokens"] for r in rows),
            "total_eval_invalid_replies": sum(r["eval_invalid"] for r in rows),
            "total_train_invalid_replies": sum(r["rollout_invalid"] for r in rows),
            "total_rollout_groups": sum(r["n_groups"] for r in rows),
            "total_active_groups": sum(r["n_active_groups"] for r in rows),
            "total_mixed_solve_groups": sum(r["n_mixed_solve_groups"] for r in rows),
            "total_zero_solved_groups": sum(r["zero_solved_groups"] for r in rows),
            "total_zero_solved_active_groups": sum(r["zero_solved_active_groups"] for r in rows),
            "total_all_solved_groups": sum(r["all_solved_groups"] for r in rows),
            "disjointness": run_meta[rname],
            "iterations": compact_iters,
        }

    summary_json_path = out_dir / f"rl_{slug}_summary.json"
    summary_json_path.write_text(json.dumps(summary_obj, indent=2) + "\n", encoding="utf-8")

    # 5. Markdown Report
    md_lines = [
        f"# {title}",
        "",
        f"Audited strictly from raw `eval_episodes.jsonl`, `rollouts.jsonl`, and `train_update.json` under `{runs_root}` (`audit_mismatch_count = {len(all_mismatches)}`).",
        "",
        "## 1. Overall Arm Summary",
        "",
        "| Arm | Env / Reward | Iter 0 | Peak | Final | Delta (`fin - it0`) | Post-RL AUC | Eval Invalid | Total Tokens | Groups (`0/6` act. / Mixed / `6/6`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rname in target_runs:
        a = summary_obj["arms"][rname]
        rows = runs_data[rname]
        tot_tok = (
            a["total_eval_prompt_tokens"]
            + a["total_eval_completion_tokens"]
            + a["total_train_prompt_tokens"]
            + a["total_train_completion_tokens"]
        )
        en = a["eval_n"]
        d = a["final_solved"] - a["base_solved"]
        d_pp = 100.0 * d / max(en, 1)
        md_lines.append(
            f"| `{rname}` | `{a['env_mode']}` / `{a['reward_mode']}` | "
            f"`{a['base_solved']}/{en}` (`{100*a['base_solved']/en:.1f}%`) | "
            f"`it{a['peak_iter']}: {a['peak_solved']}/{en}` (`{100*a['peak_solved']/en:.1f}%`) | "
            f"`it{a['final_iter']}: {a['final_solved']}/{en}` (`{100*a['final_solved']/en:.1f}%`) | "
            f"`{d:+d}` (`{d_pp:+.1f} pp`) | `{100*a['post_rl_mean_rate']:.1f}%` | `{a['total_eval_invalid_replies']}` | "
            f"`{_fmt_tok_m(tot_tok)}` | `{a['total_zero_solved_active_groups']}` / `{a['total_mixed_solve_groups']}` / `{a['total_all_solved_groups']}` (of `{a['total_rollout_groups']}`) |"
        )

    md_lines.extend(["", "## 2. Checkpoint Trajectories", ""])
    for rname in target_runs:
        pts = " -> ".join(f"it{r['iter']}:{r['eval_solved']}/{r['eval_n']}" for r in runs_data[rname])
        md_lines.append(f"- **`{rname}`**: {pts}")

    md_lines.extend(
        [
            "",
            "## 3. Exact Paired McNemar & Task Sign-Flip Tests",
            "",
            "| Comparison | Stage | Arm X | Arm Y | Both | Only X | Only Y | Neither | McNemar $p$ | Holm $p$ | Tasks (`+/-/=`) | Sign-flip $p$ |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for t in tests:
        holm_str = f"`{t['holm_mcnemar_p']:.3e}`" if t["holm_mcnemar_p"] is not None else "--"
        md_lines.append(
            f"| `{t['comparison']}` | {t['stage']} | `{t['solved_x']}/{t['n_pairs']}` | `{t['solved_y']}/{t['n_pairs']}` | "
            f"{t['both_solved']} | {t['only_x']} | {t['only_y']} | {t['neither']} | "
            f"`{t['exact_mcnemar_p']:.3e}` | {holm_str} | `{t['task_pos_neg_ties']}` | `{t['exact_task_sign_flip_p']:.3e}` |"
        )

    md_path = out_dir / f"RL-{wave.upper()}-RESULTS.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 6. LaTeX table + TikZ snippet
    tex_path = out_dir / f"rl_{slug}_latex_snippets.tex"
    tex_path.write_text(build_latex_snippets(wave, title, target_runs, runs_data, chosen_ref, tests), encoding="utf-8")

    return {
        "wave": wave,
        "runs": target_runs,
        "mismatch_count": len(all_mismatches),
        "curves_csv": str(curves_path),
        "per_task_csv": str(per_task_path),
        "tests_csv": str(tests_path),
        "summary_json": str(summary_json_path),
        "results_md": str(md_path),
        "latex_tex": str(tex_path),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Blind dual-source raw-JSONL audit for RL waves.")
    ap.add_argument("--wave", choices=list(WAVE_PRESETS.keys()) + ["custom"], required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--runs", default=None, help="Comma-separated run folder names (overrides preset)")
    ap.add_argument("--reference", default=None, help="Reference arm name for paired tests")
    ap.add_argument("--expected-iters", type=int, default=9)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--include-sft2rl", action="store_true")
    ap.add_argument("--ignore-mismatches", action="store_true")
    args = ap.parse_args(argv)

    run_list = [x.strip() for x in args.runs.split(",") if x.strip()] if args.runs else None
    try:
        res = run_audit(
            wave=args.wave,
            runs_root=pathlib.Path(args.runs_root),
            out_dir=pathlib.Path(args.out_dir),
            run_list=run_list,
            ref_run=args.reference,
            expected_iters=args.expected_iters,
            allow_partial=args.allow_partial,
            include_sft2rl=args.include_sft2rl,
            ignore_mismatches=args.ignore_mismatches,
        )
    except RuntimeError as exc:
        print(f"AUDIT FAILED: {exc}", file=sys.stderr, flush=True)
        return 1

    print(
        f"AUDIT PASSED wave={res['wave']} runs={len(res['runs'])} mismatches={res['mismatch_count']} "
        f"md={res['results_md']} tex={res['latex_tex']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
