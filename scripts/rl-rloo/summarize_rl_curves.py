"""Aggregate iterative RL learning curves and exact paired McNemar tests across Old Env vs New Env runs.

Usage:
  python summarize_rl_curves.py --runs-root /u701/x366li/llf/team-learned-feedback/runs_rl
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum 2 * sum_{i=0}^k C(n, i) * 0.5^n in log/direct space
    log_denom = n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        tail += math.exp(log_c - log_denom)
    return min(1.0, 2.0 * tail)


def paired_discordant(
    eval_a: Dict[str, Any],
    eval_b: Dict[str, Any],
) -> Tuple[int, int, int, int, float]:
    """Compare pair_outcomes of A vs B -> (both, only_a, only_b, neither, p_two_sided)."""
    pa = eval_a.get("pair_outcomes") or {}
    pb = eval_b.get("pair_outcomes") or {}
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
    return both, only_a, only_b, neither, exact_mcnemar_p(only_a, only_b)


def load_run_iters(run_dir: pathlib.Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for iter_dir in sorted(run_dir.glob("iter_*")):
        ev_p = iter_dir / "eval_summary.json"
        if not ev_p.exists():
            continue
        try:
            ev = json.loads(ev_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not ev.get("finished_normally"):
            continue
        ro_p = iter_dir / "rollout_summary.json"
        tr_p = iter_dir / "train_update.json"
        ro = json.loads(ro_p.read_text(encoding="utf-8")) if ro_p.exists() else {}
        tr = json.loads(tr_p.read_text(encoding="utf-8")) if tr_p.exists() else {}
        rows.append(
            {
                "run": run_dir.name,
                "iter": int(ev["iter"]),
                "suite": ev.get("suite", ""),
                "env_mode": ev.get("env_mode", ""),
                "eval_n": int(ev["n_episodes"]),
                "eval_solved": int(ev["success_count"]),
                "eval_rate": float(ev["success_rate"]),
                "eval_mean_steps": float(ev["mean_steps"]),
                "eval_return": float(ev["mean_episode_return"]),
                "eval_invalid": int(ev.get("total_invalid_replies", 0)),
                "rollout_n": int(ro.get("n_episodes", 0)),
                "rollout_solved": int(ro.get("success_count", 0)),
                "rollout_rate": float(ro.get("success_rate", 0.0)) if ro else None,
                "active_groups": int(ro.get("n_active_groups", 0)) if ro else None,
                "total_groups": int(ro.get("n_groups", 0)) if ro else None,
                "transitions_trained": int(tr.get("transitions_trained", 0)) if tr else None,
                "mean_kl": float(tr.get("mean_kl", 0.0)) if tr else None,
                "mean_clip_frac": float(tr.get("mean_clip_frac", 0.0)) if tr else None,
                "eval_raw": ev,
            }
        )
    rows.sort(key=lambda r: r["iter"])
    return rows


def summarize_runs(runs_root: pathlib.Path, out_dir: Optional[pathlib.Path] = None) -> Dict[str, Any]:
    out_dir = (out_dir or runs_root).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_runs: Dict[str, List[Dict[str, Any]]] = {}
    for d in sorted(runs_root.iterdir()):
        if d.is_dir() and list(d.glob("iter_*")):
            iters = load_run_iters(d)
            if iters:
                all_runs[d.name] = iters

    curves_csv = out_dir / "rl_curves.csv"
    with open(curves_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "run",
                "suite",
                "env_mode",
                "iter",
                "eval_solved",
                "eval_n",
                "eval_rate",
                "eval_mean_steps",
                "eval_return",
                "eval_invalid",
                "rollout_solved",
                "rollout_n",
                "rollout_rate",
                "active_groups",
                "total_groups",
                "transitions_trained",
                "mean_kl",
                "mean_clip_frac",
            ]
        )
        for run_name, rows in all_runs.items():
            for r in rows:
                w.writerow(
                    [
                        r["run"],
                        r["suite"],
                        r["env_mode"],
                        r["iter"],
                        r["eval_solved"],
                        r["eval_n"],
                        f"{r['eval_rate']:.4f}",
                        f"{r['eval_mean_steps']:.2f}",
                        f"{r['eval_return']:.4f}",
                        r["eval_invalid"],
                        r["rollout_solved"],
                        r["rollout_n"],
                        f"{r['rollout_rate']:.4f}" if r["rollout_rate"] is not None else "",
                        r["active_groups"] if r["active_groups"] is not None else "",
                        r["total_groups"] if r["total_groups"] is not None else "",
                        r["transitions_trained"] if r["transitions_trained"] is not None else "",
                        f"{r['mean_kl']:.6f}" if r["mean_kl"] is not None else "",
                        f"{r['mean_clip_frac']:.4f}" if r["mean_clip_frac"] is not None else "",
                    ]
                )

    per_task_csv = out_dir / "rl_per_task.csv"
    with open(per_task_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "env_mode", "task", "iter0_solved", "best_solved", "final_solved", "n_seeds", "delta_final"])
        for run_name, rows in all_runs.items():
            r0 = rows[0]["eval_raw"]
            rf = rows[-1]["eval_raw"]
            tasks = r0.get("tasks") or sorted((r0.get("per_task") or {}).keys())
            for t in tasks:
                s0 = int(r0["per_task"][t]["success_count"])
                sf = int(rf["per_task"][t]["success_count"])
                n_t = int(r0["per_task"][t]["n_episodes"])
                sb = max(int(r["eval_raw"]["per_task"][t]["success_count"]) for r in rows if t in r["eval_raw"].get("per_task", {}))
                w.writerow([run_name, rows[0]["env_mode"], t, s0, sb, sf, n_t, sf - s0])

    md_lines = [
        "# RL Learning-Curve Summary (Old Env vs New Env)",
        "",
        "## 1. Run Overview",
        "",
        "| Run | Suite | Env Mode | Iters Done | Iter 0 (Base) | Best Iter | Final Iter | Delta (Final - Iter 0) | Post-RL Mean Rate (AUC) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for run_name, rows in all_runs.items():
        r0 = rows[0]
        rf = rows[-1]
        rb = max(rows, key=lambda x: (x["eval_solved"], -x["eval_mean_steps"]))
        post = [x["eval_rate"] for x in rows[1:]] if len(rows) > 1 else [r0["eval_rate"]]
        auc = sum(post) / len(post)
        delta = rf["eval_solved"] - r0["eval_solved"]
        md_lines.append(
            f"| `{run_name}` | `{r0['suite']}` | `{r0['env_mode']}` | {rf['iter']} | "
            f"{r0['eval_solved']}/{r0['eval_n']} ({r0['eval_rate']*100:.1f}%) | "
            f"iter {rb['iter']}: {rb['eval_solved']}/{rb['eval_n']} ({rb['eval_rate']*100:.1f}%) | "
            f"{rf['eval_solved']}/{rf['eval_n']} ({rf['eval_rate']*100:.1f}%) | "
            f"{delta:+d} ({(rf['eval_rate']-r0['eval_rate'])*100:+.1f} pp) | {auc*100:.1f}% |"
        )

    md_lines.extend(["", "## 2. Iteration-by-Iteration Evaluation Curve", ""])
    for run_name, rows in all_runs.items():
        pts = " -> ".join(f"it{r['iter']}:{r['eval_solved']}/{r['eval_n']}" for r in rows)
        md_lines.append(f"- **`{run_name}` (`{rows[0]['env_mode']}`)**: {pts}")

    # Automatic paired comparisons between any New Env (`facts`) and Old Env (`none`/`hn`) sharing suite & eval_n
    facts_runs = [k for k, v in all_runs.items() if v[0]["env_mode"] == "facts"]
    old_runs = [k for k, v in all_runs.items() if v[0]["env_mode"] in ("none", "hn")]
    paired_summaries: List[Dict[str, Any]] = []
    if facts_runs and old_runs:
        md_lines.extend(
            [
                "",
                "## 3. Exact Paired McNemar Tests (New Env vs Old Env on Identical Held-Out Layouts)",
                "",
                "| Comparison | Stage | New Solved | Old Solved | Both | Only New | Only Old | Neither | Exact McNemar p |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for fn in facts_runs:
            for on in old_runs:
                f_rows = all_runs[fn]
                o_rows = all_runs[on]
                if f_rows[0]["suite"] != o_rows[0]["suite"] or f_rows[0]["eval_n"] != o_rows[0]["eval_n"]:
                    continue
                for label, fr, orow in [
                    ("Iter 0 (Before RL)", f_rows[0], o_rows[0]),
                    (f"Final (it{f_rows[-1]['iter']} vs it{o_rows[-1]['iter']})", f_rows[-1], o_rows[-1]),
                ]:
                    both, only_f, only_o, neither, pval = paired_discordant(fr["eval_raw"], orow["eval_raw"])
                    md_lines.append(
                        f"| `{fn}` vs `{on}` | {label} | {fr['eval_solved']}/{fr['eval_n']} | "
                        f"{orow['eval_solved']}/{orow['eval_n']} | {both} | {only_f} | {only_o} | {neither} | {pval:.3e} |"
                    )
                    paired_summaries.append(
                        {
                            "new_run": fn,
                            "old_run": on,
                            "stage": label,
                            "new_solved": fr["eval_solved"],
                            "old_solved": orow["eval_solved"],
                            "n": fr["eval_n"],
                            "both": both,
                            "only_new": only_f,
                            "only_old": only_o,
                            "neither": neither,
                            "mcnemar_p": pval,
                        }
                    )

    md_path = out_dir / "RL-SUMMARY.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return {"runs": list(all_runs.keys()), "curves_csv": str(curves_csv), "md": str(md_path), "paired": paired_summaries}


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Summarize iterative RL Old-Env vs New-Env runs.")
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)

    res = summarize_runs(
        runs_root=pathlib.Path(args.runs_root),
        out_dir=pathlib.Path(args.out_dir) if args.out_dir else None,
    )
    print(f"Summarized {len(res['runs'])} runs -> {res['md']}", flush=True)


if __name__ == "__main__":
    main()
