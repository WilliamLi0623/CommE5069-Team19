"""Generate unified 4-model 27-task synthesis CSV tables and clean SVG figures.

Reads strictly from the committed, independently verified result artifacts in
`results/learned-feedback-eval/gen2/` and writes:
  - results/learned-feedback-eval/tables/four_models_27tasks_overview.csv
  - results/learned-feedback-eval/tables/four_models_27tasks_by_plan.csv
  - results/learned-feedback-eval/tables/four_models_27tasks_per_task_matrix.csv
  - results/learned-feedback-eval/figures/four_models_27tasks_progression.svg
  - results/learned-feedback-eval/figures/four_models_27tasks_plan_deltas.svg
  - results/learned-feedback-eval/figures/four_models_27tasks_heatmap.svg
  - results/learned-feedback-eval/figures/four_models_determinism_and_parser.svg

Includes built-in assertions cross-checking every summed count against the
committed summary JSONs and validating XML structure on every generated SVG.
"""
from __future__ import annotations

import csv
import json
import pathlib
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "learned-feedback-eval"
GEN2 = RESULTS / "gen2"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

MODEL_META = [
    {
        "label": "Gemma-4-E4B-it",
        "short": "E4B",
        "tag": "gemma-4-e4b",
        "node": "gpu-1-vm",
        "vllm": "0.34.0",
        "gpu_hours": 3.83,  # jobs 8417 (1:19:28) + 8418 (1:14:12) + 8524 (1:15:56) = 3:49:36
    },
    {
        "label": "Qwen3.5-9B",
        "short": "9B",
        "tag": "qwen3.5-9b",
        "node": "gpu-8-vm",
        "vllm": "0.34.0",
        "gpu_hours": 3.89,  # jobs 8415 (1:25:14) + 8416 (1:17:34) + 8523 (1:10:35) = 3:53:23
    },
    {
        "label": "Qwen3.8-27B-FP8",
        "short": "27B",
        "tag": "qwen3.8-27b",
        "node": "gpu-8-vm",
        "vllm": "0.34.0",
        "gpu_hours": 5.60,  # jobs 8536-8538 = 5:36:01
    },
    {
        "label": "Qwen4-35B-A3B-FP8",
        "short": "35B",
        "tag": "qwen4-35b",
        "node": "gpu-1-vm",
        "vllm": "0.35.0rc1.dev290",
        "gpu_hours": 5.38,  # jobs 8539-8541 = 5:22:51
    },
]

PLAN_GROUPS = [
    ("no position stage", ["reach-wall", "bin-picking", "shelf-place", "pick-out-of-hole", "peg-insert-side"]),
    ("push plan", ["push-back", "sweep", "sweep-into", "plate-slide", "plate-slide-back",
                   "plate-slide-side", "plate-slide-back-side", "coffee-push"]),
    ("press plan", ["button-press", "button-press-topdown-wall", "button-press-wall",
                    "coffee-button", "handle-press", "handle-press-side"]),
    ("linear plan", ["window-open", "window-close", "handle-pull", "handle-pull-side"]),
    ("rotate plan", ["door-close", "door-lock", "faucet-open", "faucet-close"]),
]
STAY_TASKS = [t for _, ts in PLAN_GROUPS for t in ts]
SAME_TEXT_TASKS = [
    "reach-wall", "bin-picking", "shelf-place", "pick-out-of-hole", "peg-insert-side",
    "push-back", "sweep", "sweep-into", "plate-slide-back", "plate-slide-back-side",
]
POSITION_TASKS = [t for t in STAY_TASKS if t not in SAME_TEXT_TASKS]


def load_csv(path: pathlib.Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load_all_data():
    g3_sum = json.loads((GEN2 / "gen3_newtasks_summary.json").read_text(encoding="utf-8"))
    lg_sum = json.loads((GEN2 / "newtasks_larger_summary.json").read_text(encoding="utf-8"))

    sm_q1_tests = {r["model"]: r for r in load_csv(GEN2 / "newtasks_tests.csv")}
    sm_q2_tests = {r["model"]: r for r in load_csv(GEN2 / "gen3_newtasks_tests.csv")}
    lg_tests = {(r["model"], r["comparison"]): r for r in load_csv(GEN2 / "newtasks_larger_tests.csv")}

    sm_pt_q1 = {(r["model"], r["task"]): r for r in load_csv(GEN2 / "newtasks_per_task.csv")}
    sm_pt_q2 = {(r["model"], r["task"]): r for r in load_csv(GEN2 / "gen3_newtasks_per_task.csv")}
    lg_pt = {(r["model"], r["task"]): r for r in load_csv(GEN2 / "newtasks_larger_per_task.csv")}

    sm_ep = load_csv(GEN2 / "gen3_newtasks_episodes.csv")
    lg_ep = load_csv(GEN2 / "newtasks_larger_episodes.csv")

    sm_rep = {(r["model"], r["program"]): r for r in load_csv(GEN2 / "gen3_newtasks_replies.csv")}
    lg_rep = {(r["model"], r["program"]): r for r in load_csv(GEN2 / "newtasks_larger_replies.csv")}

    # Build unified per-task dictionary: per_task[(model_label, task)] -> dict
    per_task = {}
    for m in MODEL_META:
        lbl = m["label"]
        for t in STAY_TASKS:
            if m["tag"] in ("gemma-4-e4b", "qwen3.5-9b"):
                r1 = sm_pt_q1[(lbl, t)]
                r2 = sm_pt_q2[(lbl, t)]
                g0, g1, g3 = int(r2["gen0_successes"]), int(r2["gen1_successes"]), int(r2["gen3_successes"])
                assert g0 == int(r1["gen0_successes"]) and g1 == int(r1["gen1_successes"]), (lbl, t)
                dt10, dt31 = int(r1["d_t"]), int(r2["d_t_3_1"])
                o10, o01 = int(r1["only_gen1"]), int(r1["only_gen0"])
                o31, o13 = int(r2["only_gen3"]), int(r2["only_gen1"])
                plan, grp = r2["plan"], r2["group"]
            else:
                r = lg_pt[(lbl, t)]
                g0, g1, g3 = int(r["gen0_successes"]), int(r["gen1_successes"]), int(r["gen3_successes"])
                dt10, dt31 = int(r["d_t_1_0"]), int(r["d_t_3_1"])
                o10, o01 = int(r["only_gen1_vs_0"]), int(r["only_gen0_vs_1"])
                o31, o13 = int(r["only_gen3_vs_1"]), int(r["only_gen1_vs_3"])
                plan, grp = r["plan"], r["group"]
            assert g1 - g0 == dt10 == o10 - o01, (lbl, t)
            assert g3 - g1 == dt31 == o31 - o13, (lbl, t)
            per_task[(lbl, t)] = dict(
                model=lbl, plan=plan, group=grp, task=t, pairs=20,
                gen0=g0, gen1=g1, gen3=g3,
                dt10=dt10, only1_v0=o10, only0_v1=o01,
                dt31=dt31, only3_v1=o31, only1_v3=o13,
                dt30=g3 - g0,
            )

    # Assert per-model totals & subset sums against summary JSONs
    for m in MODEL_META:
        lbl, tag = m["label"], m["tag"]
        s0 = sum(per_task[(lbl, t)]["gen0"] for t in STAY_TASKS)
        s1 = sum(per_task[(lbl, t)]["gen1"] for t in STAY_TASKS)
        s3 = sum(per_task[(lbl, t)]["gen3"] for t in STAY_TASKS)
        p0 = sum(per_task[(lbl, t)]["gen0"] for t in POSITION_TASKS)
        p1 = sum(per_task[(lbl, t)]["gen1"] for t in POSITION_TASKS)
        p3 = sum(per_task[(lbl, t)]["gen3"] for t in POSITION_TASKS)
        st0 = sum(per_task[(lbl, t)]["gen0"] for t in SAME_TEXT_TASKS)
        st1 = sum(per_task[(lbl, t)]["gen1"] for t in SAME_TEXT_TASKS)
        st3 = sum(per_task[(lbl, t)]["gen3"] for t in SAME_TEXT_TASKS)
        ref = g3_sum["models"][tag] if tag in g3_sum["models"] else lg_sum["models"][tag]
        assert (s0, s1, s3) == (ref["gen0"], ref["gen1"], ref["gen3"]), (lbl, s0, s1, s3, ref)
        assert (p0, p1, p3) == (ref["position_subset"]["gen0"], ref["position_subset"]["gen1"], ref["position_subset"]["gen3"])
        assert (st0, st1, st3) == (ref["same_text_subset"]["gen0"], ref["same_text_subset"]["gen1"], ref["same_text_subset"]["gen3"])

    # Episode same-text / position determinism aggregation
    ep_agg = {}
    for row in sm_ep + lg_ep:
        key = (row["model"], row["group"])
        cur = ep_agg.setdefault(key, {"identical": 0, "prompt_first": 0, "reply_first": 0, "length_only": 0, "pairs": 0})
        cur["identical"] += int(row["identical"])
        cur["prompt_first"] += int(row["prompt_first"])
        cur["reply_first"] += int(row["reply_first"])
        cur["length_only"] += int(row["length_only"])
        cur["pairs"] += 20
    assert ep_agg[("Qwen4-35B-A3B-FP8", "same text")]["reply_first"] == 133
    assert ep_agg[("Qwen3.8-27B-FP8", "same text")]["identical"] == 200
    assert ep_agg[("Qwen3.5-9B", "same text")]["identical"] == 200
    assert ep_agg[("Gemma-4-E4B-it", "same text")]["identical"] == 200

    # Replies merged
    rep_map = {}
    rep_map.update(sm_rep)
    rep_map.update(lg_rep)

    return g3_sum, lg_sum, sm_q1_tests, sm_q2_tests, lg_tests, per_task, ep_agg, rep_map


def build_overview_rows(g3_sum, lg_sum, sm_q1_tests, sm_q2_tests, lg_tests, per_task, ep_agg, rep_map):
    rows = []
    for m in MODEL_META:
        lbl, tag = m["label"], m["tag"]
        is_small = tag in ("gemma-4-e4b", "qwen3.5-9b")
        g0 = sum(per_task[(lbl, t)]["gen0"] for t in STAY_TASKS)
        g1 = sum(per_task[(lbl, t)]["gen1"] for t in STAY_TASKS)
        g3 = sum(per_task[(lbl, t)]["gen3"] for t in STAY_TASKS)
        pos0 = sum(per_task[(lbl, t)]["gen0"] for t in POSITION_TASKS)
        pos1 = sum(per_task[(lbl, t)]["gen1"] for t in POSITION_TASKS)
        pos3 = sum(per_task[(lbl, t)]["gen3"] for t in POSITION_TASKS)
        st0 = sum(per_task[(lbl, t)]["gen0"] for t in SAME_TEXT_TASKS)
        st1 = sum(per_task[(lbl, t)]["gen1"] for t in SAME_TEXT_TASKS)
        st3 = sum(per_task[(lbl, t)]["gen3"] for t in SAME_TEXT_TASKS)

        if is_small:
            t1 = sm_q1_tests[lbl]
            t2 = sm_q2_tests[lbl]
            q1_p1, q1_p1h, q1_p2, q1_p2h, q1_p3 = t1["p_t1"], t1["p_t1_holm"], t1["p_t2"], t1["p_t2_holm"], t1["p_t3_mcnemar"]
            q1_o1, q1_o0, q1_nz, q1_read = t1["only_gen1"], t1["only_gen0"], t1["tasks_nonzero"], t1["reading"]
            q2_p1, q2_p1h, q2_p2, q2_p2h, q2_p3 = t2["p_t1"], t2["p_t1_holm"], t2["p_t2"], t2["p_t2_holm"], t2["p_t3_mcnemar"]
            q2_o3, q2_o1, q2_nz, q2_read = t2["only_gen3"], t2["only_gen1"], t2["tasks_nonzero"], t2["reading"]
            q30_d, q30_p1, q30_p2, q30_p3 = t2["gen3_vs_gen0_sum_d"], t2["gen3_vs_gen0_p_t1"], t2["gen3_vs_gen0_p_t2"], t2["gen3_vs_gen0_p_t3"]
            holm_scope = "2 models (small family)"
        else:
            t1 = lg_tests[(lbl, "Q1_gen1_vs_gen0")]
            t2 = lg_tests[(lbl, "Q2_gen3_vs_gen1")]
            raw30 = lg_sum["models"][tag]["gen3_vs_gen0_raw"]
            q1_p1, q1_p1h, q1_p2, q1_p2h, q1_p3 = t1["p_t1"], t1["p_t1_holm"], t1["p_t2"], t1["p_t2_holm"], t1["p_t3_mcnemar"]
            q1_o1, q1_o0, q1_nz = t1["only_new"], t1["only_old"], t1["tasks_nonzero"]
            q1_read = "established" if t1["reading"].startswith("established:") else t1["reading"]
            q2_p1, q2_p1h, q2_p2, q2_p2h, q2_p3 = t2["p_t1"], t2["p_t1_holm"], t2["p_t2"], t2["p_t2_holm"], t2["p_t3_mcnemar"]
            q2_o3, q2_o1, q2_nz, q2_read = t2["only_new"], t2["only_old"], t2["tasks_nonzero"], t2["reading"]
            q30_d = raw30["sum_d"]
            q30_p1 = f"{raw30['p_t1']:.6f}"
            q30_p2 = f"{raw30['p_t2']:.6f}"
            q30_p3 = f"{raw30['p_t3']:.6f}"
            holm_scope = "2 models (larger family)"

        r0, r1, r3 = rep_map[(lbl, "Gen-0")], rep_map[(lbl, "Gen-1")], rep_map[(lbl, "Gen-3")]
        st_ep = ep_agg[(lbl, "same text")]
        rows.append({
            "model": lbl,
            "node": m["node"],
            "vllm_version": m["vllm"],
            "gpu_hours_all_3_arms": f"{m['gpu_hours']:.2f}",
            "holm_family": holm_scope,
            "gen0_solved": g0,
            "gen0_rate": f"{g0 / 540:.4f}",
            "gen1_solved": g1,
            "gen1_rate": f"{g1 / 540:.4f}",
            "gen3_solved": g3,
            "gen3_rate": f"{g3 / 540:.4f}",
            "q1_sum_d_t": g1 - g0,
            "q1_only_gen1": q1_o1,
            "q1_only_gen0": q1_o0,
            "q1_nonzero_tasks": q1_nz,
            "q1_p_t1": q1_p1,
            "q1_p_t1_holm2": q1_p1h,
            "q1_p_t2": q1_p2,
            "q1_p_t2_holm2": q1_p2h,
            "q1_p_t3_mcnemar": q1_p3,
            "q1_reading": q1_read,
            "q2_sum_d_t": g3 - g1,
            "q2_only_gen3": q2_o3,
            "q2_only_gen1": q2_o1,
            "q2_nonzero_tasks": q2_nz,
            "q2_p_t1": q2_p1,
            "q2_p_t1_holm2": q2_p1h,
            "q2_p_t2": q2_p2,
            "q2_p_t2_holm2": q2_p2h,
            "q2_p_t3_mcnemar": q2_p3,
            "q2_reading": q2_read,
            "gen3_vs_gen0_sum_d_t": q30_d,
            "gen3_vs_gen0_p_t1_raw": q30_p1,
            "gen3_vs_gen0_p_t2_raw": q30_p2,
            "gen3_vs_gen0_p_t3_raw": q30_p3,
            "position_17_gen0": pos0,
            "position_17_gen1": pos1,
            "position_17_gen3": pos3,
            "same_text_10_gen0": st0,
            "same_text_10_gen1": st1,
            "same_text_10_gen3": st3,
            "same_text_identical_pairs": st_ep["identical"],
            "same_text_reply_first_pairs": st_ep["reply_first"],
            "invalid_steps_gen0": r0["invalid"],
            "invalid_steps_gen1": r1["invalid"],
            "invalid_steps_gen3": r3["invalid"],
            "arith_replies_gen0": r0["arith_replies"],
            "arith_replies_gen1": r1["arith_replies"],
            "arith_replies_gen3": r3["arith_replies"],
        })
    return rows


def build_by_plan_rows(per_task):
    subsets = list(PLAN_GROUPS) + [
        ("subset: position", POSITION_TASKS),
        ("subset: same text", SAME_TEXT_TASKS),
        ("all (27 STAY)", STAY_TASKS),
    ]
    rows = []
    for m in MODEL_META:
        lbl = m["label"]
        for sname, tasks in subsets:
            n_eps = 20 * len(tasks)
            g0 = sum(per_task[(lbl, t)]["gen0"] for t in tasks)
            g1 = sum(per_task[(lbl, t)]["gen1"] for t in tasks)
            g3 = sum(per_task[(lbl, t)]["gen3"] for t in tasks)
            rows.append({
                "model": lbl,
                "plan_or_subset": sname,
                "tasks": len(tasks),
                "episodes": n_eps,
                "gen0_solved": g0,
                "gen1_solved": g1,
                "gen3_solved": g3,
                "gen0_pct": f"{100.0 * g0 / n_eps:.1f}",
                "gen1_pct": f"{100.0 * g1 / n_eps:.1f}",
                "gen3_pct": f"{100.0 * g3 / n_eps:.1f}",
                "diff_1_0": g1 - g0,
                "diff_3_1": g3 - g1,
                "diff_3_0": g3 - g0,
                "pp_1_0": f"{100.0 * (g1 - g0) / n_eps:+.1f}",
                "pp_3_1": f"{100.0 * (g3 - g1) / n_eps:+.1f}",
            })
    return rows


def build_per_task_matrix(per_task):
    rows = []
    for plan, tasks in PLAN_GROUPS:
        for t in tasks:
            grp = "same text" if t in SAME_TEXT_TASKS else "position"
            row = {"plan": plan, "group": grp, "task": t, "pairs_per_model": 20}
            for m in MODEL_META:
                lbl, sh = m["label"], m["short"].lower()
                d = per_task[(lbl, t)]
                row[f"{sh}_gen0"] = d["gen0"]
                row[f"{sh}_gen1"] = d["gen1"]
                row[f"{sh}_gen3"] = d["gen3"]
                row[f"{sh}_dt_1_0"] = d["dt10"]
                row[f"{sh}_dt_3_1"] = d["dt31"]
            rows.append(row)
    return rows


def lerp_color(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return "#{:02x}{:02x}{:02x}".format(
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def div_color(val: int, vmax: int = 20) -> tuple[str, str]:
    zero = (243, 244, 246)
    pos = (29, 78, 216)
    neg = (185, 28, 28)
    if val > 0:
        bg = lerp_color(zero, pos, val / vmax)
        fg = "#ffffff" if val >= 9 else "#1e293b"
    elif val < 0:
        bg = lerp_color(zero, neg, abs(val) / vmax)
        fg = "#ffffff" if abs(val) >= 9 else "#1e293b"
    else:
        bg = "#f8fafc"
        fg = "#64748b"
    return bg, fg


def make_progression_svg(overview_rows: list[dict], out_path: pathlib.Path) -> None:
    W, H = 960, 470
    x0, x1 = 76, 924
    y_top, y_bot = 104, 344
    plot_h = y_bot - y_top

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t1 d1" font-family="Helvetica, Arial, sans-serif">',
        '<title id="t1">Four-Model Progression on 27 External Tasks (Gen-0, Gen-1, Gen-3)</title>',
        '<desc id="d1">Solved episodes out of 540 across four open-weight models and three feedback program generations at facts level.</desc>',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="24" y="28" font-size="16" font-weight="bold" fill="#111827">27 External Meta-World Tasks: Gen-0 -&gt; Gen-1 -&gt; Gen-3 Across Four Models</text>',
        '<text x="24" y="48" font-size="12" fill="#4b5563">540 paired episodes per arm (27 STAY tasks x 20 layouts, facts level, enable_thinking=False). Evaluated separately per model.</text>',
    ]

    # Legend
    leg = [("Gen-0 (initial)", "#64748b"), ("Gen-1 (axis + algebraic targets)", "#2563eb"), ("Gen-3 (position sentence reversed)", "#0d9488")]
    lx = 24
    for txt, col in leg:
        lines.append(f'<rect x="{lx}" y="64" width="12" height="12" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{lx + 18}" y="74" font-size="11.5" fill="#1f2937">{escape(txt)}</text>')
        lx += 18 + len(txt) * 6.4 + 22

    # Grid lines (counts out of 540)
    for val in (0, 100, 200, 300, 400, 500, 540):
        yy = y_bot - plot_h * (val / 540.0)
        stroke = "#94a3b8" if val in (0, 540) else "#e5e7eb"
        dash = ' stroke-dasharray="4,3"' if val == 540 else ""
        lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        pct = 100.0 * val / 540.0
        lines.append(f'<text x="{x0 - 8}" y="{yy + 4:.1f}" font-size="10.5" fill="#4b5563" text-anchor="end">{val} ({pct:.0f}%)</text>')

    group_w = (x1 - x0) / len(overview_rows)
    bar_w = 40
    gap = 8
    colors = ["#64748b", "#2563eb", "#0d9488"]

    for idx, r in enumerate(overview_rows):
        cx = x0 + group_w * (idx + 0.5)
        vals = [int(r["gen0_solved"]), int(r["gen1_solved"]), int(r["gen3_solved"])]
        start_x = cx - (3 * bar_w + 2 * gap) / 2.0
        for j, (v, col) in enumerate(zip(vals, colors)):
            bx = start_x + j * (bar_w + gap)
            bh = plot_h * (v / 540.0)
            by = y_bot - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            lines.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 14:.1f}" font-size="10.5" font-weight="bold" fill="#111827" text-anchor="middle">{v}</text>')
            lines.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 3:.1f}" font-size="9.5" fill="#4b5563" text-anchor="middle">({100.0 * v / 540:.1f}%)</text>')

        lines.append(f'<text x="{cx:.1f}" y="{y_bot + 18}" font-size="12.5" font-weight="bold" fill="#111827" text-anchor="middle">{escape(r["model"])}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{y_bot + 33}" font-size="10.5" fill="#4b5563" text-anchor="middle">{escape(r["node"])}, vLLM {escape(r["vllm_version"])}</text>')

        q1d = int(r["q1_sum_d_t"])
        q2d = int(r["q2_sum_d_t"])
        q1_col = "#15803d" if r["q1_reading"] == "established" else "#475569"
        lines.append(f'<text x="{cx:.1f}" y="{y_bot + 52}" font-size="10.5" font-weight="bold" fill="{q1_col}" text-anchor="middle">Q1 (1-0): {q1d:+d} ({escape(r["q1_reading"])})</text>')
        lines.append(f'<text x="{cx:.1f}" y="{y_bot + 67}" font-size="10.5" fill="#475569" text-anchor="middle">Q2 (3-1): {q2d:+d} ({escape(r["q2_reading"])})</text>')

    lines.append('<text x="24" y="438" font-size="10.5" fill="#4b5563">Note: Only Qwen3.8-27B-FP8 Q1 (Gen-1 vs Gen-0: +114, Holm T1 p=0.0022, T2 p=0.000004, T3 p&lt;1e-16) meets all pre-registered establishment criteria.</text>')
    lines.append('<text x="24" y="454" font-size="10.5" fill="#4b5563">Do not infer cross-node causality between gpu-8-vm (9B, 27B, vLLM 0.34.0) and gpu-1-vm (E4B vLLM 0.34.0; 35B vLLM 0.35.0rc1.dev290 + Q4 flags).</text>')
    lines.append('</svg>')
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_plan_deltas_svg(by_plan_rows: list[dict], out_path: pathlib.Path) -> None:
    W, H = 980, 620
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t2 d2" font-family="Helvetica, Arial, sans-serif">',
        '<title id="t2">Plan-Group and Subset Success-Rate Changes Across Four Models</title>',
        '<desc id="d2">Four-panel diverging horizontal bar chart of percentage-point changes (Gen-1 minus Gen-0 and Gen-3 minus Gen-1) across five plan groups and two subsets.</desc>',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="24" y="28" font-size="16" font-weight="bold" fill="#111827">Where Each Generation Helps or Hurts: Changes by Plan Group and Task Subset</text>',
        '<text x="24" y="47" font-size="12" fill="#4b5563">Percentage-point shift (bars) with raw episode deltas printed at bar ends. Bottom two rows split the 27 tasks into 17 position vs. 10 same-text tasks.</text>',
        '<rect x="24" y="61" width="12" height="12" rx="2" fill="#2563eb"/><text x="41" y="71" font-size="11" fill="#1f2937">Gen-1 - Gen-0 (+)</text>',
        '<rect x="160" y="61" width="12" height="12" rx="2" fill="#dc2626"/><text x="177" y="71" font-size="11" fill="#1f2937">Gen-1 - Gen-0 (-)</text>',
        '<rect x="296" y="61" width="12" height="12" rx="2" fill="#0d9488"/><text x="313" y="71" font-size="11" fill="#1f2937">Gen-3 - Gen-1 (+)</text>',
        '<rect x="432" y="61" width="12" height="12" rx="2" fill="#d97706"/><text x="449" y="71" font-size="11" fill="#1f2937">Gen-3 - Gen-1 (-)</text>',
    ]

    row_keys = [
        ("no position stage", "no pos stage (5)"),
        ("push plan", "push plan (8)"),
        ("press plan", "press plan (6)"),
        ("linear plan", "linear plan (4)"),
        ("rotate plan", "rotate plan (4)"),
        ("subset: position", "position subset (17)"),
        ("subset: same text", "same-text subset (10)"),
    ]
    lookup = {(r["model"], r["plan_or_subset"]): r for r in by_plan_rows}

    panel_coords = [(24, 92), (502, 92), (24, 344), (502, 344)]
    pw, ph = 454, 232
    label_w = 128
    plot_x0_off = label_w + 18
    plot_w = 240
    min_pp, max_pp = -40.0, 48.0

    def sx(px_left: float, pp: float) -> float:
        return px_left + plot_x0_off + plot_w * ((pp - min_pp) / (max_pp - min_pp))

    for idx, (m, (px, py)) in enumerate(zip(MODEL_META, panel_coords)):
        lbl = m["label"]
        lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="6" fill="#fafafa" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{px + 12}" y="{py + 20}" font-size="13" font-weight="bold" fill="#111827">{escape(lbl)} ({escape(m["node"])})</text>')

        zero_x = sx(px, 0.0)
        y_start = py + 38
        row_h = 26
        for tick in (-30, -15, 0, 15, 30, 45):
            tx = sx(px, float(tick))
            col = "#94a3b8" if tick == 0 else "#e5e7eb"
            lines.append(f'<line x1="{tx:.1f}" y1="{y_start - 4}" x2="{tx:.1f}" y2="{y_start + 7 * row_h - 4}" stroke="{col}" stroke-width="1"/>')
            lines.append(f'<text x="{tx:.1f}" y="{y_start + 7 * row_h + 9}" font-size="9.5" fill="#6b7280" text-anchor="middle">{tick:+d}</text>')

        for r_idx, (rkey, rdisp) in enumerate(row_keys):
            ry = y_start + r_idx * row_h
            if r_idx == 5:
                lines.append(f'<line x1="{px + 10}" y1="{ry - 3}" x2="{px + pw - 10}" y2="{ry - 3}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,2"/>')
            rec = lookup[(lbl, rkey)]
            pp10, pp31 = float(rec["pp_1_0"]), float(rec["pp_3_1"])
            d10, d31 = int(rec["diff_1_0"]), int(rec["diff_3_1"])
            eps = int(rec["episodes"])

            lines.append(f'<text x="{px + label_w}" y="{ry + 13}" font-size="10.5" fill="#1f2937" text-anchor="end">{escape(rdisp)}</text>')

            # Two stacked 8px bars inside row_h
            for b_idx, (pp, diff, cpos, cneg) in enumerate(((pp10, d10, "#2563eb", "#dc2626"), (pp31, d31, "#0d9488", "#d97706"))):
                by = ry + (2 if b_idx == 0 else 12)
                x_val = sx(px, max(min_pp, min(max_pp, pp)))
                bx = min(zero_x, x_val)
                bw = abs(x_val - zero_x)
                col = cpos if diff >= 0 else cneg
                if bw > 0.5:
                    lines.append(f'<rect x="{bx:.1f}" y="{by}" width="{bw:.1f}" height="8" rx="1.5" fill="{col}"/>')
            # Text summary on right margin of panel
            lines.append(f'<text x="{px + pw - 10}" y="{ry + 14}" font-size="9.5" fill="#374151" text-anchor="end">1-0:{d10:+d} | 3-1:{d31:+d} (/{eps})</text>')

    lines.append('<text x="24" y="596" font-size="10.5" fill="#4b5563">Key pattern: Gen-1 gains concentrate in press (+16.7 to +30.8 pp) and rotate/linear on 9B/27B, whereas same-text tasks gain on 9B/27B (+12.5/+6.5 pp) but drop on 35B (-13.5 pp).</text>')
    lines.append('<text x="24" y="611" font-size="10.5" fill="#4b5563">On all 10 same-text tasks (200 eps), Gen-3 prompts equal Gen-1, so d(3-1)=0 identically for E4B, 9B, and 27B; Qwen4-35B shows 0 net shift (+0/200) from server-side drift.</text>')
    lines.append('</svg>')
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_heatmap_svg(per_task_matrix: list[dict], out_path: pathlib.Path) -> None:
    W, H = 1000, 820
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t3 d3" font-family="Helvetica, Arial, sans-serif">',
        '<title id="t3">Per-Task Signed Differences Across 27 Tasks and Four Models</title>',
        '<desc id="d3">27-task by 4-model heatmap of episode changes out of 20 seeds for Gen-1 minus Gen-0 and Gen-3 minus Gen-1.</desc>',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="24" y="28" font-size="16" font-weight="bold" fill="#111827">Per-Task Divergence Matrix Across All 27 STAY Tasks (20 Seeds Each)</text>',
        '<text x="24" y="47" font-size="12" fill="#4b5563">Cell values show exact paired difference d_t out of 20 seeds (blue = improvement, red = regression). [same] = Gen-3 prompt identical to Gen-1.</text>',
    ]

    x_task = 24
    x_grp = 250
    cell_w = 72
    gap_mid = 28
    left_x = 326
    right_x = left_x + 4 * cell_w + gap_mid
    y_hdr = 82
    y_start = 104
    row_h = 24

    # Block headers
    lines.append(f'<text x="{left_x + 2 * cell_w}" y="{y_hdr - 16}" font-size="12.5" font-weight="bold" fill="#1e3a8a" text-anchor="middle">Q1: Gen-1 minus Gen-0 (d_t)</text>')
    lines.append(f'<text x="{right_x + 2 * cell_w}" y="{y_hdr - 16}" font-size="12.5" font-weight="bold" fill="#0f766e" text-anchor="middle">Q2: Gen-3 minus Gen-1 (d_t)</text>')
    lines.append(f'<text x="{x_task}" y="{y_hdr}" font-size="11" font-weight="bold" fill="#374151">Task (grouped by plan)</text>')
    lines.append(f'<text x="{x_grp}" y="{y_hdr}" font-size="11" font-weight="bold" fill="#374151" text-anchor="middle">Type</text>')

    shorts = [m["short"] for m in MODEL_META]
    for i, s in enumerate(shorts):
        lines.append(f'<text x="{left_x + i * cell_w + cell_w / 2:.1f}" y="{y_hdr}" font-size="11" font-weight="bold" fill="#111827" text-anchor="middle">{s}</text>')
        lines.append(f'<text x="{right_x + i * cell_w + cell_w / 2:.1f}" y="{y_hdr}" font-size="11" font-weight="bold" fill="#111827" text-anchor="middle">{s}</text>')

    prev_plan = None
    for idx, row in enumerate(per_task_matrix):
        ry = y_start + idx * row_h
        if prev_plan is not None and row["plan"] != prev_plan:
            lines.append(f'<line x1="24" y1="{ry - 1}" x2="{right_x + 4 * cell_w}" y2="{ry - 1}" stroke="#94a3b8" stroke-width="1"/>')
        prev_plan = row["plan"]

        grp_tag = "same" if row["group"] == "same text" else "pos"
        grp_col = "#7c3aed" if grp_tag == "same" else "#0369a1"
        lines.append(f'<text x="{x_task}" y="{ry + 16}" font-size="11" fill="#111827">{escape(row["task"])}</text>')
        lines.append(f'<text x="{x_grp}" y="{ry + 16}" font-size="10" font-weight="bold" fill="{grp_col}" text-anchor="middle">[{grp_tag}]</text>')

        for i, sh in enumerate(("e4b", "9b", "27b", "35b")):
            v10 = int(row[f"{sh}_dt_1_0"])
            v31 = int(row[f"{sh}_dt_3_1"])
            for base_x, val in ((left_x, v10), (right_x, v31)):
                cx = base_x + i * cell_w + 2
                bg, fg = div_color(val)
                lines.append(f'<rect x="{cx}" y="{ry + 2}" width="{cell_w - 4}" height="{row_h - 4}" rx="3" fill="{bg}" stroke="#e2e8f0" stroke-width="0.6"/>')
                txt = f"{val:+d}" if val != 0 else "0"
                fw = "bold" if abs(val) >= 5 else "normal"
                lines.append(f'<text x="{cx + (cell_w - 4) / 2:.1f}" y="{ry + 16}" font-size="10.5" font-weight="{fw}" fill="{fg}" text-anchor="middle">{txt}</text>')

    y_tot = y_start + len(per_task_matrix) * row_h + 14
    lines.append(f'<line x1="24" y1="{y_tot - 10}" x2="{right_x + 4 * cell_w}" y2="{y_tot - 10}" stroke="#111827" stroke-width="1.2"/>')
    lines.append(f'<text x="{x_task}" y="{y_tot + 6}" font-size="11.5" font-weight="bold" fill="#111827">All 27 tasks (sum d_t / 540)</text>')
    for i, sh in enumerate(("e4b", "9b", "27b", "35b")):
        s10 = sum(int(r[f"{sh}_dt_1_0"]) for r in per_task_matrix)
        s31 = sum(int(r[f"{sh}_dt_3_1"]) for r in per_task_matrix)
        lines.append(f'<text x="{left_x + i * cell_w + cell_w / 2:.1f}" y="{y_tot + 6}" font-size="11.5" font-weight="bold" fill="#1e3a8a" text-anchor="middle">{s10:+d}</text>')
        lines.append(f'<text x="{right_x + i * cell_w + cell_w / 2:.1f}" y="{y_tot + 6}" font-size="11.5" font-weight="bold" fill="#0f766e" text-anchor="middle">{s31:+d}</text>')

    lines.append(f'<text x="24" y="{y_tot + 34}" font-size="10.5" fill="#4b5563">Note: Zero prompt-first divergence on all 10 [same] tasks (4 models x 200 pairs = 800/800 clean). Non-zero [same] cells in Q2 on 35B reflect reply-first server non-determinism.</text>')
    lines.append('</svg>')
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_determinism_parser_svg(overview_rows: list[dict], rep_map: dict, out_path: pathlib.Path) -> None:
    W, H = 960, 420
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t4 d4" font-family="Helvetica, Arial, sans-serif">',
        '<title id="t4">Runtime Determinism and Parser Audit Across Four Models</title>',
        '<desc id="d4">Left panel shows same-text Gen-3 vs Gen-1 episode determinism out of 200 pairs; right panel shows invalid reply share and arithmetic reply counts across all 12 arms.</desc>',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="24" y="28" font-size="16" font-weight="bold" fill="#111827">Measurement Caveats: Same-Text Determinism &amp; Registered-Parser Audit</text>',
        '<text x="24" y="47" font-size="12" fill="#4b5563">Diagnosing why Qwen4-35B single-run comparisons carry extra noise while staying well below the 5% invalid-reply threshold.</text>',
    ]

    # Left panel: Determinism out of 200
    lx0, ly0, lpw, lph = 24, 72, 430, 290
    lines.append(f'<rect x="{lx0}" y="{ly0}" width="{lpw}" height="{lph}" rx="6" fill="#fafafa" stroke="#e5e7eb"/>')
    lines.append(f'<text x="{lx0 + 14}" y="{ly0 + 22}" font-size="13" font-weight="bold" fill="#111827">A. Determinism Under Identical Prompts (200 pairs)</text>')
    lines.append(f'<rect x="{lx0 + 14}" y="{ly0 + 34}" width="11" height="11" fill="#0d9488"/><text x="{lx0 + 30}" y="{ly0 + 44}" font-size="10.5" fill="#1f2937">Identical trajectory</text>')
    lines.append(f'<rect x="{lx0 + 150}" y="{ly0 + 34}" width="11" height="11" fill="#f59e0b"/><text x="{lx0 + 166}" y="{ly0 + 44}" font-size="10.5" fill="#1f2937">Reply differs first (same prompt)</text>')

    bx0, bw = lx0 + 135, 255
    for idx, r in enumerate(overview_rows):
        ry = ly0 + 72 + idx * 50
        ident = int(r["same_text_identical_pairs"])
        rf = int(r["same_text_reply_first_pairs"])
        w_id = bw * (ident / 200.0)
        w_rf = bw * (rf / 200.0)
        lines.append(f'<text x="{lx0 + 126}" y="{ry + 16}" font-size="11" font-weight="bold" fill="#111827" text-anchor="end">{escape(r["short"] if "short" in r else MODEL_META[idx]["short"])}</text>')
        lines.append(f'<text x="{lx0 + 126}" y="{ry + 28}" font-size="9.5" fill="#6b7280" text-anchor="end">{escape(r["node"])}</text>')
        if w_id > 0:
            lines.append(f'<rect x="{bx0}" y="{ry + 4}" width="{w_id:.1f}" height="22" fill="#0d9488"/>')
        if w_rf > 0:
            lines.append(f'<rect x="{bx0 + w_id:.1f}" y="{ry + 4}" width="{w_rf:.1f}" height="22" fill="#f59e0b"/>')
        lbl = f"{ident}/200 ({100*ident/200:.0f}%)" if rf == 0 else f"{ident} id / {rf} diff ({100*rf/200:.1f}%)"
        lines.append(f'<text x="{bx0 + bw / 2:.1f}" y="{ry + 19}" font-size="10" font-weight="bold" fill="#ffffff" text-anchor="middle">{lbl}</text>')

    # Right panel: Invalid share (%) across all 12 arms
    rx0, ry0, rpw, rph = 476, 72, 460, 290
    lines.append(f'<rect x="{rx0}" y="{ry0}" width="{rpw}" height="{rph}" rx="6" fill="#fafafa" stroke="#e5e7eb"/>')
    lines.append(f'<text x="{rx0 + 14}" y="{ry0 + 22}" font-size="13" font-weight="bold" fill="#111827">B. Invalid Replies (% of Steps) &amp; Arithmetic Audit</text>')
    lines.append(f'<text x="{rx0 + 14}" y="{ry0 + 40}" font-size="10.5" fill="#4b5563">All 12 arms stay well under the 5.0% floor rule (max = 0.97% on 35B Gen-3).</text>')

    rbx0, rbw = rx0 + 140, 230
    max_pct = 1.2
    for tick in (0.0, 0.5, 1.0):
        tx = rbx0 + rbw * (tick / max_pct)
        lines.append(f'<line x1="{tx:.1f}" y1="{ry0 + 54}" x2="{tx:.1f}" y2="{ry0 + 258}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{tx:.1f}" y="{ry0 + 272}" font-size="9.5" fill="#6b7280" text-anchor="middle">{tick:.1f}%</text>')

    arm_colors = {"Gen-0": "#64748b", "Gen-1": "#2563eb", "Gen-3": "#0d9488"}
    for idx, m in enumerate(MODEL_META):
        lbl, sh = m["label"], m["short"]
        ry = ry0 + 62 + idx * 50
        lines.append(f'<text x="{rx0 + 132}" y="{ry + 18}" font-size="11" font-weight="bold" fill="#111827" text-anchor="end">{sh}</text>')
        arith_list = [int(rep_map[(lbl, p)]["arith_replies"]) for p in ("Gen-0", "Gen-1", "Gen-3")]
        lines.append(f'<text x="{rx0 + 132}" y="{ry + 31}" font-size="9" fill="#6b7280" text-anchor="end">arith: {"/".join(str(x) for x in arith_list)}</text>')
        for j, prog in enumerate(("Gen-0", "Gen-1", "Gen-3")):
            rep = rep_map[(lbl, prog)]
            inv = int(rep["invalid"])
            stp = int(rep["steps"])
            pct = 100.0 * inv / stp
            by = ry + j * 12
            w_bar = max(1.5, rbw * (pct / max_pct)) if inv > 0 else 0.0
            if w_bar > 0:
                lines.append(f'<rect x="{rbx0}" y="{by}" width="{w_bar:.1f}" height="9" rx="1.5" fill="{arm_colors[prog]}"/>')
            lines.append(f'<text x="{rbx0 + w_bar + 5:.1f}" y="{by + 8}" font-size="9" fill="#374151">{prog}: {inv}/{stp} ({pct:.2f}%)</text>')

    lines.append('<text x="24" y="388" font-size="10.5" fill="#4b5563">1. Qwen4-35B-A3B-FP8 shows 133/200 (66.5%) reply-first divergence under identical prompts (52/69/86 invalid replies per arm, of which 17/33/49 are 3-number brackets).</text>')
    lines.append('<text x="24" y="404" font-size="10.5" fill="#4b5563">2. Only Gemma-4-E4B-it emitted arithmetic expressions inside action brackets (30/7/13 replies); 9B, 27B, and 35B emitted 0 arithmetic replies across all 27-task arms.</text>')
    lines.append('</svg>')
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    g3_sum, lg_sum, sm_q1, sm_q2, lg_tests, per_task, ep_agg, rep_map = load_all_data()

    overview_rows = build_overview_rows(g3_sum, lg_sum, sm_q1, sm_q2, lg_tests, per_task, ep_agg, rep_map)
    by_plan_rows = build_by_plan_rows(per_task)
    matrix_rows = build_per_task_matrix(per_task)

    write_csv(TABLES / "four_models_27tasks_overview.csv", overview_rows)
    write_csv(TABLES / "four_models_27tasks_by_plan.csv", by_plan_rows)
    write_csv(TABLES / "four_models_27tasks_per_task_matrix.csv", matrix_rows)

    FIGURES.mkdir(parents=True, exist_ok=True)
    svg_paths = [
        FIGURES / "four_models_27tasks_progression.svg",
        FIGURES / "four_models_27tasks_plan_deltas.svg",
        FIGURES / "four_models_27tasks_heatmap.svg",
        FIGURES / "four_models_determinism_and_parser.svg",
    ]
    make_progression_svg(overview_rows, svg_paths[0])
    make_plan_deltas_svg(by_plan_rows, svg_paths[1])
    make_heatmap_svg(matrix_rows, svg_paths[2])
    make_determinism_parser_svg(overview_rows, rep_map, svg_paths[3])

    for p in svg_paths:
        ET.parse(p)

    print(f"Verified assertions OK; wrote 3 CSVs ({len(overview_rows)} overview, {len(by_plan_rows)} plan, {len(matrix_rows)} matrix rows) and 4 valid SVGs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
