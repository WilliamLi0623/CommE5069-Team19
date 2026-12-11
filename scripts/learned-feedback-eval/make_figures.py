"""Build Seen-vs-Unseen generalization splits, Pareto cost CSVs, and clean SVG figures."""
from __future__ import annotations

import csv
import json
import pathlib
from xml.sax.saxutils import escape

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "learned-feedback-eval"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
SPLIT_JSON = ROOT / "configs" / "mt-distill" / "mt_distill_split.json"

ORIG8 = [
    "reach", "hand-insert", "assembly", "push",
    "button-press-topdown", "drawer-open", "door-open", "stick-push",
]
CLEAN8 = [
    "reach", "hand-insert", "box-close", "push",
    "button-press-topdown", "drawer-close", "door-unlock", "hammer",
]
ALL12 = ORIG8 + ["box-close", "drawer-close", "door-unlock", "hammer"]

ORDERED_COLS = [
    ("qwen3-1.7b", "none"),
    ("qwen3-1.7b", "original"),
    ("qwen3-1.7b", "facts"),
    ("qwen3-1.7b", "direction"),
    ("qwen3-1.7b", "action"),
    ("qwen3-1.7b-distill", "none"),
    ("gemma-4-e4b-it", "none"),
    ("gemma-4-e4b-it", "original"),
    ("gemma-4-e4b-it", "facts"),
    ("gemma-4-e4b-it", "direction"),
    ("gemma-4-e4b-it", "action"),
    ("gemma-4-e4b-distill", "none"),
    ("qwen3.5-9b", "none"),
    ("qwen3.5-9b", "original"),
    ("qwen3.5-9b", "facts"),
    ("qwen3.5-9b", "direction"),
    ("qwen3.5-9b", "action"),
    ("qwen3.5-9b-distill", "none"),
    ("qwen3-14b", "none"),
    ("qwen3-14b", "original"),
    ("qwen3-14b", "facts"),
    ("qwen3-14b", "direction"),
    ("qwen3-14b", "action"),
]


def load_csv(path: pathlib.Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def build_generalization_rows(pt_map: dict, train_set: set[str]) -> list[dict]:
    splits = [
        ("Original 8 — Seen (2 tasks)", [t for t in ORIG8 if t in train_set]),
        ("Original 8 — Unseen (6 tasks)", [t for t in ORIG8 if t not in train_set]),
        ("Cleaned 8 — Seen (2 tasks)", [t for t in CLEAN8 if t in train_set]),
        ("Cleaned 8 — Unseen (6 tasks)", [t for t in CLEAN8 if t not in train_set]),
        ("All 12 — Unseen (10 tasks)", [t for t in ALL12 if t not in train_set]),
        (
            "Oracle-Pass Unseen (7 tasks)",
            [t for t in ALL12 if t not in train_set and t not in {"box-close", "door-unlock", "hammer"}],
        ),
    ]
    rows = []
    for split_name, tasks in splits:
        for model, level in ORDERED_COLS:
            succ = tot = ptok = ctok = inv = 0
            steps_sum = wall = 0.0
            for t in tasks:
                r = pt_map[(model, level, t)]
                nr = int(r["n_runs"])
                succ += int(r["success_count"])
                tot += nr
                ptok += int(r["total_prompt_tokens"])
                ctok += int(r["total_completion_tokens"])
                inv += int(r["total_invalid"])
                steps_sum += float(r["mean_steps"]) * nr
                wall += float(r["total_wall_s"])
            ttok = ptok + ctok
            rows.append({
                "split": split_name,
                "n_tasks": len(tasks),
                "total_episodes": tot,
                "model": model,
                "level": level,
                "success_count": succ,
                "success_rate": f"{succ / tot:.6f}",
                "mean_steps": f"{steps_sum / tot:.6f}",
                "total_invalid": inv,
                "total_prompt_tokens": ptok,
                "total_completion_tokens": ctok,
                "total_tokens": ttok,
                "tokens_per_episode": f"{ttok / tot:.2f}",
                "total_wall_s": f"{wall:.2f}",
                "wall_s_per_episode": f"{wall / tot:.3f}",
            })
    return rows


def build_pareto_rows(pt_map: dict, gen_rows: list[dict], sft_sec: dict[str, float], train_set: set[str]) -> list[dict]:
    gen_map = {(r["split"], r["model"], r["level"]): r for r in gen_rows}
    pareto_splits = [
        ("Original 8 (All 8)", ORIG8),
        ("Original 8 — Unseen (6 tasks)", [t for t in ORIG8 if t not in train_set]),
        (
            "Oracle-Pass Unseen (7 tasks)",
            [t for t in ALL12 if t not in train_set and t not in {"box-close", "door-unlock", "hammer"}],
        ),
    ]

    all_rows = []
    for split_name, tasks in pareto_splits:
        arm_rows = []
        # Oracle row (no LLM, passes 30/30 on all tasks in these three splits)
        n_eps = 30 * len(tasks)
        all_rows.append({
            "split": split_name,
            "arm": "oracle/scripted",
            "model": "oracle",
            "level": "scripted",
            "eval_wall_s": "0.00",
            "sft_train_s": "0.00",
            "total_gpu_s": "0.00",
            "total_tokens": 0,
            "tokens_per_episode": "0.00",
            "success_count": n_eps,
            "total_episodes": n_eps,
            "success_rate": "1.000000",
            "is_pareto_tokens": "reference",
        })

        for model, level in ORDERED_COLS:
            if split_name == "Original 8 (All 8)":
                succ = tot = ptok = ctok = 0
                wall = 0.0
                for t in tasks:
                    r = pt_map[(model, level, t)]
                    succ += int(r["success_count"])
                    tot += int(r["n_runs"])
                    ptok += int(r["total_prompt_tokens"])
                    ctok += int(r["total_completion_tokens"])
                    wall += float(r["total_wall_s"])
                ttok = ptok + ctok
            else:
                gr = gen_map[(split_name, model, level)]
                succ = int(gr["success_count"])
                tot = int(gr["total_episodes"])
                ttok = int(gr["total_tokens"])
                wall = float(gr["total_wall_s"])

            tr_s = sft_sec.get(model, 0.0)
            arm_rows.append({
                "split": split_name,
                "arm": f"{model}/{level}",
                "model": model,
                "level": level,
                "eval_wall_s": f"{wall:.2f}",
                "sft_train_s": f"{tr_s:.2f}",
                "total_gpu_s": f"{wall + tr_s:.2f}",
                "total_tokens": ttok,
                "tokens_per_episode": ttok / tot,
                "success_count": succ,
                "total_episodes": tot,
                "success_rate_num": succ / tot,
            })

        # Compute Pareto optimality across the 23 LLM arms (lower tokens_per_episode, higher success_rate)
        for i, row in enumerate(arm_rows):
            dominated = any(
                j != i
                and other["tokens_per_episode"] <= row["tokens_per_episode"]
                and other["success_rate_num"] >= row["success_rate_num"]
                and (
                    other["tokens_per_episode"] < row["tokens_per_episode"]
                    or other["success_rate_num"] > row["success_rate_num"]
                )
                for j, other in enumerate(arm_rows)
            )
            all_rows.append({
                "split": row["split"],
                "arm": row["arm"],
                "model": row["model"],
                "level": row["level"],
                "eval_wall_s": row["eval_wall_s"],
                "sft_train_s": row["sft_train_s"],
                "total_gpu_s": row["total_gpu_s"],
                "total_tokens": row["total_tokens"],
                "tokens_per_episode": f"{row['tokens_per_episode']:.2f}",
                "success_count": row["success_count"],
                "total_episodes": row["total_episodes"],
                "success_rate": f"{row['success_rate_num']:.6f}",
                "is_pareto_tokens": "false" if dominated else "true",
            })

    return all_rows


def make_seen_vs_unseen_svg(gen_rows: list[dict], out_path: pathlib.Path) -> None:
    gmap = {(r["split"], r["model"], r["level"]): r for r in gen_rows}
    seen_key = "Original 8 — Seen (2 tasks)"
    unseen_key = "Original 8 — Unseen (6 tasks)"

    panels = [
        ("Qwen3-1.7B (Full SFT)", "qwen3-1.7b", "qwen3-1.7b-distill"),
        ("Gemma-4-E4B-it (LoRA SFT)", "gemma-4-e4b-it", "gemma-4-e4b-distill"),
        ("Qwen3.5-9B (LoRA SFT)", "qwen3.5-9b", "qwen3.5-9b-distill"),
    ]
    arms = [
        ("none", "none", False),
        ("distill", "none", True),
        ("facts", "facts", False),
        ("direction", "direction", False),
        ("action", "action", False),
    ]

    W, H = 960, 440
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t1 d1" font-family="Helvetica, Arial, sans-serif">',
        '<title id="t1">Seen vs. Unseen Task Generalization (Original 8 Split)</title>',
        '<desc id="d1">Comparison of success rate on 2 seen training tasks (60 episodes) versus 6 unseen held-out tasks (180 episodes) across Qwen3-1.7B, Gemma-4-E4B-it, and Qwen3.5-9B.</desc>',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="24" y="28" font-size="16" font-weight="bold" fill="#191919">Seen vs. Unseen Generalization: Scripted-Expert Distillation vs. Learned Feedback</text>',
        '<text x="24" y="47" font-size="12" fill="#5c5c5c">Original 8 split against sft_expert_mt.jsonl: 2 Seen tasks (reach, button-press-topdown; 60 eps) vs. 6 Unseen tasks (180 eps).</text>',
        '<rect x="24" y="62" width="12" height="12" fill="#257de0"/>',
        '<text x="42" y="72" font-size="12" fill="#191919">Seen training tasks (2 tasks, 60 eps)</text>',
        '<rect x="285" y="62" width="12" height="12" fill="#f47230"/>',
        '<text x="303" y="72" font-size="12" fill="#191919">Unseen tasks (6 tasks, 180 eps)</text>',
    ]

    panel_w = 278
    gap = 26
    x0 = 56
    y_top = 112
    y_bot = 366
    plot_h = y_bot - y_top

    for idx, (ptitle, base_m, dist_m) in enumerate(panels):
        px = x0 + idx * (panel_w + gap)
        lines.append(f'<text x="{px + panel_w / 2:.1f}" y="100" font-size="13" font-weight="bold" fill="#191919" text-anchor="middle">{escape(ptitle)}</text>')
        for pct in (0, 25, 50, 75, 100):
            yy = y_bot - plot_h * (pct / 100.0)
            stroke = "#b5b5b5" if pct == 0 else "#e6e6e6"
            lines.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + panel_w}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
            if idx == 0:
                lines.append(f'<text x="{px - 6}" y="{yy + 4:.1f}" font-size="11" fill="#5c5c5c" text-anchor="end">{pct}%</text>')

        slot_w = panel_w / len(arms)
        bar_w = 19
        for a_idx, (alabel, lvl, is_dist) in enumerate(arms):
            m = dist_m if is_dist else base_m
            r_seen = gmap[(seen_key, m, lvl)]
            r_unseen = gmap[(unseen_key, m, lvl)]
            v_seen = float(r_seen["success_rate"]) * 100.0
            v_unseen = float(r_unseen["success_rate"]) * 100.0

            cx = px + slot_w * (a_idx + 0.5)
            bx1 = cx - bar_w - 2
            bx2 = cx + 2
            h1 = plot_h * (v_seen / 100.0)
            h2 = plot_h * (v_unseen / 100.0)
            y1 = y_bot - h1
            y2 = y_bot - h2

            if h1 > 0:
                lines.append(f'<rect x="{bx1:.1f}" y="{y1:.1f}" width="{bar_w}" height="{h1:.1f}" rx="2" fill="#257de0"/>')
            if h2 > 0:
                lines.append(f'<rect x="{bx2:.1f}" y="{y2:.1f}" width="{bar_w}" height="{h2:.1f}" rx="2" fill="#f47230"/>')

            lbl1 = f"{v_seen:.0f}%" if v_seen in (0.0, 100.0) else f"{v_seen:.1f}%"
            lbl2 = f"{v_unseen:.0f}%" if v_unseen in (0.0, 100.0) else f"{v_unseen:.1f}%"
            lines.append(f'<text x="{bx1 + bar_w/2:.1f}" y="{y1 - 4:.1f}" font-size="9.5" font-weight="bold" fill="#1759a6" text-anchor="middle">{lbl1}</text>')
            lines.append(f'<text x="{bx2 + bar_w/2:.1f}" y="{y2 - 4:.1f}" font-size="9.5" font-weight="bold" fill="#c44b12" text-anchor="middle">{lbl2}</text>')
            lines.append(f'<text x="{cx:.1f}" y="{y_bot + 16}" font-size="11" fill="#191919" text-anchor="middle">{escape(alabel)}</text>')

    lines.append('<text x="24" y="408" font-size="11" fill="#5c5c5c">Distilled models hit 100% on the 2 seen training tasks (reach, button-press-topdown) across all sizes, but drop to 1.7%-22.8% on the 6 unseen tasks.</text>')
    lines.append('<text x="24" y="425" font-size="11" fill="#5c5c5c">On unseen tasks, Qwen3.5-9B with facts (35.0%) or direction (55.6%) and Gemma-4-E4B with direction (35.6%) outperform matched distillation.</text>')
    lines.append('</svg>')
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_pareto_svg(pareto_rows: list[dict], out_path: pathlib.Path) -> None:
    split = "Original 8 — Unseen (6 tasks)"
    sub = [r for r in pareto_rows if r["split"] == split and r["model"] != "oracle"]

    W, H = 960, 480
    x_min, x_max = 76, 890
    y_top, y_bot = 108, 396
    max_ktok = 140.0

    def sx(ktok: float) -> float:
        return x_min + (x_max - x_min) * (ktok / max_ktok)

    def sy(pct: float) -> float:
        return y_bot - (y_bot - y_top) * (pct / 100.0)

    colors = {
        "none": "#6e7781",
        "distill": "#d97706",
        "facts": "#2563eb",
        "direction": "#0d9488",
        "action": "#15803d",
        "original": "#9333ea",
    }
    shapes = {
        "qwen3-1.7b": "circle",
        "qwen3-1.7b-distill": "circle",
        "gemma-4-e4b-it": "square",
        "gemma-4-e4b-distill": "square",
        "qwen3.5-9b": "diamond",
        "qwen3.5-9b-distill": "diamond",
        "qwen3-14b": "triangle",
    }

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t2 d2" font-family="Helvetica, Arial, sans-serif">',
        '<title id="t2">Unseen-Task Success Rate vs. Inference Token Cost</title>',
        '<desc id="d2">Scatter plot of Original 8 Unseen (6 tasks, 180 episodes) success rate versus inference tokens per episode across all 23 LLM conditions and Oracle reference.</desc>',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="24" y="28" font-size="16" font-weight="bold" fill="#191919">Unseen-6 Success Rate vs. Inference Tokens per Episode</text>',
        '<text x="24" y="47" font-size="12" fill="#5c5c5c">Original 8 Unseen tasks (hand-insert, assembly, push, drawer-open, door-open, stick-push; 180 eps). Dashed line = no-LLM Oracle (0 tokens, 100%).</text>',
    ]

    # Grid
    for pct in (0, 20, 40, 60, 80, 100):
        yy = sy(pct)
        lines.append(f'<line x1="{x_min}" y1="{yy:.1f}" x2="{x_max}" y2="{yy:.1f}" stroke="{"#b5b5b5" if pct == 0 else "#e6e6e6"}" stroke-width="1"/>')
        lines.append(f'<text x="{x_min - 8}" y="{yy + 4:.1f}" font-size="11" fill="#5c5c5c" text-anchor="end">{pct}%</text>')
    for kt in (0, 20, 40, 60, 80, 100, 120, 140):
        xx = sx(kt)
        lines.append(f'<line x1="{xx:.1f}" y1="{y_top}" x2="{xx:.1f}" y2="{y_bot}" stroke="{"#b5b5b5" if kt == 0 else "#f0f0f0"}" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{y_bot + 17}" font-size="11" fill="#5c5c5c" text-anchor="middle">{kt}k</text>')

    lines.append(f'<text x="{(x_min + x_max)/2:.1f}" y="{y_bot + 37}" font-size="12" fill="#191919" text-anchor="middle">Total inference tokens per episode (prompt + completion, thousands)</text>')
    lines.append(f'<text x="24" y="{(y_top + y_bot)/2:.1f}" font-size="12" fill="#191919" text-anchor="middle" transform="rotate(-90 24 {(y_top + y_bot)/2:.1f})">Unseen-6 success rate (%)</text>')

    # Oracle reference line + marker
    lines.append(f'<line x1="{sx(0):.1f}" y1="{sy(100):.1f}" x2="{x_max}" y2="{sy(100):.1f}" stroke="#111827" stroke-width="1.2" stroke-dasharray="5,4"/>')
    lines.append(f'<circle cx="{sx(0):.1f}" cy="{sy(100):.1f}" r="5.5" fill="#111827"/>')
    lines.append(f'<text x="{sx(0) + 10:.1f}" y="{sy(100) + 14:.1f}" font-size="11" font-weight="bold" fill="#111827">Oracle (scripted, 0 tokens, 100%)</text>')

    # Non-action-leaked Pareto frontier among (none, distill, facts, direction)
    reasoning_pts = []
    for r in sub:
        if r["level"] in ("original", "action"):
            continue
        kt = float(r["tokens_per_episode"]) / 1000.0
        pct = float(r["success_rate"]) * 100.0
        reasoning_pts.append((kt, pct, r))
    frontier = []
    for i, (kt, pct, r) in enumerate(sorted(reasoning_pts, key=lambda z: (z[0], -z[1]))):
        if not any(
            kt2 <= kt and pct2 >= pct and (kt2 < kt or pct2 > pct)
            for j, (kt2, pct2, _) in enumerate(reasoning_pts)
        ):
            frontier.append((kt, pct))
    if len(frontier) >= 2:
        pts_str = " ".join(f"{sx(kt):.1f},{sy(pct):.1f}" for kt, pct in frontier)
        lines.append(f'<polyline points="{pts_str}" fill="none" stroke="#2563eb" stroke-width="1.6" stroke-dasharray="4,3"/>')

    # Legend (top right / top bar)
    leg_items = [
        ("none", "#6e7781"),
        ("distill/none", "#d97706"),
        ("facts", "#2563eb"),
        ("direction", "#0d9488"),
        ("action", "#15803d"),
        ("original (action-leaked)", "#9333ea"),
    ]
    lx = 24
    for name, col in leg_items:
        lines.append(f'<circle cx="{lx + 5}" cy="70" r="5" fill="{col}"/>')
        lines.append(f'<text x="{lx + 14}" y="74" font-size="11.5" fill="#191919">{escape(name)}</text>')
        lx += 14 + len(name) * 6.5 + 18

    # Marker shape legend on row 2
    lines.append('<text x="24" y="92" font-size="11" fill="#5c5c5c">Shapes:  ● Qwen3-1.7B    ■ Gemma-4-E4B    ◆ Qwen3.5-9B    ▲ Qwen3-14B    |    Blue dashed = Pareto frontier excluding action-leaked conditions (original / action)</text>')

    # Custom label offsets (dx, dy, display_prefix) — numbers are formatted directly from CSV values
    short_model = {
        "qwen3-1.7b": "1.7B",
        "qwen3-1.7b-distill": "1.7B distill",
        "gemma-4-e4b-it": "E4B",
        "gemma-4-e4b-distill": "E4B distill",
        "qwen3.5-9b": "9B",
        "qwen3.5-9b-distill": "9B distill",
        "qwen3-14b": "14B",
    }
    label_offsets = {
        ("qwen3.5-9b", "action"): (10, 4, "9B/action"),
        ("qwen3-14b", "action"): (10, 4, "14B/action"),
        ("gemma-4-e4b-it", "action"): (10, 4, "E4B/action"),
        ("qwen3-14b", "original"): (10, -5, "14B/orig*"),
        ("gemma-4-e4b-it", "original"): (10, 12, "E4B/orig*"),
        ("qwen3.5-9b", "direction"): (10, -4, "9B/dir"),
        ("qwen3.5-9b", "original"): (10, 12, "9B/orig*"),
        ("qwen3-14b", "direction"): (8, -6, "14B/dir"),
        ("qwen3.5-9b", "facts"): (8, -4, "9B/facts"),
        ("gemma-4-e4b-it", "direction"): (8, 12, "E4B/dir"),
        ("gemma-4-e4b-distill", "none"): (8, -6, "E4B distill"),
        ("qwen3.5-9b-distill", "none"): (8, 12, "9B distill"),
        ("qwen3-1.7b", "action"): (8, 10, "1.7B/action"),
        ("qwen3-1.7b-distill", "none"): (8, -7, "1.7B distill"),
        ("qwen3-14b", "facts"): (-8, -8, "14B/facts"),
        ("qwen3-1.7b", "direction"): (-12, 12, "1.7B/dir"),
    }

    for r in sub:
        m, l = r["model"], r["level"]
        kt = float(r["tokens_per_episode"]) / 1000.0
        pct = float(r["success_rate"]) * 100.0
        cx, cy = sx(kt), sy(pct)
        col = colors["distill"] if "distill" in m else colors[l]
        shp = shapes[m]

        if shp == "circle":
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
        elif shp == "square":
            lines.append(f'<rect x="{cx - 5:.1f}" y="{cy - 5:.1f}" width="10" height="10" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
        elif shp == "diamond":
            lines.append(f'<polygon points="{cx:.1f},{cy-6.5:.1f} {cx+6.5:.1f},{cy:.1f} {cx:.1f},{cy+6.5:.1f} {cx-6.5:.1f},{cy:.1f}" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
        elif shp == "triangle":
            lines.append(f'<polygon points="{cx:.1f},{cy-6:.1f} {cx+6:.1f},{cy+5:.1f} {cx-6:.1f},{cy+5:.1f}" fill="{col}" stroke="#ffffff" stroke-width="1"/>')

        if (m, l) in label_offsets:
            dx, dy, tag = label_offsets[(m, l)]
            txt = f"{tag} ({pct:.1f}%, {kt:.1f}k)" if "*" not in tag else f"{tag} ({pct:.1f}%)"
            anchor = "end" if dx < 0 else "start"
            lines.append(f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" font-size="10.5" fill="#1f2937" text-anchor="{anchor}">{escape(txt)}</text>')

    # Dynamic footer citing exact frontier coordinates
    e4b_d = next(r for r in sub if r["model"] == "gemma-4-e4b-distill")
    q9b_f = next(r for r in sub if r["model"] == "qwen3.5-9b" and r["level"] == "facts")
    q9b_d = next(r for r in sub if r["model"] == "qwen3.5-9b" and r["level"] == "direction")
    footer2 = (
        f"Excluding action-leaked arms, Gemma-4-E4B distill ({float(e4b_d['success_rate'])*100:.1f}% at {float(e4b_d['tokens_per_episode'])/1000:.1f}k tok/ep), "
        f"Qwen3.5-9B direction ({float(q9b_d['success_rate'])*100:.1f}% at {float(q9b_d['tokens_per_episode'])/1000:.1f}k tok/ep) form the frontier; "
        f"Qwen3.5-9B facts reaches {float(q9b_f['success_rate'])*100:.1f}% ({float(q9b_f['tokens_per_episode'])/1000:.1f}k)."
    )
    lines.append('<text x="24" y="454" font-size="11" fill="#5c5c5c">*Note: LLF-Bench original feedback includes an explicit scripted-expert target action vector on 98.4%-100% of steps across all 12 tasks.</text>')
    lines.append(f'<text x="24" y="470" font-size="11" fill="#5c5c5c">{escape(footer2)}</text>')
    lines.append('</svg>')
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    pt_rows = load_csv(TABLES / "per_task_summary.csv")
    sft_rows = load_csv(TABLES / "sft_summary.csv")
    split_cfg = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    train_set = set(split_cfg["train"])

    pt_map = {(r["model"], r["level"], r["task"]): r for r in pt_rows}
    sft_sec = {r["checkpoint_alias"]: float(r["seconds"]) for r in sft_rows}

    gen_rows = build_generalization_rows(pt_map, train_set)
    pareto_rows = build_pareto_rows(pt_map, gen_rows, sft_sec, train_set)

    write_csv(TABLES / "generalization_split.csv", gen_rows)
    write_csv(TABLES / "pareto_cost.csv", pareto_rows)

    FIGURES.mkdir(parents=True, exist_ok=True)
    make_seen_vs_unseen_svg(gen_rows, FIGURES / "seen_vs_unseen_generalization.svg")
    make_pareto_svg(pareto_rows, FIGURES / "pareto_success_vs_tokens.svg")

    print(f"Wrote generalization_split.csv ({len(gen_rows)} rows), pareto_cost.csv ({len(pareto_rows)} rows), and 2 SVGs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
