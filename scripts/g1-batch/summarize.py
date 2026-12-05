#!/usr/bin/env python3
"""Summary layer for the G1 batch results (LLF-Bench MetaWorld Pick-place and Push).

Reads the raw per-episode records of the five G1 batch jobs and writes small, deterministic
summary tables and hand-written SVG figures. Standard library only (Python 3.11+).

    python scripts/g1-batch/summarize.py --runs-root <dir with the job folders> --out results/g1-batch
    python scripts/g1-batch/summarize.py --runs-root <dir with the job folders> --out results/g1-batch --check

See scripts/g1-batch/README.md for the column definitions and thresholds.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

JOB_RE = re.compile(r"^s([12])-.+-\d+$")
LABEL_ORDER = ["A", "B", "R", "C"]
LABEL_ALIASES = {"A2": "A"}  # stage 1 calls condition A "A2"
MODEL_ORDER = ["27b", "q17"]
TASK_ORDER = ["pick-place", "push"]

STAGE_STATUS = {"s1": "pilot", "s2": "confirmatory"}

# Behaviour thresholds (documented in the README).
PUSH_MOVED_THRESHOLD = 0.02  # puck displacement from its start that counts as "moved"
PUSH_AWAY_MARGIN = 0.02  # final puck-goal distance above the initial one by more than this
HAND_LOW_Z = 0.10  # hand z below this counts as "hand came down"

# Colourblind-safe categorical slots 1..4 of the dataviz reference palette (light mode),
# validated with the skill's validate_palette script; one fixed colour per condition.
COLORS = {"A": "#257de0", "B": "#f47230", "R": "#00b894", "C": "#f2a600"}
LABEL_TEXT = {
    "A": "A  nothing added",
    "B": "B  simulator-facts hint",
    "R": "R  hint + fixed reminder",
    "C": "C  hint + G1 feedback",
}
INK = "#191919"
INK2 = "#5c5c5c"
GRID = "#e3e3e3"
AXIS = "#b5b5b5"
FONT = "Helvetica, Arial, sans-serif"

# Pre-registered comparisons: (model, task or None for "every task in the stage", first, second,
# stage-2 role). Stage 1 uses the 27B rows with role "pilot".
COMPARISONS_27B = {
    "pick-place": [
        ("C", "A", "primary-1"),
        ("C", "B", "primary-2"),
        ("C", "R", "primary-3"),
        ("R", "B", "rule-R"),
        ("B", "A", "secondary-1"),
    ],
    "push": [
        ("C", "A", "secondary-2"),
        ("C", "B", "secondary-3"),
        ("B", "A", "descriptive"),
    ],
}
# 1.7B: per task and pooled. (first, second, role, metrics)
COMPARISONS_Q17 = [
    ("C", "A", "secondary-4", ["clean_success", "success"]),
    ("B", "A", "descriptive", ["success"]),
]


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p: binomial(b + c, 0.5) on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    tail = sum(math.comb(n, k) for k in range(m + 1))
    p = Fraction(2 * tail, 2**n)
    return float(min(p, Fraction(1)))


def _binom_cdf(n: int, k: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return sum(math.comb(n, i) * p**i * (1.0 - p) ** (n - i) for i in range(k + 1))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) two-sided confidence interval, by bisection on the binomial tail."""
    if n <= 0:
        return (0.0, 1.0)
    half = alpha / 2.0
    # lower: P(X >= k | p) = half, increasing in p
    if k == 0:
        low = 0.0
    else:
        a, b = 0.0, 1.0
        for _ in range(80):
            mid = (a + b) / 2.0
            if 1.0 - _binom_cdf(n, k - 1, mid) < half:
                a = mid
            else:
                b = mid
        low = (a + b) / 2.0
    # upper: P(X <= k | p) = half, decreasing in p
    if k == n:
        high = 1.0
    else:
        a, b = 0.0, 1.0
        for _ in range(80):
            mid = (a + b) / 2.0
            if _binom_cdf(n, k, mid) > half:
                a = mid
            else:
                b = mid
        high = (a + b) / 2.0
    return (low, high)


def fmt_p(p: float) -> str:
    return "%.4g" % p


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def label_key(label: str) -> int:
    return LABEL_ORDER.index(label) if label in LABEL_ORDER else len(LABEL_ORDER)


def order_in(seq: list[str], value: str) -> tuple[int, str]:
    return (seq.index(value) if value in seq else len(seq), value)


def discover_cell_files(runs_root: Path) -> list[dict]:
    """Every cell jsonl of the job folders under runs_root (smoke runs are not cells)."""
    found = []
    for job_dir in sorted(p for p in runs_root.iterdir() if p.is_dir() and JOB_RE.match(p.name)):
        stage = "s" + JOB_RE.match(job_dir.name).group(1)
        cells = job_dir / "cells"
        if not cells.is_dir():
            continue
        for path in sorted(cells.glob("*/*/*/g*.jsonl")):
            model, task, raw_label = path.parts[-4], path.parts[-3], path.parts[-2]
            m = re.fullmatch(r"g(\d+)\.jsonl", path.name)
            if not m:
                continue
            found.append(
                {
                    "path": path,
                    "rel": path.relative_to(runs_root).as_posix(),
                    "stage": stage,
                    "job": job_dir.name,
                    "model": model,
                    "task": task,
                    "raw_label": raw_label,
                    "label": LABEL_ALIASES.get(raw_label, raw_label),
                    "shard": int(m.group(1)),
                }
            )
    found.sort(key=lambda d: (d["stage"], d["job"], d["model"], d["task"], d["raw_label"], d["shard"]))
    return found


def load_episodes(files: list[dict]) -> list[dict]:
    episodes = []
    for f in files:
        with open(f["path"], "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                episodes.append({**{k: f[k] for k in ("stage", "job", "model", "task", "label", "raw_label")}, "row": row})
    return episodes


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# Per-episode derived values
# --------------------------------------------------------------------------------------

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def parse_vec(text) -> list[float] | None:
    """Parse a vector written as a string such as '[0.074 0.685 0.064]' (or a list)."""
    if isinstance(text, (list, tuple)):
        return [float(x) for x in text]
    if not isinstance(text, str):
        return None
    nums = _NUM_RE.findall(text)
    return [float(x) for x in nums] if nums else None


def parse_obs(text: str) -> dict[str, list[float]] | None:
    """Parse a JSON observation with hand_pos, puck_pos, goal_pos (vectors written as strings)."""
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        return None
    out = {}
    for key in ("hand_pos", "puck_pos", "goal_pos"):
        vec = parse_vec(obj.get(key)) if isinstance(obj, dict) else None
        if vec is None or len(vec) != 3:
            return None
        out[key] = vec
    return out


def dist(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def episode_stats(ep: dict) -> dict:
    row = ep["row"]
    steps = row.get("steps", [])
    invalid_steps = sum(1 for s in steps if not s.get("action_valid", True))
    retries = sum(1 for s in steps if len(s.get("llm_usage") or []) > 1)
    prompt_tokens = [u.get("prompt_tokens", 0) for s in steps for u in (s.get("llm_usage") or [])]
    first_valid = next((s for s in steps if s.get("action_valid", True)), None)
    gripper = None
    if first_valid is not None and len(first_valid.get("action") or []) >= 4:
        gripper = float(first_valid["action"][3])
    success = bool(row["success"])
    clean = success and int(row.get("invalid_before_success") or 0) == 0
    return {
        "success": success,
        "clean_success": clean,
        "num_steps": int(row["num_steps"]),
        "first_success_step": row.get("first_success_step"),
        "invalid_actions": int(row["invalid_actions"]),
        "invalid_steps": invalid_steps,
        "retry_steps": retries,
        "max_prompt_tokens": max(prompt_tokens) if prompt_tokens else 0,
        "all_invalid": bool(steps) and invalid_steps == len(steps),
        "first_valid_gripper": gripper,
        "steps": steps,
    }


def push_behaviour(ep: dict, st: dict) -> dict | None:
    """Classify a Push episode; None if observations cannot be parsed."""
    start = parse_obs(ep["row"]["first_observation"])
    if start is None:
        return None
    obs = [parse_obs(s["observation"]) for s in st["steps"]]
    obs = [o for o in obs if o is not None]
    if not obs:
        return None
    max_move = max(dist(o["puck_pos"], start["puck_pos"]) for o in obs)
    initial_gap = dist(start["puck_pos"], start["goal_pos"])
    final_gap = dist(obs[-1]["puck_pos"], obs[-1]["goal_pos"])
    hand_low = any(o["hand_pos"][2] < HAND_LOW_Z for o in obs)
    return {"max_move": max_move, "initial_gap": initial_gap, "final_gap": final_gap, "hand_low": hand_low}


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------


def csv_text(header: list[str], rows: list[list]) -> str:
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow(["" if v is None else v for v in r])
    return buf.getvalue()


def f4(x: float) -> str:
    return "%.4f" % x


def build_tables(episodes: list[dict]) -> dict:
    """Return the in-memory tables (lists of dicts) used for CSVs and figures."""
    for ep in episodes:
        ep["st"] = episode_stats(ep)

    groups = defaultdict(list)  # (stage, job, model, task, label) -> episodes
    for ep in episodes:
        groups[(ep["stage"], ep["job"], ep["model"], ep["task"], ep["label"])].append(ep)

    def gkey(k):
        stage, job, model, task, label = k
        return (stage, job, order_in(MODEL_ORDER, model), order_in(TASK_ORDER, task), label_key(label))

    cells = []
    for k in sorted(groups, key=gkey):
        stage, job, model, task, label = k
        eps = groups[k]
        n = len(eps)
        succ = sum(e["st"]["success"] for e in eps)
        lo, hi = clopper_pearson(succ, n)
        cells.append(
            {
                "stage": stage,
                "job": job,
                "model": model,
                "task": task,
                "label": label,
                "raw_label": eps[0]["raw_label"],
                "n": n,
                "successes": succ,
                "success_rate": succ / n,
                "cp_low": lo,
                "cp_high": hi,
                "clean_successes": sum(e["st"]["clean_success"] for e in eps),
                "episodes_with_invalid": sum(1 for e in eps if e["st"]["invalid_steps"] > 0),
                "invalid_steps": sum(e["st"]["invalid_steps"] for e in eps),
                "episodes_all_invalid": sum(1 for e in eps if e["st"]["all_invalid"]),
                "retry_steps": sum(e["st"]["retry_steps"] for e in eps),
                "mean_steps": sum(e["st"]["num_steps"] for e in eps) / n,
                "max_prompt_tokens": max(e["st"]["max_prompt_tokens"] for e in eps),
            }
        )

    instances = []
    for ep in sorted(
        episodes,
        key=lambda e: (
            e["stage"],
            order_in(MODEL_ORDER, e["model"]),
            order_in(TASK_ORDER, e["task"]),
            e["row"]["seed"],
            label_key(e["label"]),
        ),
    ):
        st = ep["st"]
        instances.append(
            {
                "stage": ep["stage"],
                "model": ep["model"],
                "task": ep["task"],
                "seed": ep["row"]["seed"],
                "label": ep["label"],
                "success": int(st["success"]),
                "clean_success": int(st["clean_success"]),
                "num_steps": st["num_steps"],
                "first_success_step": st["first_success_step"],
                "invalid_actions": st["invalid_actions"],
                "first_valid_gripper": st["first_valid_gripper"] if ep["task"] == "pick-place" else None,
            }
        )

    paired = build_paired(episodes)
    behaviour = build_behaviour(groups, gkey)
    notes = build_notes(groups, gkey)
    return {"cells": cells, "instances": instances, "paired": paired, "behaviour": behaviour, "notes": notes}


def build_paired(episodes: list[dict]) -> list[dict]:
    # (stage, model, task) -> label -> seed -> episode
    idx = defaultdict(lambda: defaultdict(dict))
    for ep in episodes:
        idx[(ep["stage"], ep["model"], ep["task"])][ep["label"]][ep["row"]["seed"]] = ep["st"]

    def comparison_set(stage, model, task):
        by_label = idx[(stage, model, task)]
        sets = [set(v) for v in by_label.values()]
        return sorted(set.intersection(*sets)) if sets else []

    def pairs(stage, model, task, first, second, metric):
        by_label = idx[(stage, model, task)]
        if first not in by_label or second not in by_label:
            return None
        seeds = comparison_set(stage, model, task)
        return [(by_label[first][s][metric], by_label[second][s][metric]) for s in seeds]

    def count(pr):
        both = sum(1 for a, b in pr if a and b)
        of = sum(1 for a, b in pr if a and not b)
        os_ = sum(1 for a, b in pr if b and not a)
        neither = sum(1 for a, b in pr if not a and not b)
        return both, of, os_, neither

    def record(stage, model, task, metric, first, second, role, pr):
        both, of, os_, neither = count(pr)
        direction = "first" if of > os_ else "second" if os_ > of else "tie"
        return {
            "stage": stage,
            "status": STAGE_STATUS[stage],
            "model": model,
            "task": task,
            "metric": metric,
            "first": first,
            "second": second,
            "role": role,
            "n": len(pr),
            "both": both,
            "only_first": of,
            "only_second": os_,
            "neither": neither,
            "p_exact_two_sided": fmt_p(mcnemar_exact_p(of, os_)),
            "direction": direction,
        }

    out = []
    for stage in sorted({k[0] for k in idx}):
        for model in MODEL_ORDER:
            if model == "27b":
                for task in TASK_ORDER:
                    if (stage, model, task) not in idx:
                        continue
                    for first, second, role in COMPARISONS_27B[task]:
                        pr = pairs(stage, model, task, first, second, "success")
                        if pr is None:
                            continue
                        out.append(
                            record(stage, model, task, "success", first, second, "pilot" if stage == "s1" else role, pr)
                        )
            else:
                if stage == "s1":
                    continue
                for first, second, role, metrics in COMPARISONS_Q17:
                    for metric in metrics:
                        per_task = {}
                        for task in TASK_ORDER:
                            if (stage, model, task) not in idx:
                                continue
                            pr = pairs(stage, model, task, first, second, metric)
                            if pr is None:
                                continue
                            per_task[task] = pr
                            out.append(record(stage, model, task, metric, first, second, role, pr))
                        if len(per_task) > 1:
                            pooled = [x for t in TASK_ORDER if t in per_task for x in per_task[t]]
                            out.append(record(stage, model, "pooled", metric, first, second, role, pooled))
    return out


def build_behaviour(groups, gkey) -> list[dict]:
    out = []
    for k in sorted(groups, key=gkey):
        stage, job, model, task, label = k
        eps = groups[k]
        rec = {"stage": stage, "model": model, "task": task, "label": label, "n": len(eps)}
        if task == "pick-place":
            valid = [e for e in eps if e["st"]["first_valid_gripper"] is not None]
            rec["episodes_with_valid_action"] = len(valid)
            rec["first_valid_action_closes_gripper"] = sum(1 for e in valid if e["st"]["first_valid_gripper"] > 0)
        else:
            failed = [e for e in eps if not e["st"]["success"]]
            never = away = other = unparsed = 0
            hand_never_low = 0
            for e in eps:
                b = push_behaviour(e, e["st"])
                if b is not None and not b["hand_low"]:
                    hand_never_low += 1
            for e in failed:
                b = push_behaviour(e, e["st"])
                if b is None:
                    unparsed += 1
                elif b["max_move"] <= PUSH_MOVED_THRESHOLD:
                    never += 1
                elif b["final_gap"] > b["initial_gap"] + PUSH_AWAY_MARGIN:
                    away += 1
                else:
                    other += 1
            rec.update(
                {
                    "failed_episodes": len(failed),
                    "failed_puck_never_moved": never,
                    "failed_pushed_away": away,
                    "failed_other": other,
                    "failed_unparsed": unparsed,
                    "episodes_hand_never_below_z": hand_never_low,
                }
            )
        out.append(rec)
    return out


CLOSED_EMPTY_TEXT = "closed with nothing"  # fragment of the G1 sentence "closed with nothing between them"


def build_notes(groups, gkey) -> list[dict]:
    """Step-level counts quoted in the results README, as (numerator, denominator) per cell.

    Metrics (all over the stored steps of a cell; a "valid pair" is two consecutive steps whose actions
    are both valid):
    - `adjacent_valid_actions_identical`: pairs of consecutive valid-action steps whose action vectors
      are equal / all such pairs (the pair is adjacent in the step list, invalid steps break it).
    - `nonfinal_steps_with_shown_feedback`: steps other than an episode's last that have a non-empty
      `shown_feedback` / all non-final steps.
    - `next_action_opens_after_close_*`: among valid pairs whose first action closes the gripper
      (g > 0), the second action has g <= 0, split by whether the feedback shown after the first action
      contains "closed with nothing" (`_with_closed_sentence`) or not (`_without_closed_sentence`).
    - `episodes_with_valid_g_below_0`: episodes with at least one valid action with g < 0 / episodes.
    - `logged_steps`: number of steps / number of episodes.
    """
    out = []
    for k in sorted(groups, key=gkey):
        stage, job, model, task, label = k
        eps = groups[k]
        c = defaultdict(int)
        for e in eps:
            steps = e["st"]["steps"]
            c["logged_steps"] += len(steps)
            c["episodes"] += 1
            if any(s.get("action_valid", True) and float(s["action"][3]) < 0 for s in steps):
                c["g_below_0"] += 1
            for i, s in enumerate(steps[:-1]):
                c["nonfinal"] += 1
                c["nonfinal_fb"] += 1 if s.get("shown_feedback") else 0
            for a, b in zip(steps, steps[1:]):
                if not (a.get("action_valid", True) and b.get("action_valid", True)):
                    continue
                c["pairs"] += 1
                c["pairs_same"] += 1 if a["action"] == b["action"] else 0
                if float(a["action"][3]) > 0:
                    key = "with" if CLOSED_EMPTY_TEXT in (a.get("shown_feedback") or "") else "without"
                    c["close_" + key] += 1
                    c["open_" + key] += 1 if float(b["action"][3]) <= 0 else 0
        base = {"stage": stage, "model": model, "task": task, "label": label}
        for metric, num, den in [
            ("adjacent_valid_actions_identical", c["pairs_same"], c["pairs"]),
            ("nonfinal_steps_with_shown_feedback", c["nonfinal_fb"], c["nonfinal"]),
            ("next_action_opens_after_close_with_closed_sentence", c["open_with"], c["close_with"]),
            ("next_action_opens_after_close_without_closed_sentence", c["open_without"], c["close_without"]),
            ("episodes_with_valid_g_below_0", c["g_below_0"], c["episodes"]),
            ("logged_steps", c["logged_steps"], c["episodes"]),
        ]:
            out.append({**base, "metric": metric, "numerator": num, "denominator": den})
    return out


CELLS_COLS = [
    "stage", "job", "model", "task", "label", "raw_label", "n", "successes", "success_rate", "cp95_low",
    "cp95_high", "clean_successes", "episodes_with_invalid", "invalid_steps", "episodes_all_invalid",
    "retry_steps", "mean_steps", "max_prompt_tokens",
]  # fmt: skip
INSTANCES_COLS = [
    "stage", "model", "task", "seed", "label", "success", "clean_success", "num_steps",
    "first_success_step", "invalid_actions", "first_valid_gripper",
]  # fmt: skip
PAIRED_COLS = [
    "stage", "status", "model", "task", "metric", "first", "second", "role", "n", "both", "only_first",
    "only_second", "neither", "p_exact_two_sided", "direction",
]  # fmt: skip
BEHAVIOUR_COLS = [
    "stage", "model", "task", "label", "n", "episodes_with_valid_action", "first_valid_action_closes_gripper",
    "failed_episodes", "failed_puck_never_moved", "failed_pushed_away", "failed_other", "failed_unparsed",
    "episodes_hand_never_below_z",
]  # fmt: skip


NOTES_COLS = ["stage", "model", "task", "label", "metric", "numerator", "denominator"]


def render_tables(t: dict) -> dict[str, str]:
    cells_rows = []
    for c in t["cells"]:
        cells_rows.append(
            [c["stage"], c["job"], c["model"], c["task"], c["label"], c["raw_label"], c["n"], c["successes"],
             f4(c["success_rate"]), f4(c["cp_low"]), f4(c["cp_high"]), c["clean_successes"],
             c["episodes_with_invalid"], c["invalid_steps"], c["episodes_all_invalid"], c["retry_steps"],
             "%.3f" % c["mean_steps"], c["max_prompt_tokens"]]
        )  # fmt: skip
    inst_rows = []
    for i in t["instances"]:
        g = i["first_valid_gripper"]
        inst_rows.append(
            [i["stage"], i["model"], i["task"], i["seed"], i["label"], i["success"], i["clean_success"],
             i["num_steps"], i["first_success_step"], i["invalid_actions"], None if g is None else "%.4f" % g]
        )  # fmt: skip
    paired_rows = [[p[c] for c in PAIRED_COLS] for p in t["paired"]]
    beh_rows = [[b.get(c) for c in BEHAVIOUR_COLS] for b in t["behaviour"]]
    notes_rows = [[n[c] for c in NOTES_COLS] for n in t["notes"]]
    return {
        "tables/episode_notes.csv": csv_text(NOTES_COLS, notes_rows),
        "tables/cells.csv": csv_text(CELLS_COLS, cells_rows),
        "tables/instances.csv": csv_text(INSTANCES_COLS, inst_rows),
        "tables/paired_tests.csv": csv_text(PAIRED_COLS, paired_rows),
        "tables/behaviour.csv": csv_text(BEHAVIOUR_COLS, beh_rows),
    }


# --------------------------------------------------------------------------------------
# SVG helpers (hand-written, no libraries)
# --------------------------------------------------------------------------------------


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def n1(x: float) -> str:
    s = "%.1f" % x
    return s[:-2] if s.endswith(".0") else s


class Svg:
    def __init__(self, w: int, h: int, title: str, desc: str):
        self.w, self.h = w, h
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'role="img" aria-labelledby="t d" font-family="{FONT}">',
            f"<title id=\"t\">{esc(title)}</title>",
            f"<desc id=\"d\">{esc(desc)}</desc>",
            f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>',
        ]

    def text(self, x, y, s, size=12, fill=INK, anchor="start", weight="normal", rotate=None):
        tr = f' transform="rotate({rotate} {n1(x)} {n1(y)})"' if rotate is not None else ""
        self.parts.append(
            f'<text x="{n1(x)}" y="{n1(y)}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{tr}>{esc(s)}</text>'
        )

    def line(self, x1, y1, x2, y2, stroke=GRID, width=1):
        self.parts.append(
            f'<line x1="{n1(x1)}" y1="{n1(y1)}" x2="{n1(x2)}" y2="{n1(y2)}" stroke="{stroke}" stroke-width="{width}"/>'
        )

    def rect(self, x, y, w, h, fill, opacity=None):
        op = f' fill-opacity="{opacity}"' if opacity is not None else ""
        self.parts.append(f'<rect x="{n1(x)}" y="{n1(y)}" width="{n1(w)}" height="{n1(h)}" fill="{fill}"{op}/>')

    def path(self, d, fill, opacity=None):
        op = f' fill-opacity="{opacity}"' if opacity is not None else ""
        self.parts.append(f'<path d="{d}" fill="{fill}"{op}/>')

    def finish(self) -> str:
        return "\n".join(self.parts + ["</svg>"]) + "\n"


def col_path(x, y_top, w, h, r=4):
    """Column growing from the baseline (y_top + h): rounded top corners, square bottom."""
    r = min(r, h / 2, w / 2)
    y_bot = y_top + h
    return (
        f"M{n1(x)} {n1(y_bot)}V{n1(y_top + r)}Q{n1(x)} {n1(y_top)} {n1(x + r)} {n1(y_top)}"
        f"H{n1(x + w - r)}Q{n1(x + w)} {n1(y_top)} {n1(x + w)} {n1(y_top + r)}V{n1(y_bot)}Z"
    )


def hbar_path(x0, y, length, thick, direction, r=4):
    """Horizontal bar growing from x0 (square) to the data end (rounded). direction=+1 right, -1 left."""
    r = min(r, length / 2, thick / 2)
    x1 = x0 + direction * length
    xr = x1 - direction * r
    return (
        f"M{n1(x0)} {n1(y)}H{n1(xr)}Q{n1(x1)} {n1(y)} {n1(x1)} {n1(y + r)}V{n1(y + thick - r)}"
        f"Q{n1(x1)} {n1(y + thick)} {n1(xr)} {n1(y + thick)}H{n1(x0)}Z"
    )


def pct(x: float) -> str:
    return "%d%%" % round(x * 100)


def legend_row(svg: Svg, x, y, labels: list[str], gap=210):
    for i, lab in enumerate(labels):
        svg.rect(x + i * gap, y - 10, 12, 12, COLORS[lab])
        svg.text(x + i * gap + 18, y, LABEL_TEXT[lab], 12, INK)


def success_panel(svg: Svg, x, y, w, h, title, cells, label_order, sub_text):
    """One panel of columns with CP whiskers. cells: label -> cell dict."""
    left, top = x + 46, y + 40
    pw, ph = w - 56, h - 40 - 40
    svg.text(x, y + 14, title, 14, INK, weight="bold")
    svg.text(x, y + 30, sub_text, 11, INK2)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        yy = top + ph * (1 - v)
        svg.line(left, yy, left + pw, yy, GRID if v else AXIS)
        svg.text(left - 6, yy + 4, "%d%%" % round(v * 100), 11, INK2, anchor="end")
    label_order = [lab for lab in label_order if lab in cells]
    slot = pw / max(len(label_order), 1)
    for i, lab in enumerate(label_order):
        c = cells[lab]
        cx = left + slot * (i + 0.5)
        bw = 24
        h_bar = ph * c["success_rate"]
        if h_bar > 0:
            svg.path(col_path(cx - bw / 2, top + ph - h_bar, bw, h_bar), COLORS[lab])
        yl, yh = top + ph * (1 - c["cp_low"]), top + ph * (1 - c["cp_high"])
        svg.line(cx, yl, cx, yh, INK, 1.5)
        svg.line(cx - 5, yl, cx + 5, yl, INK, 1.5)
        svg.line(cx - 5, yh, cx + 5, yh, INK, 1.5)
        svg.text(cx, yh - 18, pct(c["success_rate"]), 12, INK, anchor="middle", weight="bold")
        svg.text(cx, yh - 6, "%d/%d" % (c["successes"], c["n"]), 11, INK2, anchor="middle")
        svg.text(cx, top + ph + 16, lab, 12, INK, anchor="middle")
    svg.text(left + pw / 2, top + ph + 34, "condition", 11, INK2, anchor="middle")
    svg.text(x + 8, top + ph / 2, "success rate", 11, INK2, anchor="middle", rotate=-90)


def get_cell(tables, stage, model, task):
    return {c["label"]: c for c in tables["cells"] if (c["stage"], c["model"], c["task"]) == (stage, model, task)}


def fig_success_by_condition(tables) -> str:
    svg = Svg(
        880, 470,
        "Stage 2 success rate by condition, 27B agent",
        "Success rate with exact 95% Clopper-Pearson intervals for conditions A, B, R and C on Pick-place "
        "and A, B, C on Push; 50 instances per cell.",
    )  # fmt: skip
    svg.text(24, 28, "Stage 2: success rate by condition (27B agent, 50 instances per cell)", 16, INK, weight="bold")
    svg.text(24, 48, "Confirmatory run, make seed 44040. Whiskers: exact Clopper-Pearson 95% interval.", 12, INK2)
    legend_row(svg, 24, 74, ["A", "B", "R", "C"], gap=205)
    pp = get_cell(tables, "s2", "27b", "pick-place")
    pu = get_cell(tables, "s2", "27b", "push")
    success_panel(svg, 24, 96, 440, 330, "Pick-place", pp, ["A", "B", "R", "C"], "n = 50 per condition")
    success_panel(svg, 484, 96, 380, 330, "Push", pu, ["A", "B", "C"], "n = 50 per condition (no R run)")
    svg.text(24, 452, "Agent: Qwen3.8-27B-FP8, thinking off, temperature 0, at most 30 steps. 1.7B agent: 0/50 in every cell (not shown).", 11, INK2)
    return svg.finish()


def fig_paired_discordance(tables) -> str:
    rows = [p for p in tables["paired"] if p["stage"] == "s2" and p["model"] == "27b"]
    groups = [("Pick-place", [r for r in rows if r["task"] == "pick-place"]), ("Push", [r for r in rows if r["task"] == "push"])]
    row_h, head_h = 34, 30
    top = 120
    n_rows = sum(len(g[1]) for g in groups)
    height = top + n_rows * row_h + len(groups) * head_h + 90
    half = 250
    cx = 190 + half + 40
    svg = Svg(
        cx + half + 260, height,
        "Stage 2 discordant pairs between conditions, 27B agent",
        "For each pre-registered comparison, the number of instances where only the first or only the second "
        "condition succeeded, with exact McNemar p values.",
    )  # fmt: skip
    svg.text(24, 28, "Stage 2: instances where exactly one of two conditions succeeded (27B agent)", 16, INK, weight="bold")
    svg.text(24, 48, "Paired on the same 50 instances per task. Right: only the first-named condition succeeded. Left: only the second.", 12, INK2)
    svg.text(24, 66, "p: exact two-sided McNemar test on these discordant pairs; no multiplicity correction except the fixed order of the primary tests.", 12, INK2)
    svg.text(cx - 8, top - 10, "only second succeeds", 12, INK2, anchor="end")
    svg.text(cx + 8, top - 10, "only first succeeds", 12, INK2)
    vmax = 30
    scale = half / vmax
    y = top
    for name, grp in groups:
        svg.text(24, y + 18, name, 13, INK, weight="bold")
        y += head_h
        for r in grp:
            by = y + (row_h - 18) / 2
            first, second = r["first"], r["second"]
            of, os_ = r["only_first"], r["only_second"]
            svg.text(24, y + row_h / 2 + 4, f"{first} vs {second}   (n = {r['n']})", 12, INK)
            if of:
                svg.path(hbar_path(cx, by, of * scale, 18, +1), COLORS[first])
            if os_:
                svg.path(hbar_path(cx, by, os_ * scale, 18, -1), COLORS[second])
            svg.text(cx + of * scale + 6, y + row_h / 2 + 4, f"only {first} {of}", 12, INK)
            svg.text(cx - os_ * scale - 6, y + row_h / 2 + 4, f"only {second} {os_}", 12, INK, anchor="end")
            svg.text(cx + half + 110, y + row_h / 2 + 4, "p = " + r["p_exact_two_sided"], 12, INK)
            y += row_h
    svg.line(cx, top + 4, cx, y + 2, AXIS, 1)
    for v in range(-vmax, vmax + 1, 10):
        xx = cx + v * scale
        svg.line(xx, y + 2, xx, y + 7, AXIS, 1)
        svg.text(xx, y + 21, str(abs(v)), 11, INK2, anchor="middle")
    svg.line(cx - half, y + 2, cx + half, y + 2, AXIS, 1)
    svg.text(cx, y + 40, "number of instances", 11, INK2, anchor="middle")
    svg.text(24, y + 66, "All 1.7B comparisons (C vs A, B vs A, per task and pooled) have 0 discordant pairs: every 1.7B cell is 0/50.", 11, INK2)
    return svg.finish()


def fig_pilot_vs_confirmatory(tables) -> str:
    svg = Svg(
        960, 500,
        "Pilot versus confirmatory success rate, 27B agent",
        "Success rate per condition in stage 1 (pilot, 30 instances) next to stage 2 (confirmatory, 50 instances) "
        "for Pick-place and Push, with exact 95% Clopper-Pearson whiskers.",
    )  # fmt: skip
    svg.text(24, 28, "Pilot (stage 1) next to confirmatory (stage 2): success rate by condition, 27B agent", 16, INK, weight="bold")
    svg.text(24, 48, "Light bars: stage 1, make seed 14040, n = 30 (the hint and G1 were written looking at these). Solid bars: stage 2, make seed 44040, n = 50.", 12, INK2)
    legend_row(svg, 24, 74, ["A", "B", "R", "C"], gap=205)
    panels = [("Pick-place", "pick-place", ["A", "B", "R", "C"], 24, 470), ("Push", "push", ["A", "B", "C"], 520, 420)]
    for title, task, labs, px, pw_total in panels:
        s1 = get_cell(tables, "s1", "27b", task)
        s2 = get_cell(tables, "s2", "27b", task)
        labs = [lab for lab in labs if lab in s1 and lab in s2]
        py = 96
        left, top = px + 46, py + 56
        pw, ph = pw_total - 56, 240
        svg.text(px, py + 14, title, 14, INK, weight="bold")
        for v in (0, 0.25, 0.5, 0.75, 1.0):
            yy = top + ph * (1 - v)
            svg.line(left, yy, left + pw, yy, GRID if v else AXIS)
            svg.text(left - 6, yy + 4, "%d%%" % round(v * 100), 11, INK2, anchor="end")
        slot = pw / max(len(labs), 1)
        for i, lab in enumerate(labs):
            gx = left + slot * (i + 0.5)
            for j, (cells, opacity) in enumerate(((s1, 0.4), (s2, None))):
                c = cells[lab]
                cx = gx + (-22 if j == 0 else 22)
                hb = ph * c["success_rate"]
                if hb > 0:
                    svg.path(col_path(cx - 12, top + ph - hb, 24, hb), COLORS[lab], opacity)
                yl, yh = top + ph * (1 - c["cp_low"]), top + ph * (1 - c["cp_high"])
                svg.line(cx, yl, cx, yh, INK, 1.5)
                svg.line(cx - 4, yl, cx + 4, yl, INK, 1.5)
                svg.line(cx - 4, yh, cx + 4, yh, INK, 1.5)
                svg.text(cx, yh - 18, pct(c["success_rate"]), 11, INK, anchor="middle", weight="bold")
                svg.text(cx, yh - 6, "%d/%d" % (c["successes"], c["n"]), 10, INK2, anchor="middle")
            svg.text(gx, top + ph + 16, lab, 12, INK, anchor="middle")
        svg.text(left + pw / 2, top + ph + 34, "condition", 11, INK2, anchor="middle")
        svg.text(px + 8, top + ph / 2, "success rate", 11, INK2, anchor="middle", rotate=-90)
    svg.text(24, 462, "Stage 1 calls condition A \"A2\". Stage 1 R used the short reminder, stage 2 R the mid-length one (Pick-place only).", 11, INK2)
    svg.text(24, 480, "The stage 1 and stage 2 instance sets differ; compare rates, not instances.", 11, INK2)
    return svg.finish()


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------


def build_outputs(runs_root: Path) -> tuple[dict[str, str], list[str]]:
    files = discover_cell_files(runs_root)
    if not files:
        raise SystemExit(f"no cell files found under {runs_root}")
    episodes = load_episodes(files)
    tables = build_tables(episodes)

    warnings = []
    for ep in episodes:
        st = ep["st"]
        if st["invalid_steps"] != st["invalid_actions"]:
            warnings.append(
                f"{ep['job']} {ep['model']}/{ep['task']}/{ep['raw_label']} seed {ep['row']['seed']}: "
                f"invalid steps {st['invalid_steps']} != row invalid_actions {st['invalid_actions']}"
            )
    seen = defaultdict(int)
    for ep in episodes:
        seen[(ep["job"], ep["model"], ep["task"], ep["label"], ep["row"]["seed"])] += 1
    for k, v in sorted(seen.items()):
        if v > 1:
            warnings.append(f"duplicate episode {k}: {v} rows")

    out = render_tables(tables)
    out["tables/raw_files.sha256"] = "".join(
        f"{sha256_file(f['path'])}  {f['rel']}\n" for f in sorted(files, key=lambda d: d["rel"])
    )
    out["figures/success_by_condition.svg"] = fig_success_by_condition(tables)
    out["figures/paired_discordance.svg"] = fig_paired_discordance(tables)
    out["figures/pilot_vs_confirmatory.svg"] = fig_pilot_vs_confirmatory(tables)
    return out, warnings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-root", required=True, type=Path, help="directory holding the job folders")
    ap.add_argument("--out", required=True, type=Path, help="output directory, e.g. results/g1-batch")
    ap.add_argument("--check", action="store_true", help="recompute and fail if committed outputs differ")
    args = ap.parse_args(argv)

    outputs, warnings = build_outputs(args.runs_root)
    for w in warnings:
        print("warning:", w, file=sys.stderr)

    if args.check:
        bad = []
        for rel, text in sorted(outputs.items()):
            path = args.out / rel
            if not path.is_file() or path.read_bytes() != text.encode("utf-8"):
                bad.append(rel)
        if bad:
            for rel in bad:
                print("DIFFERS or missing:", rel, file=sys.stderr)
            return 1
        print(f"check OK: {len(outputs)} files match under {args.out}")
        return 0

    for rel, text in sorted(outputs.items()):
        path = args.out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(text.encode("utf-8"))
    print(f"wrote {len(outputs)} files under {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
