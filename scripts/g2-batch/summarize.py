#!/usr/bin/env python3
"""Summary layer for the G2 batch results (LLF-Bench MetaWorld Push, Qwen3.8-27B-FP8).

Reads the raw per-episode records of the three G2 batch jobs (one pilot, two formal) and writes small,
deterministic summary tables and hand-written SVG figures. Standard library only (Python 3.11+).

    python scripts/g2-batch/summarize.py --runs-root <dir with the job folders> --out results/g2-batch
    python scripts/g2-batch/summarize.py --runs-root <dir with the job folders> --out results/g2-batch --check

See scripts/g2-batch/README.md for the column definitions and the behaviour counts.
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
from decimal import ROUND_HALF_UP, Context, Decimal, localcontext
from fractions import Fraction
from pathlib import Path

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

JOB_RE = re.compile(r"^(p|f\d+)-27b-push-(\d+)$")
LABEL_ORDER = ["B", "R", "C1", "C2"]
ALPHA = 0.05
Z95 = 1.959963984540054
HORIZON = 30  # outer steps of one episode
BEYOND_PREFIX = "Measured along the straight line from the object to the goal"
BEYOND_MIN = 40  # thousandths: the hand is at least 0.040 beyond the object
BEYOND_SILENT_L2 = 100  # thousandths squared: object closer than 0.010 to the goal is silent
POOLED = "formal-pooled"

# Registered comparisons on the pooled formal pairs: (first, second, role, registered_as).
# The registered orientation is "C2 vs B", "C2 vs R"; the rest are written with the later-listed
# condition first so that a positive difference reads "more successes with the newer addition".
REGISTERED_PAIRS = [
    ("C2", "B", "primary-1", "primary step 1"),
    ("C2", "R", "primary-2", "primary step 2"),
    ("C2", "C1", "descriptive", "exploratory E1"),
    ("C1", "B", "descriptive", "exploratory E2 (the 100 new pairs only)"),
    ("R", "B", "descriptive", "exploratory E3, always computed"),
    ("C1", "R", "descriptive", "not in the registered list"),
]
PILOT_PAIRS = [("C2", "B", "pilot", "pilot, counts only")]

# One fixed colour per condition (categorical slots of a colourblind-checked palette; every mark
# also carries a direct value label because some hues are below 3:1 contrast on white).
COLORS = {"B": "#f47230", "R": "#00b894", "C1": "#f2a600", "C2": "#257de0"}
LABEL_TEXT = {
    "B": "B  hint only",
    "R": "R  hint + fixed reminder",
    "C1": "C1  hint + G1",
    "C2": "C2  hint + G2",
}
INK = "#191919"
INK2 = "#5c5c5c"
GRID = "#e3e3e3"
AXIS = "#b5b5b5"
FONT = "Helvetica, Arial, sans-serif"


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


def wilson(x: int, n: int) -> tuple[float, float]:
    """Wilson score limits (95 percent) of x out of n."""
    if n == 0:
        return (0.0, 1.0)
    p = x / n
    root = Z95 * math.sqrt(Z95 * Z95 + 4 * n * p * (1 - p))
    denom = 2 * (n + Z95 * Z95)
    return ((2 * n * p + Z95 * Z95 - root) / denom, (2 * n * p + Z95 * Z95 + root) / denom)


def newcombe10(a: int, b: int, c: int, d: int):
    """Paired Newcombe interval, method 10 (Wilson limits combined with phi), exactly as the registered
    analysis script computes it. The continuity correction of the numerator of phi applies only when the
    numerator is positive: C > n/2 gives C - n/2; 0 <= C <= n/2 gives 0; C < 0 is unchanged; phi = 0 when
    any marginal is 0. a both succeed, b only the first, c only the second, d neither. Returns
    (delta, lower, upper) with delta = first rate minus second rate; (None, None, None) without pairs."""
    n = a + b + c + d
    if n == 0:
        return (None, None, None)
    p1, p2 = (a + b) / n, (a + c) / n
    delta = p1 - p2
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    big_a = (a + b) * (c + d) * (a + c) * (b + d)
    corr = a * d - b * c
    half = n / 2
    if corr > half:
        corr -= half
    elif corr >= 0:
        corr = 0
    phi = 0.0 if big_a == 0 else corr / math.sqrt(big_a)
    lower = delta - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    upper = delta + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return (delta, lower, upper)


def fmt_p(p: float) -> str:
    return "%.4g" % p


def f4(x: float) -> str:
    return "%.4f" % x


# --------------------------------------------------------------------------------------
# G2 geometry (the BEYOND condition, G2-SPEC section G2-3), integer thousandths only
# --------------------------------------------------------------------------------------

_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_CTX = Context(prec=1000)


def thousandths(text: str) -> int:
    """Integer thousandths of a printed number, half away from zero, in a 1000-digit decimal context."""
    with localcontext(_CTX):
        return int((Decimal(text) * 1000).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def parse_positions(text):
    """{'hand', 'obj', 'goal'} -> (x, y, z) in thousandths from an observation text, or None when the
    text is not a JSON object or a position does not hold exactly three numbers."""
    try:
        obj = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        return None
    if not isinstance(obj, dict):
        return None
    out = {}
    for name, key in (("hand", "hand_pos"), ("obj", "puck_pos"), ("goal", "goal_pos")):
        if key not in obj:
            return None
        value = obj[key]
        found = _NUM_RE.findall(value if isinstance(value, str) else str(value))
        if len(found) != 3:
            return None
        try:
            out[name] = tuple(thousandths(s) for s in found)
        except ArithmeticError:
            return None
    return out


def beyond_condition_holds(obs_text) -> bool | None:
    """True when the hand is at least 0.040 further toward the goal than the object, measured along the
    object-to-goal line in the horizontal plane (silent when the object is closer than 0.010 to the goal).
    None when a position cannot be read. Same integer test as G2-SPEC G2-3."""
    pos = parse_positions(obs_text)
    if pos is None:
        return None
    hand, obj, goal = pos["hand"], pos["obj"], pos["goal"]
    ux, uy = goal[0] - obj[0], goal[1] - obj[1]
    vx, vy = hand[0] - obj[0], hand[1] - obj[1]
    l2 = ux * ux + uy * uy
    if l2 < BEYOND_SILENT_L2:
        return False
    p = ux * vx + uy * vy
    return p >= 0 and p * p >= BEYOND_MIN * BEYOND_MIN * l2


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def label_key(label: str) -> int:
    return LABEL_ORDER.index(label) if label in LABEL_ORDER else len(LABEL_ORDER)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_files(runs_root: Path) -> list[dict]:
    """The job folders under runs_root and their raw files: config.json and every cell jsonl
    cells/27b/push/<label>/g<k>.jsonl. Smoke-test folders, logs and report files are not read."""
    jobs = []
    for job_dir in sorted(p for p in runs_root.iterdir() if p.is_dir() and JOB_RE.match(p.name)):
        m = JOB_RE.match(job_dir.name)
        config_path = job_dir / "config.json"
        if not config_path.is_file():
            raise SystemExit(f"{job_dir.name}: config.json missing")
        with open(config_path, "r", encoding="utf-8") as fh:
            config = json.load(fh)
        cells = []
        for path in sorted((job_dir / "cells" / "27b" / "push").glob("*/g*.jsonl")):
            if not re.fullmatch(r"g\d+\.jsonl", path.name):
                continue
            cells.append({"path": path, "label": path.parent.name, "rel": path.relative_to(runs_root).as_posix()})
        jobs.append(
            {
                "job": job_dir.name,
                "stage": "pilot" if m.group(1) == "p" else "formal",
                "slurm_id": int(m.group(2)),
                "make_seed": int(config["make_seed"]),
                "config_path": config_path,
                "config_rel": config_path.relative_to(runs_root).as_posix(),
                "cells": cells,
            }
        )
    return jobs


def load_episodes(jobs: list[dict]) -> list[dict]:
    episodes = []
    for job in jobs:
        rows = []
        for cell in job["cells"]:
            with open(cell["path"], "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        rows.append((cell["label"], json.loads(line)))
        # the instance index is the rank of the instance seed among the job's distinct seeds
        seeds = sorted({row["seed"] for _, row in rows})
        index = {s: i for i, s in enumerate(seeds)}
        for label, row in rows:
            episodes.append(
                {
                    "job": job["job"],
                    "stage": job["stage"],
                    "make_seed": job["make_seed"],
                    "label": label,
                    "instance": index[row["seed"]],
                    "row": row,
                }
            )
    return episodes


# --------------------------------------------------------------------------------------
# Per-episode derived values
# --------------------------------------------------------------------------------------


def episode_stats(ep: dict) -> dict:
    row = ep["row"]
    steps = row.get("steps") or []
    errored = row.get("errored") is True or bool(row.get("error"))
    random_steps = sum(1 for s in steps if s.get("action_valid") is False)
    prompt_tokens = [u.get("prompt_tokens", 0) for s in steps for u in (s.get("llm_usage") or [])]
    success = row.get("success") is True and not errored
    return {
        "success": success,
        "errored": errored,
        "num_steps": int(row["num_steps"]),
        "first_success_step": row.get("first_success_step"),
        "random_steps": random_steps,
        "max_prompt_tokens": max(prompt_tokens) if prompt_tokens else 0,
        "steps": steps,
    }


def read_steps(st: dict) -> list[dict]:
    """Steps 1 to T-1 of an episode: the steps whose feedback the agent reads (the feedback of the last
    step is computed and logged, but no action follows it)."""
    return st["steps"][:-1]


def shows_beyond(step: dict) -> bool:
    return BEYOND_PREFIX in (step.get("shown_feedback") or "")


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


def scopes_of(episodes: list[dict]) -> list[tuple[str, list[dict]]]:
    """Analysis scopes in a fixed order: each job (pilot first, then formal by make seed), then the
    pooled formal jobs. Each scope is (name, episodes)."""
    jobs = sorted({(e["stage"] != "pilot", e["make_seed"], e["job"]) for e in episodes})
    out = [(job, [e for e in episodes if e["job"] == job]) for _, _, job in jobs]
    formal = [e for e in episodes if e["stage"] == "formal"]
    if len({e["job"] for e in formal}) > 1:
        out.append((POOLED, formal))
    return out


def instance_key(ep: dict) -> tuple[int, int]:
    return (ep["make_seed"], ep["instance"])


def build_cells(episodes: list[dict]) -> list[dict]:
    rows = []
    for scope, eps in scopes_of(episodes):
        by_label = defaultdict(list)
        for e in eps:
            by_label[e["label"]].append(e)
        seeds = sorted({e["make_seed"] for e in eps})
        stage = eps[0]["stage"]
        for label in sorted(by_label, key=label_key):
            es = by_label[label]
            n = len(es)
            succ = sum(e["st"]["success"] for e in es)
            lo, hi = clopper_pearson(succ, n)
            rows.append(
                {
                    "scope": scope,
                    "stage": stage,
                    "make_seed": "+".join(str(s) for s in seeds),
                    "label": label,
                    "n": n,
                    "successes": succ,
                    "success_rate": succ / n,
                    "cp95_low": lo,
                    "cp95_high": hi,
                    "errored_episodes": sum(e["st"]["errored"] for e in es),
                    "episodes_with_random_action": sum(1 for e in es if e["st"]["random_steps"] > 0),
                    "random_steps": sum(e["st"]["random_steps"] for e in es),
                    "mean_steps": sum(e["st"]["num_steps"] for e in es) / n,
                    "max_prompt_tokens": max(e["st"]["max_prompt_tokens"] for e in es),
                }
            )
    return rows


def build_instances(episodes: list[dict]) -> list[dict]:
    out = []
    for ep in sorted(episodes, key=lambda e: (e["stage"] != "pilot", e["make_seed"], e["instance"], label_key(e["label"]))):
        st = ep["st"]
        out.append(
            {
                "job": ep["job"],
                "stage": ep["stage"],
                "make_seed": ep["make_seed"],
                "instance": ep["instance"],
                "seed": ep["row"]["seed"],
                "label": ep["label"],
                "success": int(st["success"]),
                "num_steps": st["num_steps"],
                "first_success_step": st["first_success_step"],
                "random_steps": st["random_steps"],
                "errored": int(st["errored"]),
            }
        )
    return out


def pair_counts(first: dict, second: dict) -> dict | None:
    """2x2 counts over the instances present in both conditions (keyed by (make seed, instance))."""
    keys = sorted(set(first) & set(second))
    if not keys:
        return None
    a = sum(1 for k in keys if first[k] and second[k])
    b = sum(1 for k in keys if first[k] and not second[k])
    c = sum(1 for k in keys if second[k] and not first[k])
    d = sum(1 for k in keys if not first[k] and not second[k])
    return {"n": len(keys), "a": a, "b": b, "c": c, "d": d}


def build_paired(episodes: list[dict]) -> list[dict]:
    out = []
    primary1_passes = None
    for scope, eps in scopes_of(episodes):
        flags = defaultdict(dict)  # label -> key -> success
        for e in eps:
            flags[e["label"]][instance_key(e)] = e["st"]["success"]
        stage = eps[0]["stage"]
        pooled = scope == POOLED
        pairs = PILOT_PAIRS if stage == "pilot" else REGISTERED_PAIRS
        for first, second, role, registered_as in pairs:
            if first not in flags or second not in flags:
                continue
            cnt = pair_counts(flags[first], flags[second])
            if cnt is None:
                continue
            a, b, c, d = cnt["a"], cnt["b"], cnt["c"], cnt["d"]
            if stage == "formal" and not pooled:
                # a per-make-seed row is only reported, never tested, whatever the pooled role is
                role, registered_as = "descriptive", registered_as + ", per make seed"
            rec = {
                "scope": scope,
                "make_seed": "pooled" if pooled else next(iter(eps))["make_seed"],
                "role": role,
                "registered_as": registered_as,
                "first": first,
                "second": second,
                "n": cnt["n"],
                "both": a,
                "only_first": b,
                "only_second": c,
                "neither": d,
                "difference": None,
                "diff_ci95_low": None,
                "diff_ci95_high": None,
                "p_exact_two_sided": None,
                "test_status": "",
                "direction": "first" if b > c else "second" if c > b else "tie",
            }
            if stage == "pilot":
                rec["test_status"] = "pilot, not a result"
            else:
                delta, lo, hi = newcombe10(a, b, c, d)
                rec.update({"difference": delta, "diff_ci95_low": lo, "diff_ci95_high": hi})
                if not pooled:
                    rec["test_status"] = "not tested (per make seed)"
                elif role == "primary-2":
                    if primary1_passes:
                        rec["p_exact_two_sided"] = fmt_p(mcnemar_exact_p(b, c))
                        rec["test_status"] = "tested (step 1 passed)"
                    else:
                        rec["test_status"] = "not tested (step 1 did not pass)"
                else:
                    p = mcnemar_exact_p(b, c)
                    rec["p_exact_two_sided"] = fmt_p(p)
                    rec["test_status"] = "tested" if role == "primary-1" else "uncorrected, exploratory"
                    if role == "primary-1":
                        primary1_passes = p < ALPHA and b > c
            out.append(rec)
    return out


def build_behaviour(episodes: list[dict]) -> list[dict]:
    """Counts with a precise definition (scripts/g2-batch/README.md). Each row is numerator / denominator."""
    out = []
    for scope, eps in scopes_of(episodes):
        by_label = defaultdict(list)
        for e in eps:
            by_label[e["label"]].append(e)
        for label in sorted(by_label, key=label_key):
            es = by_label[label]
            c = defaultdict(int)
            for e in es:
                st = e["st"]
                ok = st["success"]
                rs = read_steps(st)
                shown = [shows_beyond(s) for s in rs]
                holds = [beyond_condition_holds(s.get("observation")) is True for s in rs]
                c["episodes"] += 1
                c["success_episodes"] += ok
                c["failed_episodes"] += not ok
                c["read_steps"] += len(rs)
                c["read_steps_success"] += len(rs) if ok else 0
                c["read_steps_failure"] += 0 if ok else len(rs)
                c["nonempty"] += sum(1 for s in rs if s.get("shown_feedback"))
                c["beyond"] += sum(shown)
                c["beyond_success"] += sum(shown) if ok else 0
                c["beyond_failure"] += 0 if ok else sum(shown)
                c["holds"] += sum(holds)
                c["shown_differs"] += sum(1 for x, y in zip(shown, holds) if x != y)
                if any(shown):
                    c["ep_beyond"] += 1
                    c["ep_beyond_success"] += ok
                    c["ep_beyond_failure"] += not ok
                    c["first_beyond_sum"] += shown.index(True) + 1
                if ok and st["first_success_step"] is not None:
                    fs = int(st["first_success_step"])
                    c["succ_within_5"] += fs <= 5
                    c["succ_after_10"] += fs > 10
                    c["succ_steps_sum"] += fs
                    c["succ_counted"] += 1
                if not ok and st["num_steps"] == HORIZON:
                    c["failed_full"] += 1
            rows = [
                ("read_steps", c["read_steps"], c["episodes"]),
                ("read_steps_with_nonempty_feedback", c["nonempty"], c["read_steps"]),
                ("read_steps_with_beyond_sentence", c["beyond"], c["read_steps"]),
                ("read_steps_with_beyond_sentence_in_success_episodes", c["beyond_success"], c["read_steps_success"]),
                ("read_steps_with_beyond_sentence_in_failure_episodes", c["beyond_failure"], c["read_steps_failure"]),
                ("episodes_with_beyond_sentence", c["ep_beyond"], c["episodes"]),
                ("success_episodes_with_beyond_sentence", c["ep_beyond_success"], c["success_episodes"]),
                ("failure_episodes_with_beyond_sentence", c["ep_beyond_failure"], c["failed_episodes"]),
                ("first_beyond_step_sum", c["first_beyond_sum"], c["ep_beyond"]),
                ("read_steps_beyond_condition_holds", c["holds"], c["read_steps"]),
                ("successes_within_5_steps", c["succ_within_5"], c["succ_counted"]),
                ("successes_after_step_10", c["succ_after_10"], c["succ_counted"]),
                ("steps_to_success_sum", c["succ_steps_sum"], c["succ_counted"]),
                ("failed_episodes_with_30_steps", c["failed_full"], c["failed_episodes"]),
            ]
            if label == "C2":
                rows.append(("read_steps_beyond_shown_differs_from_condition", c["shown_differs"], c["read_steps"]))
            for metric, num, den in rows:
                out.append({"scope": scope, "label": label, "metric": metric, "numerator": num, "denominator": den})
    return out


CELLS_COLS = [
    "scope", "stage", "make_seed", "label", "n", "successes", "success_rate", "cp95_low", "cp95_high",
    "errored_episodes", "episodes_with_random_action", "random_steps", "mean_steps", "max_prompt_tokens",
]  # fmt: skip
INSTANCES_COLS = [
    "job", "stage", "make_seed", "instance", "seed", "label", "success", "num_steps", "first_success_step",
    "random_steps", "errored",
]  # fmt: skip
PAIRED_COLS = [
    "scope", "make_seed", "role", "registered_as", "first", "second", "n", "both", "only_first", "only_second",
    "neither", "difference", "diff_ci95_low", "diff_ci95_high", "p_exact_two_sided", "test_status", "direction",
]  # fmt: skip
BEHAVIOUR_COLS = ["scope", "label", "metric", "numerator", "denominator"]


def render_tables(t: dict) -> dict[str, str]:
    cells_rows = [
        [c["scope"], c["stage"], c["make_seed"], c["label"], c["n"], c["successes"], f4(c["success_rate"]),
         f4(c["cp95_low"]), f4(c["cp95_high"]), c["errored_episodes"], c["episodes_with_random_action"],
         c["random_steps"], "%.3f" % c["mean_steps"], c["max_prompt_tokens"]]
        for c in t["cells"]
    ]  # fmt: skip
    inst_rows = [[i[k] for k in INSTANCES_COLS] for i in t["instances"]]
    paired_rows = []
    for p in t["paired"]:
        row = dict(p)
        for k in ("difference", "diff_ci95_low", "diff_ci95_high"):
            row[k] = None if p[k] is None else f4(p[k])
        paired_rows.append([row[k] for k in PAIRED_COLS])
    beh_rows = [[b[k] for k in BEHAVIOUR_COLS] for b in t["behaviour"]]
    return {
        "tables/cells.csv": csv_text(CELLS_COLS, cells_rows),
        "tables/instances.csv": csv_text(INSTANCES_COLS, inst_rows),
        "tables/paired_tests.csv": csv_text(PAIRED_COLS, paired_rows),
        "tables/behaviour.csv": csv_text(BEHAVIOUR_COLS, beh_rows),
    }


def build_tables(episodes: list[dict]) -> dict:
    for ep in episodes:
        ep["st"] = episode_stats(ep)
    return {
        "cells": build_cells(episodes),
        "instances": build_instances(episodes),
        "paired": build_paired(episodes),
        "behaviour": build_behaviour(episodes),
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
            f'<title id="t">{esc(title)}</title>',
            f'<desc id="d">{esc(desc)}</desc>',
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

    def circle(self, cx, cy, r, fill):
        self.parts.append(f'<circle cx="{n1(cx)}" cy="{n1(cy)}" r="{n1(r)}" fill="{fill}"/>')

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


def pct(x: float) -> str:
    return "%d%%" % round(x * 100)


def legend_row(svg: Svg, x, y, labels: list[str], gap=190):
    for i, lab in enumerate(labels):
        svg.rect(x + i * gap, y - 10, 12, 12, COLORS[lab])
        svg.text(x + i * gap + 18, y, LABEL_TEXT[lab], 12, INK)


def rate_panel(svg: Svg, x, y, w, h, title, sub_text, items, ymax=1.0, whiskers=True):
    """Columns for items = [(label, numerator, denominator, low, high)], axis 0..ymax."""
    left, top = x + 46, y + 40
    pw, ph = w - 56, h - 40 - 40
    svg.text(x, y + 14, title, 14, INK, weight="bold")
    svg.text(x, y + 30, sub_text, 11, INK2)
    ticks = [0, 0.25, 0.5, 0.75, 1.0] if ymax == 1.0 else [0, 0.1, 0.2, 0.3, 0.4, 0.5]
    for v in ticks:
        if v > ymax + 1e-9:
            continue
        yy = top + ph * (1 - v / ymax)
        svg.line(left, yy, left + pw, yy, GRID if v else AXIS)
        svg.text(left - 6, yy + 4, "%d%%" % round(v * 100), 11, INK2, anchor="end")
    slot = pw / max(len(items), 1)
    for i, (lab, num, den, lo, hi) in enumerate(items):
        cx = left + slot * (i + 0.5)
        bw = 24
        rate = num / den if den else 0.0
        h_bar = ph * rate / ymax
        if h_bar > 0:
            svg.path(col_path(cx - bw / 2, top + ph - h_bar, bw, h_bar), COLORS[lab])
        yh = top + ph * (1 - rate / ymax)
        if whiskers:
            yl, yh = top + ph * (1 - lo / ymax), top + ph * (1 - hi / ymax)
            svg.line(cx, yl, cx, yh, INK, 1.5)
            svg.line(cx - 5, yl, cx + 5, yl, INK, 1.5)
            svg.line(cx - 5, yh, cx + 5, yh, INK, 1.5)
        svg.text(cx, yh - 18, pct(rate), 12, INK, anchor="middle", weight="bold")
        svg.text(cx, yh - 6, "%d/%d" % (num, den), 11, INK2, anchor="middle")
        svg.text(cx, top + ph + 16, lab, 12, INK, anchor="middle")
    svg.text(left + pw / 2, top + ph + 34, "condition", 11, INK2, anchor="middle")
    svg.text(x + 8, top + ph / 2, "success rate" if whiskers else "share of read steps", 11, INK2, anchor="middle", rotate=-90)


def cells_by_scope(tables, scope):
    return {c["label"]: c for c in tables["cells"] if c["scope"] == scope}


def formal_scopes(tables) -> list[str]:
    order = []
    for c in tables["cells"]:
        if c["stage"] == "formal" and c["scope"] not in order:
            order.append(c["scope"])
    # per-job scopes first (in make-seed order), pooled last; the figure shows pooled first
    pooled = [s for s in order if s == POOLED]
    return pooled + [s for s in order if s != POOLED]


def fig_success_by_condition(tables) -> str:
    scopes = formal_scopes(tables)
    svg = Svg(
        1000, 470,
        "Formal stage success rate by condition, 27B agent, Push",
        "Success rate with exact 95% Clopper-Pearson intervals for conditions B, R, C1 and C2: the pooled 100 "
        "instances and each make seed separately.",
    )  # fmt: skip
    svg.text(24, 28, "Formal stage: success rate by condition (27B agent, Push)", 16, INK, weight="bold")
    svg.text(24, 48, "Each instance was run once under every condition. Whiskers: exact Clopper-Pearson 95% interval.", 12, INK2)
    legend_row(svg, 24, 74, ["B", "R", "C1", "C2"])
    x = 24
    for scope in scopes:
        cells = cells_by_scope(tables, scope)
        items = [(lab, cells[lab]["successes"], cells[lab]["n"], cells[lab]["cp95_low"], cells[lab]["cp95_high"])
                 for lab in LABEL_ORDER if lab in cells]  # fmt: skip
        n = next(iter(cells.values()))["n"]
        seed = next(iter(cells.values()))["make_seed"]
        title = "Pooled, both make seeds" if scope == POOLED else f"Make seed {seed}"
        w = 340 if scope == POOLED else 300
        rate_panel(svg, x, 96, w, 330, title, f"n = {n} per condition", items)
        x += w + 8
    svg.text(24, 452, "Agent: Qwen3.8-27B-FP8, thinking off, temperature 0, at most 30 steps. The pilot (30 instances, B and C2 only) is not shown.", 11, INK2)
    return svg.finish()


def fig_paired_difference(tables) -> str:
    rows = [p for p in tables["paired"] if p["scope"] == POOLED]
    row_h, top = 40, 128
    height = top + len(rows) * row_h + 90
    x0, x1 = 300, 640  # axis from -0.25 to +0.25
    lim = 0.25

    def xp(v):
        return x0 + (v + lim) / (2 * lim) * (x1 - x0)

    svg = Svg(
        1000, height,
        "Paired difference in success rate, formal stage, 27B agent, Push",
        "For each pair of conditions on the 100 pooled instances, the difference in success rate (first minus "
        "second) with the paired Newcombe 95% interval, the discordant pair counts and the exact McNemar p.",
    )  # fmt: skip
    svg.text(24, 28, "Formal stage, 100 pooled pairs: difference in success rate (first minus second)", 16, INK, weight="bold")
    svg.text(24, 48, "Points: difference; whiskers: paired Newcombe 95% interval (method 10). Discordant counts are only-first : only-second.", 12, INK2)
    svg.text(24, 66, "Only the first two rows are registered tests, in fixed order. The registered step 1 did not pass, so step 2 is not tested (no p).", 12, INK2)
    svg.text(24, 84, "The other rows are descriptive and uncorrected for multiple comparisons.", 12, INK2)
    for v in (-0.2, -0.1, 0.0, 0.1, 0.2):
        svg.line(xp(v), top - 10, xp(v), top + len(rows) * row_h, AXIS if v == 0 else GRID)
        svg.text(xp(v), top + len(rows) * row_h + 18, "%+.1f" % v if v else "0", 11, INK2, anchor="middle")
    svg.text(xp(0), top + len(rows) * row_h + 38, "difference in success rate (first minus second)", 11, INK2, anchor="middle")
    for i, p in enumerate(rows):
        y = top + i * row_h + row_h / 2
        name = f"{p['first']} vs {p['second']}"
        tag = {"primary-1": "registered step 1", "primary-2": "registered step 2 (no test)"}.get(p["role"], "descriptive")
        svg.text(24, y - 2, name, 13, INK, weight="bold")
        svg.text(24, y + 13, tag, 11, INK2)
        lo, hi, d = p["diff_ci95_low"], p["diff_ci95_high"], p["difference"]
        svg.line(xp(max(lo, -lim)), y, xp(min(hi, lim)), y, INK, 1.5)
        svg.line(xp(lo), y - 5, xp(lo), y + 5, INK, 1.5)
        svg.line(xp(hi), y - 5, xp(hi), y + 5, INK, 1.5)
        svg.circle(xp(d), y, 5, COLORS[p["first"]])
        ptxt = "p = " + p["p_exact_two_sided"] if p["p_exact_two_sided"] else "no test"
        svg.text(x1 + 24, y - 2, f"{p['only_first']}:{p['only_second']}   {ptxt}", 12, INK)
        svg.text(x1 + 24, y + 13, "%+.3f [%+.3f, %+.3f]" % (d, lo, hi), 11, INK2)
    return svg.finish()


def fig_beyond_condition(tables) -> str:
    beh = {(b["scope"], b["label"], b["metric"]): b for b in tables["behaviour"]}
    labels = [lab for lab in LABEL_ORDER if (POOLED, lab, "read_steps") in beh]
    svg = Svg(
        760, 480,
        "Read steps on which the BEYOND condition holds, by condition",
        "Share of read steps (steps 1 to T-1) at which the hand is at least 0.040 beyond the object toward "
        "the goal, for B, R, C1 and C2, pooled formal stage. Only C2 shows the sentence.",
    )  # fmt: skip
    svg.text(24, 28, "Formal stage: read steps on which the BEYOND condition holds", 16, INK, weight="bold")
    svg.text(24, 48, "Hand at least 0.040 beyond the object toward the goal. Only C2 shows the sentence.", 12, INK2)
    legend_row(svg, 24, 74, ["B", "R", "C1", "C2"], gap=170)
    items = []
    for lab in labels:
        b = beh[(POOLED, lab, "read_steps_beyond_condition_holds")]
        items.append((lab, b["numerator"], b["denominator"], 0.0, 0.0))
    rate_panel(svg, 24, 96, 520, 330, "Pooled, both make seeds", "descriptive; the conditions reach different states", items, ymax=1.0, whiskers=False)
    svg.text(24, 448, "B, R and C1 show nothing; for them the share is what the sentence would have triggered on.", 11, INK2)
    svg.text(24, 464, "Read steps are steps 1 to T-1. The share depends on where the episode goes, so it is not a measure of the feedback.", 11, INK2)
    return svg.finish()


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------


def build_outputs(runs_root: Path) -> tuple[dict[str, str], list[str]]:
    jobs = discover_files(runs_root)
    if not jobs or not any(j["cells"] for j in jobs):
        raise SystemExit(f"no cell files found under {runs_root}")
    episodes = load_episodes(jobs)
    tables = build_tables(episodes)

    warnings = []
    seen = defaultdict(int)
    for ep in episodes:
        seen[(ep["job"], ep["label"], ep["row"]["seed"])] += 1
        if ep["st"]["errored"]:
            warnings.append(
                f"{ep['job']} {ep['label']} seed {ep['row']['seed']}: errored episode; it is counted as a "
                "failure and error classes are not separated"
            )
    for k, v in sorted(seen.items()):
        if v > 1:
            warnings.append(f"duplicate episode {k}: {v} rows")
    per_job = defaultdict(lambda: defaultdict(set))
    for ep in episodes:
        per_job[ep["job"]][ep["label"]].add(ep["row"]["seed"])
    for job, labs in sorted(per_job.items()):
        if len({frozenset(v) for v in labs.values()}) > 1:
            warnings.append(f"{job}: the conditions do not all have the same instances")

    out = render_tables(tables)
    raw = []
    for job in jobs:
        raw.append((job["config_rel"], job["config_path"]))
        raw.extend((c["rel"], c["path"]) for c in job["cells"])
    out["tables/raw_files.sha256"] = "".join(f"{sha256_file(p)}  {rel}\n" for rel, p in sorted(raw))
    out["figures/success_by_condition.svg"] = fig_success_by_condition(tables)
    out["figures/paired_difference.svg"] = fig_paired_difference(tables)
    out["figures/beyond_condition.svg"] = fig_beyond_condition(tables)
    return out, warnings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-root", required=True, type=Path, help="directory holding the three job folders")
    ap.add_argument("--out", required=True, type=Path, help="output directory, e.g. results/g2-batch")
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
