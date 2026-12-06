#!/usr/bin/env python3
"""Summary layer for the multi-task distillation baseline (LLF-Bench MetaWorld).

Reads the raw per-episode records of the two evaluation arms (the distilled student and the
untrained Qwen3-1.7B) and writes small, deterministic summary tables and hand-written SVG
figures. Standard library only (Python 3.11+).

    python scripts/mt-distill/summarize.py --runs-root <dir with base-q17 and expert-mt-q17> --out results/mt-distill
    python scripts/mt-distill/summarize.py --runs-root <dir with base-q17 and expert-mt-q17> --out results/mt-distill --check

The inclusion rules and statistics follow the registered analysis script of the experiment
(mt_distill_report.py): see scripts/mt-distill/README.md for the column definitions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import statistics
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

# --------------------------------------------------------------------------------------
# The plan: tasks, make seeds, instances per cell (the content of mt_distill_split.json)
# --------------------------------------------------------------------------------------

TRAIN_TASKS = ["reach", "button-press-topdown", "faucet-open", "window-open", "door-lock", "plate-slide",
               "coffee-push", "basketball"]  # fmt: skip
HELDOUT_NEAR = ["push", "faucet-close", "window-close", "door-unlock", "button-press"]
HELDOUT_FAR = ["pick-place", "box-close", "dial-turn", "peg-unplug-side", "drawer-close"]
STAGE2_TASKS = ["pick-place", "push"]
MAKE_SEED = {"heldout": 66200, "intask": 66300, "stage2": 44040}  # heldout and intask: base, plus the task index
N_PER_CELL = {"heldout": 30, "intask": 10, "stage2": 50}
ROLE_ORDER = ["heldout", "intask", "stage2"]
# Episodes left out of every table except the row counts of cells.csv and instances.csv: their first
# observation equals the first observation of a training demonstration.
DROP = {("intask", "plate-slide"): (66309, 66315)}
MT1_TASKS = 50  # MetaWorld MT1 pre-builds 50 tasks; the runner picks one per reset seed
HORIZON = 30

ARMS = [("untrained", "base-q17"), ("student", "expert-mt-q17")]  # (label in the tables, folder name)
ARM_DIR = dict(ARMS)

# Errors of a row: the model's input too long, a failure of the feedback program, or any other error that
# is not an LLM request failure are model-side (a failed episode). Every other class is an infrastructure
# failure: the cell is not accepted.
CONDITION_ERROR_CLASSES = ("too_long", "g1_error", "other_condition")

# Object-position key of the first observation, per task (used by the behaviour counts only).
OBJECT_KEY = {
    "push": "puck_pos", "pick-place": "puck_pos", "faucet-close": "faucet_pos", "window-close": "wndw_pos",
    "door-unlock": "lock_pos", "button-press": "button_pos", "drawer-close": "drwr_pos", "dial-turn": "dial_pos",
    "peg-unplug-side": "peg_pos", "box-close": "lid_pos", "reach": "puck_pos", "button-press-topdown": "button_pos",
    "faucet-open": "faucet_pos", "window-open": "wndw_pos", "door-lock": "lock_pos", "plate-slide": "puck_pos",
    "coffee-push": "mug_pos", "basketball": "ball_pos",
}  # fmt: skip

POS_TOL = 0.01  # a first action "equals" a position when every coordinate is within this
PROBE_TOL = 0.02  # tolerance of the template probes below

# Template probes: first-action patterns that the verified analysis reports for the student on four
# held-out tasks (first step of a trained sibling task). The anchor is a key of the first observation;
# each probe is (name, anchor, offset (dx, dy, dz) or None, tolerance per coordinate, gripper rule).
# The sibling demonstrations are not in this repository, so which sibling shows the pattern is NOT
# recomputed here; the probes only count how many first actions match the stated offset.
PROBES = {
    "faucet-close": [
        ("first_valid_dz_0.13_above_faucet", "faucet_pos", (None, None, 0.13), PROBE_TOL, None),
        ("first_valid_dx_below_-0.02_of_faucet", "faucet_pos", ("lt", None, None), PROBE_TOL, None),
    ],
    "door-unlock": [("first_valid_hand_plus_0_-0.1_0.1_g_neg", "hand_pos", (0.0, -0.1, 0.1), PROBE_TOL, "neg")],
    "button-press": [("first_valid_button_plus_0_0_0.1_g_pos", "button_pos", (0.0, 0.0, 0.1), PROBE_TOL, "pos")],
    "window-close": [("first_valid_window_plus_0_0_0.1", "wndw_pos", (0.0, 0.0, 0.1), PROBE_TOL, None)],
}  # fmt: skip

# Colours: slots 1 and 2 of the categorical dataviz reference palette (light mode). Every mark also
# carries a direct value label.
COLORS = {"untrained": "#257de0", "student": "#f47230"}
LABEL_TEXT = {"untrained": "Untrained Qwen3-1.7B", "student": "Distilled student (Qwen3-1.7B)"}
INK = "#191919"
INK2 = "#5c5c5c"
GRID = "#e3e3e3"
AXIS = "#b5b5b5"
FONT = "Helvetica, Arial, sans-serif"


def planned_cells() -> list[dict]:
    """The 20 cells of the experiment: role, task, group, make seed, instances."""
    out = []
    for j, task in enumerate(HELDOUT_NEAR + HELDOUT_FAR):
        out.append({"role": "heldout", "task": task, "group": "heldout-near" if task in HELDOUT_NEAR else "heldout-far",
                    "make_seed": MAKE_SEED["heldout"] + j, "n": N_PER_CELL["heldout"]})  # fmt: skip
    for i, task in enumerate(TRAIN_TASKS):
        out.append({"role": "intask", "task": task, "group": "train", "make_seed": MAKE_SEED["intask"] + i,
                    "n": N_PER_CELL["intask"]})  # fmt: skip
    for task in STAGE2_TASKS:
        out.append({"role": "stage2", "task": task, "group": "stage2", "make_seed": MAKE_SEED["stage2"],
                    "n": N_PER_CELL["stage2"]})  # fmt: skip
    return out


def distinct_task_seeds(n: int, start: int) -> list[int]:
    """The first n reset seeds from `start` that select n different MetaWorld MT1 tasks (as the runner does)."""
    seen, seeds, s = set(), [], start
    while len(seeds) < n:
        k = random.Random(s).choice(range(MT1_TASKS))
        if k not in seen:
            seen.add(k)
            seeds.append(s)
        s += 1
    return seeds


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p: binomial(b + c, 0.5) on the discordant pairs, min(1, 2 P(X <= min(b, c)))."""
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    tail = sum(math.comb(n, k) for k in range(m + 1))
    return float(min(Fraction(2 * tail, 2**n), Fraction(1)))


def sign_test(wins: int, losses: int, min_nontied: int = 6) -> tuple[str, float | None]:
    """Task-level sign test: (verdict, p). Fewer than min_nontied non-tied tasks gives no test (not a negative result)."""
    m = wins + losses
    if m < min_nontied:
        return "not enough non-tied tasks", None
    p = mcnemar_exact_p(wins, losses)
    return ("significant" if p < 0.05 else "not significant"), p


def _binom_cdf(n: int, k: int, p: float) -> float:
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


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval (the interval of the registered report)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def newcombe_paired(a: int, b: int, c: int, d: int, z: float = 1.96) -> tuple[float, float, float]:
    """Newcombe-style square-and-add interval of p_x - p_y for paired proportions, as in the registered report.

    a = both succeed, b = only x, c = only y, d = neither. The numerator of phi carries a continuity correction
    for a positive correlation only. Written from the formula; not checked against the published tables."""
    n = a + b + c + d
    if n == 0:
        return (0.0, 0.0, 0.0)
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    root = (a + b) * (c + d) * (a + c) * (b + d)
    num = a * d - b * c
    if num > 0:
        num = max(0.0, num - n / 2)
    phi = num / math.sqrt(root) if root > 0 else 0.0
    dd = p1 - p2
    lo = dd - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = dd + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return (dd, max(-1.0, lo), min(1.0, hi))


def fmt_p(p: float) -> str:
    return "%.4g" % p


def fmt_report_p(p: float) -> str:
    """The p format of the registered report: four decimals, '< 0.0001' below that."""
    return "< 0.0001" if p < 1e-4 else "%.4f" % p


def f4(x: float) -> str:
    return "%.4f" % x


# --------------------------------------------------------------------------------------
# Loading and acceptance
# --------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def cell_paths(runs_root: Path, arm_dir: str, role: str, task: str) -> tuple[Path, Path]:
    p = runs_root / arm_dir / f"{role}__{task}.jsonl"
    return p, p.with_name(p.name + ".summary.json")


def accept_cell(runs_root: Path, arm_dir: str, cell: dict) -> tuple[list[dict], list[str]]:
    """Read one cell and apply the acceptance rule of the experiment. Returns (rows, reasons for refusal).

    A cell is accepted when its summary says complete = true with no stop reason, its rows carry exactly the
    expected episode seeds in order, and no row is an infrastructure error."""
    path, summ = cell_paths(runs_root, arm_dir, cell["role"], cell["task"])
    reasons: list[str] = []
    if not path.is_file():
        return [], [f"{path.name}: file missing"]
    rows = read_jsonl(path)
    try:
        with open(summ, encoding="utf-8") as fh:
            summary = json.load(fh)
    except (OSError, ValueError):
        summary = None
        reasons.append("summary missing or unreadable")
    if isinstance(summary, dict):
        if summary.get("complete") is not True:
            reasons.append("summary complete=%r" % (summary.get("complete"),))
        if summary.get("stopped"):
            reasons.append("runner stopped: %s" % summary.get("stopped"))
    want = distinct_task_seeds(cell["n"], cell["make_seed"])
    got = [r.get("seed") for r in rows]
    if got != want:
        reasons.append("episode seeds differ from the expected %d seeds (rows %d)" % (len(want), len(got)))
    for r in rows:
        if r.get("errored") and r.get("error_class") not in CONDITION_ERROR_CLASSES:
            reasons.append("infrastructure error row (class %r) at seed %s" % (r.get("error_class"), r.get("seed")))
    return rows, reasons


_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def parse_vec(text) -> list[float] | None:
    """Parse a vector written as a string such as '[0.074 0.685 0.064]' (or a list)."""
    if isinstance(text, (list, tuple)):
        try:
            return [float(x) for x in text]
        except (TypeError, ValueError):
            return None
    if not isinstance(text, str):
        return None
    nums = _NUM_RE.findall(text)
    return [float(x) for x in nums] if nums else None


def parse_obs(text) -> dict[str, list[float]]:
    """The first observation (a JSON string whose values are vector strings) as {key: [floats]}."""
    try:
        d = json.loads(text)
    except (TypeError, ValueError):
        return {}
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            vec = parse_vec(v)
            if vec is not None:
                out[k] = vec
    return out


_LINE_START_ACTION = re.compile(r"(?m)^[ \t]*Action:")
_ACTION_ONLY = re.compile(r"\s*Action:\s*\[[^\]\n]*\]\s*")


def classify_invalid(step: dict) -> str:
    """Where the 'Action:' text of an invalid step's last reply stands."""
    replies = step.get("replies") or []
    text = replies[-1] if replies else ""
    if _LINE_START_ACTION.search(text):
        return "action_at_line_start"
    if "Action:" in text:
        return "action_not_at_line_start"
    return "no_action_text"


def g_class(g: float) -> str:
    if g < 0:
        return "below_0"
    if g == 0:
        return "0"
    if g >= 1:
        return "1_or_more"
    return "between_0_and_1"


G_CLASSES = ["below_0", "0", "between_0_and_1", "1_or_more"]
INVALID_CLASSES = ["action_not_at_line_start", "action_at_line_start", "no_action_text"]


def derive(row: dict, task: str) -> dict:
    """Per-episode values used by the tables (from one record)."""
    steps = row.get("steps") or []
    errored = bool(row.get("errored"))
    valid = [s for s in steps if s.get("action_valid")]
    actions = [tuple(float(x) for x in s["action"]) for s in valid]
    first_valid = tuple(float(x) for x in valid[0]["action"]) if valid else None
    inv_classes = Counter(classify_invalid(s) for s in steps if not s.get("action_valid"))
    g_counts = Counter(g_class(a[3]) for a in actions)
    replies = [r for s in steps for r in (s.get("replies") or [])]
    pairs = equal = 0
    for i in range(1, len(steps)):
        if steps[i].get("action_valid") and steps[i - 1].get("action_valid"):
            pairs += 1
            equal += list(steps[i]["action"]) == list(steps[i - 1]["action"])
    transcript = row.get("transcript") or []
    system = transcript[0].get("content") if transcript and isinstance(transcript[0], dict) else None
    return {
        "seed": row["seed"], "success": bool(row.get("success")), "inner": bool(row.get("success_inner_any")),
        "errored": errored, "num_steps": int(row.get("num_steps", 0)),
        "first_success_step": row.get("first_success_step"), "invalid": int(row.get("invalid_actions", 0)),
        "n_steps_logged": len(steps), "n_valid": len(valid), "first_valid": first_valid,
        "distinct": len(set(actions)), "pairs": pairs, "pairs_equal": equal, "g_counts": g_counts,
        "inv_classes": inv_classes, "n_replies": len(replies),
        "n_action_only": sum(1 for r in replies if _ACTION_ONLY.fullmatch(r)),
        "obs": parse_obs(row.get("first_observation")), "first_obs": row.get("first_observation"), "system": system,
        "task": task,
    }  # fmt: skip


def load_all(runs_root: Path) -> tuple[dict, list[str]]:
    """data[arm_label][(role, task)] = cell dict with included episodes and the dropped ones. Refuses unaccepted cells."""
    data: dict = {a: {} for a, _ in ARMS}
    refusals = []
    for arm, arm_dir in ARMS:
        if not (runs_root / arm_dir).is_dir():
            raise SystemExit(f"folder {arm_dir} not found under {runs_root}")
        for cell in planned_cells():
            rows, reasons = accept_cell(runs_root, arm_dir, cell)
            if reasons:
                refusals.append(f"{arm_dir} {cell['role']}/{cell['task']}: " + "; ".join(reasons))
                continue
            drop = set(DROP.get((cell["role"], cell["task"]), ()))
            eps_all = [derive(r, cell["task"]) for r in rows]
            data[arm][(cell["role"], cell["task"])] = {
                "cell": cell, "all": eps_all, "eps": [e for e in eps_all if e["seed"] not in drop],
                "dropped": [e for e in eps_all if e["seed"] in drop],
            }  # fmt: skip
    if refusals:
        raise SystemExit("cells not accepted:\n  " + "\n  ".join(refusals))
    return data, []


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


def ep_totals(eps: list[dict]) -> dict:
    done = [e for e in eps if not e["errored"]]
    ok = sum(e["success"] for e in eps)
    return {
        "n": len(eps), "ok": ok, "inner": sum(e["inner"] for e in eps), "err": sum(e["errored"] for e in eps),
        "steps": sum(e["num_steps"] for e in done), "ndone": len(done), "inv": sum(e["invalid"] for e in done),
        "eps_inv": sum(1 for e in done if e["invalid"] > 0),
        "allfb": sum(1 for e in done if e["num_steps"] >= HORIZON and e["invalid"] >= e["num_steps"]),
        "succ_steps": [e["first_success_step"] for e in eps if e["success"] and e["first_success_step"] is not None],
    }  # fmt: skip


def pool_groups(role: str, group: str) -> list[str]:
    """Pooled row names an episode of this cell belongs to (each once)."""
    names = ["ALL"]
    if role == "heldout":
        names.append("NEAR" if group == "heldout-near" else "FAR")
    return names


CELLS_COLS = [
    "row_type", "role", "group", "task", "arm", "n", "successes", "success_rate", "cp_low", "cp_high", "wilson_low",
    "wilson_high", "success_inner_any", "error_episodes", "steps", "invalid_steps", "invalid_share",
    "episodes_with_invalid", "episodes_all_invalid", "mean_steps", "median_first_success_step", "rows_in_file",
    "dropped_rows",
]  # fmt: skip


def cell_row(row_type, role, group, task, arm, tot, rows_in_file=None, dropped=None, mean_steps=None, median_succ=None):
    lo, hi = clopper_pearson(tot["ok"], tot["n"])
    wlo, whi = wilson(tot["ok"], tot["n"])
    return [
        row_type, role, group, task, arm, tot["n"], tot["ok"], f4(tot["ok"] / tot["n"]) if tot["n"] else "", f4(lo), f4(hi),
        f4(wlo), f4(whi), tot["inner"], tot["err"], tot["steps"], tot["inv"], "%.4f" % (tot["inv"] / max(tot["steps"], 1)),
        tot["eps_inv"], tot["allfb"], "" if mean_steps is None else "%.3f" % mean_steps,
        "" if median_succ is None else "%g" % median_succ, rows_in_file, dropped,
    ]  # fmt: skip


def merge_totals(parts: list[dict]) -> dict:
    out = {k: sum(p[k] for p in parts) for k in ("n", "ok", "inner", "err", "steps", "ndone", "inv", "eps_inv", "allfb")}
    out["succ_steps"] = [s for p in parts for s in p["succ_steps"]]
    return out


def build_cells(data) -> tuple[list[list], dict]:
    rows = []
    totals: dict = {}  # (arm, role, task or pooled name) -> totals
    for arm, _ in ARMS:
        pools: dict = {}
        for cell in planned_cells():
            c = data[arm][(cell["role"], cell["task"])]
            tot = ep_totals(c["eps"])
            totals[(arm, cell["role"], cell["task"])] = tot
            med = statistics.median(tot["succ_steps"]) if tot["succ_steps"] else None
            rows.append(
                (cell["role"], cell["task"], arm,
                 cell_row("cell", cell["role"], cell["group"], cell["task"], arm, tot, len(c["all"]), len(c["dropped"]),
                          tot["steps"] / max(tot["ndone"], 1), med))
            )  # fmt: skip
            for name in pool_groups(cell["role"], cell["group"]):
                pools.setdefault((cell["role"], name), []).append(tot)
        for (role, name), parts in pools.items():
            tot = merge_totals(parts)
            totals[(arm, role, "POOL:" + name)] = tot
            med = statistics.median(tot["succ_steps"]) if tot["succ_steps"] else None
            group = {"ALL": role, "NEAR": "heldout-near", "FAR": "heldout-far"}[name]
            rows.append((role, "~" + name, arm, cell_row("pooled", role, group, name, arm, tot, None, None, None, med)))
    order = {r: i for i, r in enumerate(ROLE_ORDER)}
    task_order = {(c["role"], c["task"]): i for i, c in enumerate(planned_cells())}
    arm_order = {a: i for i, (a, _) in enumerate(ARMS)}

    def key(item):
        role, task, arm, _ = item
        pooled = task.startswith("~")
        return (order[role], 1 if pooled else 0, task if pooled else task_order[(role, task)], arm_order[arm])

    rows.sort(key=lambda it: (order[it[0]], 1 if it[1].startswith("~") else 0,
                              it[1] if it[1].startswith("~") else task_order[(it[0], it[1])], arm_order[it[2]]))  # fmt: skip
    return [r[3] for r in rows], totals


INSTANCES_COLS = [
    "role", "task", "seed", "arm", "in_analysis", "success", "success_inner_any", "num_steps", "first_success_step",
    "invalid_actions", "replies", "first_valid_x", "first_valid_y", "first_valid_z", "first_valid_g",
    "distinct_valid_actions",
]  # fmt: skip


def build_instances(data) -> list[list]:
    rows = []
    for cell in planned_cells():
        for arm, _ in ARMS:
            c = data[arm][(cell["role"], cell["task"])]
            for e in sorted(c["all"], key=lambda e: e["seed"]):
                fv = e["first_valid"]
                rows.append((cell["role"], cell["task"], e["seed"], arm, [
                    cell["role"], cell["task"], e["seed"], arm, 0 if e in c["dropped"] else 1, int(e["success"]),
                    int(e["inner"]), e["num_steps"], e["first_success_step"], e["invalid"], e["n_replies"],
                    *(["%.4f" % v for v in fv] if fv else ["", "", "", ""]), e["distinct"],
                ]))  # fmt: skip
    task_order = {(c["role"], c["task"]): i for i, c in enumerate(planned_cells())}
    arm_order = {a: i for i, (a, _) in enumerate(ARMS)}
    rows.sort(key=lambda r: (task_order[(r[0], r[1])], r[2], arm_order[r[3]]))
    return [r[4] for r in rows]


PAIRED_COLS = [
    "status", "role", "scope", "name", "test", "n", "student_successes", "untrained_successes", "only_student",
    "only_untrained", "both", "neither", "task_wins", "task_ties", "task_losses", "p_exact_two_sided", "direction",
    "difference", "newcombe_low", "newcombe_high", "note",
]  # fmt: skip


def pair_counts(data, role: str, task: str, metric: str = "success") -> tuple[int, int, int, int]:
    """(only student, only untrained, both, neither) over the included instances present in both arms."""
    ex = {e["seed"]: e[metric] for e in data["student"][(role, task)]["eps"]}
    ey = {e["seed"]: e[metric] for e in data["untrained"][(role, task)]["eps"]}
    seeds = sorted(set(ex) & set(ey))
    bx = sum(1 for s in seeds if ex[s] and not ey[s])
    by = sum(1 for s in seeds if ey[s] and not ex[s])
    both = sum(1 for s in seeds if ex[s] and ey[s])
    return bx, by, both, len(seeds) - bx - by - both


def direction_of(bx: int, by: int) -> str:
    return "student better" if bx > by else "student worse" if by > bx else "tie"


def build_paired(data) -> tuple[list[list], dict]:
    cells = planned_cells()
    detail: dict = {}  # name -> numbers, used by the report comparison and the figures
    rows = []

    def mc_row(status, role, scope, name, test, tasks, metric="success", note=""):
        t = [0, 0, 0, 0]
        for task in tasks:
            for i, v in enumerate(pair_counts(data, role, task, metric)):
                t[i] += v
        okx = sum(1 for task in tasks for e in data["student"][(role, task)]["eps"] if e[metric])
        oky = sum(1 for task in tasks for e in data["untrained"][(role, task)]["eps"] if e[metric])
        n = sum(t)
        p = mcnemar_exact_p(t[0], t[1])
        stage2 = role == "stage2"
        if stage2 or scope == "task":
            dd = lo = hi = None
        else:
            dd, lo, hi = newcombe_paired(t[2], t[0], t[1], t[3])
        detail[(role, scope, name, metric)] = {"t": t, "n": n, "p": p, "dd": dd, "lo": lo, "hi": hi, "ok": (okx, oky)}
        show_p = "" if stage2 else fmt_p(p)
        return [status, role, scope, name, test, n, okx, oky, t[0], t[1], t[2], t[3], "", "", "", show_p,
                direction_of(t[0], t[1]), "" if dd is None else f4(dd), "" if lo is None else f4(lo),
                "" if hi is None else f4(hi), note]  # fmt: skip

    def sign_row(status, role, name, tasks, metric="success", note="", with_test=True):
        w = t_ = l = 0
        for task in tasks:
            bx, by, _, _ = pair_counts(data, role, task, metric)
            w += bx > by
            l += by > bx
            t_ += bx == by
        verdict, p = sign_test(w, l) if with_test else ("counts only", None)
        detail[(role, "task-level", name, metric)] = {"w": w, "t": t_, "l": l, "verdict": verdict, "p": p}
        extra = f"{w + l} non-tied tasks; {verdict}" if with_test else "counts only, no test"
        return ["registered-primary" if status == "primary" else status, role, "task-level", name,
                "task-level sign test (two-sided exact binomial over non-tied tasks)" if with_test else "task win/tie/loss",
                len(tasks), "", "", "", "", "", "", w, t_, l, "" if p is None else fmt_p(p), direction_of(w, l), "", "", "",
                (note + "; " if note else "") + extra]  # fmt: skip

    held = HELDOUT_NEAR + HELDOUT_FAR
    note_p1 = "registered primary analysis 1: exact two-sided McNemar on the 300 held-out pairs, passes when p < 0.05"
    rows.append(mc_row("registered-primary", "heldout", "pooled", "heldout", "exact McNemar, two-sided", held, note=note_p1))
    rows.append(sign_row("primary", "heldout", "heldout", held,
                         note="registered primary analysis 2: needs at least 6 non-tied tasks, passes when p < 0.05"))  # fmt: skip
    rows.append(mc_row("registered-split", "heldout", "pooled", "heldout:near", "exact McNemar, two-sided", HELDOUT_NEAR,
                       note="near/far split of the held-out tasks, fixed before the run"))  # fmt: skip
    rows.append(mc_row("registered-split", "heldout", "pooled", "heldout:far", "exact McNemar, two-sided", HELDOUT_FAR,
                       note="near/far split of the held-out tasks, fixed before the run"))  # fmt: skip
    rows.append(sign_row("registered-split", "heldout", "heldout:near", HELDOUT_NEAR, with_test=False))
    rows.append(sign_row("registered-split", "heldout", "heldout:far", HELDOUT_FAR, with_test=False))
    rows.append(mc_row("descriptive", "intask", "pooled", "intask", "exact McNemar, two-sided", TRAIN_TASKS,
                       note="training tasks on new instances (plate-slide seeds 66309 and 66315 left out)"))  # fmt: skip
    rows.append(sign_row("descriptive", "intask", "intask", TRAIN_TASKS))
    rows.append(mc_row("descriptive", "stage2", "pooled", "stage2", "counts only, no test", STAGE2_TASKS,
                       note="no p value or interval is claimed for this role; both arms are at 0"))  # fmt: skip
    rows.append(sign_row("descriptive", "stage2", "stage2", STAGE2_TASKS, with_test=False))
    for role in ROLE_ORDER:
        for cell in [c for c in cells if c["role"] == role]:
            rows.append(mc_row("descriptive", role, "task", cell["task"],
                               "counts only, no test" if role == "stage2" else "exact McNemar, two-sided (per task)",
                               [cell["task"]], note="instances of one task are not independent"))  # fmt: skip
    # Sensitivity: the environment's internal success flag (success_inner_any) instead of the recorded success field.
    rows.append(mc_row("descriptive-sensitivity", "heldout", "pooled", "heldout", "exact McNemar, two-sided", held,
                       metric="inner", note="counts the environment's internal success flag instead of the registered success field"))  # fmt: skip
    rows.append(sign_row("descriptive-sensitivity", "heldout", "heldout", held, metric="inner",
                         note="same internal flag"))  # fmt: skip
    changed = [t for t in held if any(
        sum(e["inner"] for e in data[a][("heldout", t)]["eps"]) != sum(e["success"] for e in data[a][("heldout", t)]["eps"])
        for a, _ in ARMS)]  # fmt: skip
    detail["inner_changed_tasks"] = changed
    return rows, detail


def probe_ok(e: dict, probe) -> bool | None:
    """Whether the first valid action of an episode matches a template probe (None: no valid action or no anchor)."""
    name, anchor, off, tol, grip = probe
    fv = e["first_valid"]
    pos = e["obs"].get(anchor)
    if fv is None or not pos or len(pos) < 3:
        return None
    for i in range(3):
        o = off[i]
        d = fv[i] - pos[i]
        if o is None:
            continue
        if o == "lt":
            if not d < -tol:
                return False
        elif abs(d - o) > tol:
            return False
    if grip == "neg" and not fv[3] < 0:
        return False
    if grip == "pos" and not fv[3] > 0:
        return False
    return True


GENERIC_METRICS = [
    "episodes_reaching_30_steps", "episodes_all_steps_invalid", "successes_with_an_invalid_step", "invalid_steps",
    "invalid_steps_action_not_at_line_start", "invalid_steps_action_at_line_start", "invalid_steps_no_action_text",
    "valid_steps_g_below_0", "valid_steps_g_0", "valid_steps_g_between_0_and_1", "valid_steps_g_1_or_more",
    "replies_action_line_only", "repeated_valid_actions", "episodes_30_steps_one_distinct_valid_action",
    "first_valid_g_below_0", "first_valid_g_0", "first_valid_g_between_0_and_1", "first_valid_g_1_or_more",
    "first_valid_xyz_equals_goal_pos", "first_valid_xyz_equals_hand_pos", "first_valid_xyz_equals_object_pos",
]  # fmt: skip


def cell_metrics(task: str, eps: list[dict]) -> dict[str, tuple[int, int]]:
    """metric -> (numerator, denominator) for the included episodes of one cell."""
    done = [e for e in eps if not e["errored"]]
    with_valid = [e for e in done if e["first_valid"] is not None]
    steps = sum(e["num_steps"] for e in done)
    valid_steps = sum(e["n_valid"] for e in done)
    m: dict[str, tuple[int, int]] = {}
    m["episodes_reaching_30_steps"] = (sum(1 for e in done if e["num_steps"] >= HORIZON), len(done))
    m["episodes_all_steps_invalid"] = (sum(1 for e in done if e["num_steps"] >= HORIZON and e["invalid"] >= e["num_steps"]), len(done))
    succ = [e for e in done if e["success"]]
    m["successes_with_an_invalid_step"] = (sum(1 for e in succ if e["invalid"] > 0), len(succ))
    m["invalid_steps"] = (sum(e["invalid"] for e in done), steps)
    for c in INVALID_CLASSES:
        m["invalid_steps_" + c] = (sum(e["inv_classes"][c] for e in done), steps)
    for c in G_CLASSES:
        m["valid_steps_g_" + c] = (sum(e["g_counts"][c] for e in done), valid_steps)
    m["replies_action_line_only"] = (sum(e["n_action_only"] for e in done), sum(e["n_replies"] for e in done))
    m["repeated_valid_actions"] = (sum(e["pairs_equal"] for e in done), sum(e["pairs"] for e in done))
    full = [e for e in done if e["num_steps"] >= HORIZON]
    m["episodes_30_steps_one_distinct_valid_action"] = (sum(1 for e in full if e["distinct"] == 1), len(full))
    for c in G_CLASSES:
        m["first_valid_g_" + c] = (sum(1 for e in with_valid if g_class(e["first_valid"][3]) == c), len(with_valid))

    def near(e, key):
        pos = e["obs"].get(key)
        fv = e["first_valid"]
        return bool(pos) and len(pos) >= 3 and all(abs(fv[i] - pos[i]) <= POS_TOL for i in range(3))

    if with_valid and all("goal_pos" in e["obs"] for e in with_valid):
        m["first_valid_xyz_equals_goal_pos"] = (sum(1 for e in with_valid if near(e, "goal_pos")), len(with_valid))
    if with_valid:
        m["first_valid_xyz_equals_hand_pos"] = (sum(1 for e in with_valid if near(e, "hand_pos")), len(with_valid))
    key = OBJECT_KEY.get(task)
    if with_valid and key and all(key in e["obs"] for e in with_valid):
        m["first_valid_xyz_equals_object_pos"] = (sum(1 for e in with_valid if near(e, key)), len(with_valid))
    for probe in PROBES.get(task, []):
        res = [probe_ok(e, probe) for e in with_valid]
        res = [r for r in res if r is not None]
        m[probe[0]] = (sum(1 for r in res if r), len(res))
    return m


BEHAVIOUR_COLS = ["role", "task", "arm", "metric", "numerator", "denominator"]


def build_behaviour(data) -> tuple[list[list], dict]:
    out_rows = []
    lookup: dict = {}
    task_order = {(c["role"], c["task"]): i for i, c in enumerate(planned_cells())}
    arm_order = {a: i for i, (a, _) in enumerate(ARMS)}
    entries = []
    for arm, _ in ARMS:
        pools: dict = {}
        for cell in planned_cells():
            m = cell_metrics(cell["task"], data[arm][(cell["role"], cell["task"])]["eps"])
            for metric, nd in m.items():
                entries.append((task_order[(cell["role"], cell["task"])], 0, arm_order[arm], cell["role"], cell["task"], arm, metric, nd))
                lookup[(arm, cell["role"], cell["task"], metric)] = nd
                if metric in GENERIC_METRICS:
                    for name in pool_groups(cell["role"], cell["group"]):
                        acc = pools.setdefault((cell["role"], name, metric), [0, 0])
                        acc[0] += nd[0]
                        acc[1] += nd[1]
        for (role, name, metric), (a, b) in pools.items():
            entries.append((10**6 + ROLE_ORDER.index(role) * 10 + ["ALL", "NEAR", "FAR"].index(name), 1, arm_order[arm], role, name, arm, metric, (a, b)))
            lookup[(arm, role, name, metric)] = (a, b)
    metric_order = {m: i for i, m in enumerate(GENERIC_METRICS)}
    entries.sort(key=lambda e: (ROLE_ORDER.index(e[3]), e[1], e[0], e[2], metric_order.get(e[6], 1000 + len(e[6])), e[6]))
    for e in entries:
        out_rows.append([e[3], e[4], e[5], e[6], e[7][0], e[7][1]])
    return out_rows, lookup


# --------------------------------------------------------------------------------------
# Comparison with the registered report (report.md of the experiment)
# --------------------------------------------------------------------------------------

# BEGIN REPORT REFERENCE
REPORT_REFERENCE: dict[str, str] = {
    'cellpool|base-q17|heldout': '83|300|[0.23, 0.33]|233|0.033|7',
    'cellpool|base-q17|heldout:far': '17|150|[0.07, 0.17]|223|0.054|7',
    'cellpool|base-q17|heldout:near': '66|150|[0.36, 0.52]|10|0.003|0',
    'cellpool|base-q17|intask': '17|78|[0.14, 0.32]|60|0.030|2',
    'cellpool|base-q17|stage2': '0|100|[0.00, 0.04]|180|0.060|6',
    'cellpool|expert-mt-q17|heldout': '61|300|[0.16, 0.25]|0|0.000|0',
    'cellpool|expert-mt-q17|heldout:far': '15|150|[0.06, 0.16]|0|0.000|0',
    'cellpool|expert-mt-q17|heldout:near': '46|150|[0.24, 0.38]|0|0.000|0',
    'cellpool|expert-mt-q17|intask': '74|78|[0.88, 0.98]|0|0.000|0',
    'cellpool|expert-mt-q17|stage2': '0|100|[0.00, 0.04]|0|0.000|0',
    'cell|base-q17|heldout|box-close': '0|30|[0.00, 0.11]|30.0|90|0.100|3|0',
    'cell|base-q17|heldout|button-press': '15|30|[0.33, 0.67]|17.6|0|0.000|0|0',
    'cell|base-q17|heldout|dial-turn': '3|30|[0.03, 0.26]|27.5|0|0.000|0|0',
    'cell|base-q17|heldout|door-unlock': '14|30|[0.30, 0.64]|17.6|10|0.019|0|0',
    'cell|base-q17|heldout|drawer-close': '14|30|[0.30, 0.64]|18.9|0|0.000|0|0',
    'cell|base-q17|heldout|faucet-close': '8|30|[0.14, 0.44]|26.4|0|0.000|0|0',
    'cell|base-q17|heldout|peg-unplug-side': '0|30|[0.00, 0.11]|30.0|10|0.011|0|0',
    'cell|base-q17|heldout|pick-place': '0|30|[0.00, 0.11]|30.0|123|0.137|4|0',
    'cell|base-q17|heldout|push': '0|30|[0.00, 0.11]|30.0|0|0.000|0|0',
    'cell|base-q17|heldout|window-close': '29|30|[0.83, 0.99]|6.2|0|0.000|0|0',
    'cell|base-q17|intask|basketball': '0|10|[0.00, 0.28]|30.0|0|0.000|0|0',
    'cell|base-q17|intask|button-press-topdown': '0|10|[0.00, 0.28]|30.0|0|0.000|0|0',
    'cell|base-q17|intask|coffee-push': '0|10|[0.00, 0.28]|30.0|30|0.100|1|0',
    'cell|base-q17|intask|door-lock': '3|10|[0.11, 0.60]|26.6|30|0.113|1|0',
    'cell|base-q17|intask|faucet-open': '3|10|[0.11, 0.60]|23.2|0|0.000|0|0',
    'cell|base-q17|intask|plate-slide': '0|8|[0.00, 0.32]|30.0|0|0.000|0|0',
    'cell|base-q17|intask|reach': '6|10|[0.31, 0.83]|14.1|0|0.000|0|0',
    'cell|base-q17|intask|window-open': '5|10|[0.24, 0.76]|20.7|0|0.000|0|0',
    'cell|base-q17|stage2|pick-place': '0|50|[0.00, 0.07]|30.0|180|0.120|6|0',
    'cell|base-q17|stage2|push': '0|50|[0.00, 0.07]|30.0|0|0.000|0|0',
    'cell|expert-mt-q17|heldout|box-close': '0|30|[0.00, 0.11]|30.0|0|0.000|0|0',
    'cell|expert-mt-q17|heldout|button-press': '1|30|[0.01, 0.17]|29.6|0|0.000|0|0',
    'cell|expert-mt-q17|heldout|dial-turn': '9|30|[0.17, 0.48]|22.8|0|0.000|0|0',
    'cell|expert-mt-q17|heldout|door-unlock': '17|30|[0.39, 0.73]|19.5|0|0.000|0|0',
    'cell|expert-mt-q17|heldout|drawer-close': '5|30|[0.07, 0.34]|26.4|0|0.000|0|0',
    'cell|expert-mt-q17|heldout|faucet-close': '0|30|[0.00, 0.11]|30.0|0|0.000|0|0',
    'cell|expert-mt-q17|heldout|peg-unplug-side': '1|30|[0.01, 0.17]|29.5|0|0.000|0|0',
    'cell|expert-mt-q17|heldout|pick-place': '0|30|[0.00, 0.11]|30.0|0|0.000|0|0',
    'cell|expert-mt-q17|heldout|push': '0|30|[0.00, 0.11]|30.0|0|0.000|0|0',
    'cell|expert-mt-q17|heldout|window-close': '28|30|[0.79, 0.98]|9.2|0|0.000|0|0',
    'cell|expert-mt-q17|intask|basketball': '10|10|[0.72, 1.00]|9.3|0|0.000|0|0',
    'cell|expert-mt-q17|intask|button-press-topdown': '9|10|[0.60, 0.98]|7.5|0|0.000|0|0',
    'cell|expert-mt-q17|intask|coffee-push': '7|10|[0.40, 0.89]|11.9|0|0.000|0|0',
    'cell|expert-mt-q17|intask|door-lock': '10|10|[0.72, 1.00]|8.0|0|0.000|0|0',
    'cell|expert-mt-q17|intask|faucet-open': '10|10|[0.72, 1.00]|5.0|0|0.000|0|0',
    'cell|expert-mt-q17|intask|plate-slide': '8|8|[0.68, 1.00]|4.0|0|0.000|0|0',
    'cell|expert-mt-q17|intask|reach': '10|10|[0.72, 1.00]|3.3|0|0.000|0|0',
    'cell|expert-mt-q17|intask|window-open': '10|10|[0.72, 1.00]|6.1|0|0.000|0|0',
    'cell|expert-mt-q17|stage2|pick-place': '0|50|[0.00, 0.07]|30.0|0|0.000|0|0',
    'cell|expert-mt-q17|stage2|push': '0|50|[0.00, 0.07]|30.0|0|0.000|0|0',
    'group|heldout': '300|22|44|39|195|0.0092|-0.073|[-0.126, -0.020]',
    'group|heldout:far': '150|10|12|5|123|0.8318|-0.013|[-0.078, +0.051]',
    'group|heldout:near': '150|12|32|34|72|0.0037|-0.133|[-0.216, -0.048]',
    'group|intask': '78|57|0|17|4|< 0.0001|+0.731|[+0.607, +0.812]',
    'group|stage2': '100|0|0|0|100|descriptive|-|- (counts only; see the caveats below)',
    'pairing|checked': '478|0|0',
    'pair|heldout|box-close': '0|0|0|30|1.0000|tie',
    'pair|heldout|button-press': '1|15|0|14|0.0005|loss',
    'pair|heldout|dial-turn': '7|1|2|20|0.0703|win',
    'pair|heldout|door-unlock': '10|7|7|6|0.6291|win',
    'pair|heldout|drawer-close': '2|11|3|14|0.0225|loss',
    'pair|heldout|faucet-close': '0|8|0|22|0.0078|loss',
    'pair|heldout|peg-unplug-side': '1|0|0|29|1.0000|win',
    'pair|heldout|pick-place': '0|0|0|30|1.0000|tie',
    'pair|heldout|push': '0|0|0|30|1.0000|tie',
    'pair|heldout|window-close': '1|2|27|0|1.0000|loss',
    'pair|intask|basketball': '10|0|0|0|0.0020|win',
    'pair|intask|button-press-topdown': '9|0|0|1|0.0039|win',
    'pair|intask|coffee-push': '7|0|0|3|0.0156|win',
    'pair|intask|door-lock': '7|0|3|0|0.0156|win',
    'pair|intask|faucet-open': '7|0|3|0|0.0156|win',
    'pair|intask|plate-slide': '8|0|0|0|0.0078|win',
    'pair|intask|reach': '4|0|6|0|0.1250|win',
    'pair|intask|window-open': '5|0|5|0|0.0625|win',
    'pair|stage2|pick-place': '0|0|0|50|descriptive|tie',
    'pair|stage2|push': '0|0|0|50|descriptive|tie',
    'primary|difference': 'difference -0.073, Newcombe-style 95% interval [-0.126, -0.020]',
    'primary|mcnemar': 'only expert-mt-q17 22, only base-q17 44, p = 0.0092',
    'primary|pairs': 'pairs: 300; expert-mt-q17 61 successes, base-q17 83 successes',
    'sign|heldout': 'x better in 3 tasks, tied in 3, worse in 4; non-tied 7; not significant, p = 1.0000',
    'sign|heldout:far': 'x better in 2 tasks, tied in 2, worse in 1; non-tied 3; counts only, no test',
    'sign|heldout:near': 'x better in 1 tasks, tied in 1, worse in 3; non-tied 4; counts only, no test',
    'sign|intask': 'x better in 8 tasks, tied in 0, worse in 0; non-tied 8; significant, p = 0.0078',
    'sign|stage2': 'x better in 0 tasks, tied in 2, worse in 0; non-tied 0; counts only, no test',
}
# END REPORT REFERENCE

# Values of the verified write-up that the behaviour table can recompute: (item, arm, role, task, metric, numerator, denominator).
WRITEUP_REFERENCE: list[tuple] = [
    ("untrained invalid steps, held-out tasks", "untrained", "heldout", "ALL", "invalid_steps", 233, 7024),
    ("untrained invalid steps with Action: not at line start, held-out", "untrained", "heldout", "ALL", "invalid_steps_action_not_at_line_start", 143, 7024),
    ("untrained invalid steps with Action: at line start, held-out", "untrained", "heldout", "ALL", "invalid_steps_action_at_line_start", 90, 7024),
    ("untrained successes with an invalid step, held-out", "untrained", "heldout", "ALL", "successes_with_an_invalid_step", 0, 83),
    ("untrained successes with an invalid step, in-task", "untrained", "intask", "ALL", "successes_with_an_invalid_step", 0, 17),
    ("student valid steps with g < 0, held-out", "student", "heldout", "ALL", "valid_steps_g_below_0", 1818, 7707),
    ("student replies that are one Action line, held-out", "student", "heldout", "ALL", "replies_action_line_only", 7707, 7707),
    ("student first action equals goal_pos, held-out push", "student", "heldout", "push", "first_valid_xyz_equals_goal_pos", 29, 30),
    ("student first action equals goal_pos, stage2 pick-place", "student", "stage2", "pick-place", "first_valid_xyz_equals_goal_pos", 49, 50),
    ("student first action equals goal_pos, stage2 push", "student", "stage2", "push", "first_valid_xyz_equals_goal_pos", 48, 50),
    ("student repeated valid actions, held-out push", "student", "heldout", "push", "repeated_valid_actions", 869, 870),
    ("student episodes with one distinct action, stage2", "student", "stage2", "ALL", "episodes_30_steps_one_distinct_valid_action", 88, 100),
    ("untrained episodes with one distinct action, stage2", "untrained", "stage2", "ALL", "episodes_30_steps_one_distinct_valid_action", 43, 100),
    ("student faucet-close first action g > 0", "student", "heldout", "faucet-close", "first_valid_g_1_or_more", 30, 30),
    ("student faucet-close first action 0.13 above faucet", "student", "heldout", "faucet-close", "first_valid_dz_0.13_above_faucet", 30, 30),
    ("student faucet-close first action x offset below -0.02", "student", "heldout", "faucet-close", "first_valid_dx_below_-0.02_of_faucet", 26, 30),
    ("student door-unlock first action hand + (0, -0.1, 0.1), g < 0", "student", "heldout", "door-unlock", "first_valid_hand_plus_0_-0.1_0.1_g_neg", 29, 30),
    ("student button-press first action button + (0, 0, 0.1), g > 0", "student", "heldout", "button-press", "first_valid_button_plus_0_0_0.1_g_pos", 30, 30),
    ("student window-close first action window + (0, 0, 0.1)", "student", "heldout", "window-close", "first_valid_window_plus_0_0_0.1", 27, 30),
    ("student box-close first action g < 0", "student", "heldout", "box-close", "first_valid_g_below_0", 30, 30),
]


def report_view(data, totals, detail) -> dict[str, str]:
    """The numbers of the registered report, formatted exactly as the report prints them."""
    view: dict[str, str] = {}
    for arm, arm_dir in ARMS:
        for cell in planned_cells():
            t = totals[(arm, cell["role"], cell["task"])]
            lo, hi = wilson(t["ok"], t["n"])
            view[f"cell|{arm_dir}|{cell['role']}|{cell['task']}"] = "|".join([
                str(t["ok"]), str(t["n"]), "[%.2f, %.2f]" % (lo, hi), "%.1f" % (t["steps"] / max(t["ndone"], 1)), str(t["inv"]),
                "%.3f" % (t["inv"] / max(t["steps"], 1)), str(t["allfb"]), str(t["err"])])  # fmt: skip
        for role, name, label in (("heldout", "ALL", "heldout"), ("heldout", "FAR", "heldout:far"),
                                  ("heldout", "NEAR", "heldout:near"), ("intask", "ALL", "intask"), ("stage2", "ALL", "stage2")):  # fmt: skip
            t = totals[(arm, role, "POOL:" + name)]
            lo, hi = wilson(t["ok"], t["n"])
            view[f"cellpool|{arm_dir}|{label}"] = "|".join([str(t["ok"]), str(t["n"]), "[%.2f, %.2f]" % (lo, hi), str(t["inv"]),
                                                          "%.3f" % (t["inv"] / max(t["steps"], 1)), str(t["allfb"])])  # fmt: skip
    for cell in planned_cells():
        bx, by, both, neither = pair_counts(data, cell["role"], cell["task"])
        res = "win" if bx > by else "loss" if by > bx else "tie"
        p = "descriptive" if cell["role"] == "stage2" else fmt_report_p(mcnemar_exact_p(bx, by))
        view[f"pair|{cell['role']}|{cell['task']}"] = "|".join(map(str, [bx, by, both, neither, p, res]))
    groups = (("heldout", "heldout", "heldout"), ("heldout:far", "heldout", "heldout-far"), ("heldout:near", "heldout", "heldout-near"),
              ("intask", "intask", "intask"), ("stage2", "stage2", "stage2"))  # fmt: skip
    for label, role, _ in groups:
        name = label
        d = detail[(role, "pooled", name, "success")] if (role, "pooled", name, "success") in detail else None
        if d is None:
            continue
        t = d["t"]
        if role == "stage2":
            tail = "descriptive|-|- (counts only; see the caveats below)"
        else:
            tail = "%s|%+.3f|[%+.3f, %+.3f]" % (fmt_report_p(d["p"]), d["dd"], d["lo"], d["hi"])
        view[f"group|{label}"] = "|".join(map(str, [sum(t), t[0], t[1], t[2], t[3]])) + "|" + tail
    for label in ("heldout", "heldout:far", "heldout:near", "intask", "stage2"):
        d = detail[(label.split(":")[0], "task-level", label, "success")]
        if label in ("heldout", "intask"):
            sv = "significant" if d["verdict"] == "significant" else d["verdict"]
            tail = "; %s%s" % (d["verdict"], "" if d["p"] is None else ", p " + ("< 0.0001" if d["p"] < 1e-4 else "= %.4f" % d["p"]))
        else:
            tail = "; counts only, no test"
        view[f"sign|{label}"] = "x better in %d tasks, tied in %d, worse in %d; non-tied %d%s" % (d["w"], d["t"], d["l"], d["w"] + d["l"], tail)
    h = detail[("heldout", "pooled", "heldout", "success")]
    view["primary|pairs"] = "pairs: %d; expert-mt-q17 %d successes, base-q17 %d successes" % (h["n"], h["ok"][0], h["ok"][1])
    view["primary|mcnemar"] = "only expert-mt-q17 %d, only base-q17 %d, p %s" % (
        h["t"][0], h["t"][1], "< 0.0001" if h["p"] < 1e-4 else "= %.4f" % h["p"])  # fmt: skip
    view["primary|difference"] = "difference %+.3f, Newcombe-style 95%% interval [%+.3f, %+.3f]" % (h["dd"], h["lo"], h["hi"])
    return view


def pairing_check(data) -> tuple[int, int, int, int]:
    """(pairs compared, mismatches, pairs without a recorded first observation) over the included episodes, and the
    number of pairs compared when the dropped episodes are counted too."""
    def run(key):
        checked = bad = unchecked = 0
        for cell in planned_cells():
            ex = {e["seed"]: e for e in data["student"][(cell["role"], cell["task"])][key]}
            ey = {e["seed"]: e for e in data["untrained"][(cell["role"], cell["task"])][key]}
            for s in sorted(set(ex) & set(ey)):
                a, b = ex[s], ey[s]
                if a["errored"] or b["errored"] or (a["first_obs"] is None and b["first_obs"] is None and a["system"] is None and b["system"] is None):
                    unchecked += 1
                    continue
                checked += 1
                bad += (a["first_obs"] != b["first_obs"]) + (a["system"] != b["system"])
        return checked, bad, unchecked

    c1, b1, u1 = run("eps")
    c2, _, _ = run("all")
    return c1, b1, u1, c2


def build_comparison(data, totals, detail, behaviour_lookup) -> tuple[list[list], list[str]]:
    view = report_view(data, totals, detail)
    checked, bad, unchecked, checked_all = pairing_check(data)
    view["pairing|checked"] = "%d|%d|%d" % (checked, bad, unchecked)
    rows, mismatches = [], []
    for key in sorted(set(REPORT_REFERENCE) | set(k for k in view if k in REPORT_REFERENCE)):
        ref, got = REPORT_REFERENCE[key], view.get(key, "(not computed)")
        ok = ref == got
        rows.append([key, "report.md", ref, got, "yes" if ok else "NO"])
        if not ok:
            mismatches.append(f"{key}: report.md {ref!r} recomputed {got!r}")
    for item, arm, role, task, metric, num, den in WRITEUP_REFERENCE:
        got = behaviour_lookup.get((arm, role, task, metric))
        ref = f"{num}/{den}"
        got_s = "(not computed)" if got is None else f"{got[0]}/{got[1]}"
        ok = ref == got_s
        rows.append([item, "verified write-up", ref, got_s, "yes" if ok else "NO"])
        if not ok:
            mismatches.append(f"{item}: write-up {ref} recomputed {got_s}")
    rows.append(["pairs with identical first observation and system prompt, all 480 pairs incl. the dropped ones", "verified write-up",
                 "480/480", f"{checked_all - 0}/{checked_all}" if bad == 0 else f"mismatches: {bad}", "yes" if bad == 0 and checked_all == 480 else "NO"])  # fmt: skip
    if rows[-1][-1] == "NO":
        mismatches.append("pairing check over 480 pairs failed")
    return rows, mismatches


COMPARISON_COLS = ["item", "source", "reference", "recomputed", "match"]


# --------------------------------------------------------------------------------------
# Render the tables
# --------------------------------------------------------------------------------------


def render_tables(data, runs_root: Path, compare: bool) -> tuple[dict[str, str], dict, list[str]]:
    cells_rows, totals = build_cells(data)
    paired_rows, detail = build_paired(data)
    beh_rows, beh_lookup = build_behaviour(data)
    out = {
        "tables/cells.csv": csv_text(CELLS_COLS, cells_rows),
        "tables/instances.csv": csv_text(INSTANCES_COLS, build_instances(data)),
        "tables/paired_tests.csv": csv_text(PAIRED_COLS, paired_rows),
        "tables/behaviour.csv": csv_text(BEHAVIOUR_COLS, beh_rows),
    }
    mismatches: list[str] = []
    if compare:
        comp_rows, mismatches = build_comparison(data, totals, detail, beh_lookup)
        out["tables/report_comparison.csv"] = csv_text(COMPARISON_COLS, comp_rows)
    files = []
    for _, arm_dir in ARMS:
        for cell in planned_cells():
            p, s = cell_paths(runs_root, arm_dir, cell["role"], cell["task"])
            files += [p, s]
    out["tables/raw_files.sha256"] = "".join(
        f"{sha256_file(p)}  {p.relative_to(runs_root).as_posix()}\n" for p in sorted(files, key=lambda q: q.relative_to(runs_root).as_posix())
    )
    return out, {"totals": totals, "detail": detail, "cells": cells_rows}, mismatches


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

    def rect(self, x, y, w, h, fill):
        self.parts.append(f'<rect x="{n1(x)}" y="{n1(y)}" width="{n1(w)}" height="{n1(h)}" fill="{fill}"/>')

    def path(self, d, fill):
        self.parts.append(f'<path d="{d}" fill="{fill}"/>')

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


def legend(svg: Svg, x, y, gap=250):
    for i, arm in enumerate(("untrained", "student")):
        svg.rect(x + i * gap, y - 10, 12, 12, COLORS[arm])
        svg.text(x + i * gap + 18, y, LABEL_TEXT[arm], 12, INK)


def bar_with_whisker(svg: Svg, cx, base_y, ph, ok, n, arm, bw=26, label_size=10, show_pct=False):
    rate = ok / n if n else 0.0
    lo, hi = clopper_pearson(ok, n)
    hb = ph * rate
    if hb > 0:
        svg.path(col_path(cx - bw / 2, base_y - hb, bw, hb), COLORS[arm])
    yl, yh = base_y - ph * lo, base_y - ph * hi
    svg.line(cx, yl, cx, yh, INK, 1.5)
    svg.line(cx - 4, yl, cx + 4, yl, INK, 1.5)
    svg.line(cx - 4, yh, cx + 4, yh, INK, 1.5)
    if show_pct:
        svg.text(cx, yh - 18, pct(rate), 12, INK, anchor="middle", weight="bold")
        svg.text(cx, yh - 6, "%d/%d" % (ok, n), 11, INK2, anchor="middle")
    else:
        svg.text(cx, yh - 5, "%d/%d" % (ok, n), label_size, INK, anchor="middle")


def y_grid(svg: Svg, left, right, base_y, ph):
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        yy = base_y - ph * v
        svg.line(left, yy, right, yy, GRID if v else AXIS)
        svg.text(left - 6, yy + 4, "%d%%" % round(v * 100), 11, INK2, anchor="end")


def fig_heldout_by_task(totals) -> str:
    svg = Svg(
        960, 500,
        "Held-out tasks: success rate of the untrained model and the distilled student",
        "Success rate with exact 95% Clopper-Pearson intervals for 10 held-out tasks, 30 instances each, "
        "for the untrained Qwen3-1.7B and the distilled student.",
    )  # fmt: skip
    svg.text(24, 28, "Held-out tasks: success rate per task (30 instances each)", 16, INK, weight="bold")
    svg.text(24, 48, "Whiskers: exact 95% Clopper-Pearson interval. Total over the 10 tasks: untrained 83/300, student 61/300.", 12, INK2)
    legend(svg, 24, 74)
    left, base_y, ph = 70, 360, 230
    slot, gap = 82, 28
    right = left + 10 * slot + gap + 10
    y_grid(svg, left, right, base_y, ph)
    tasks = HELDOUT_NEAR + HELDOUT_FAR
    for i, task in enumerate(tasks):
        x0 = left + 10 + i * slot + (gap if i >= len(HELDOUT_NEAR) else 0)
        cxm = x0 + slot / 2
        for j, arm in enumerate(("untrained", "student")):
            t = totals[(arm, "heldout", task)]
            bar_with_whisker(svg, cxm + (-15 if j == 0 else 15), base_y, ph, t["ok"], t["n"], arm)
        svg.text(cxm + 6, base_y + 16, task, 11, INK, anchor="end", rotate=-35)
    near_mid = left + 10 + 2.5 * slot
    far_mid = left + 10 + 7.5 * slot + gap
    svg.text(near_mid, 98, "near tasks (close to a training task)", 12, INK2, anchor="middle")
    svg.text(far_mid, 98, "far tasks", 12, INK2, anchor="middle")
    svg.line(left + 10 + 5 * slot + gap / 2, 104, left + 10 + 5 * slot + gap / 2, base_y, GRID, 1)
    svg.text(26, base_y - ph / 2, "success rate", 11, INK2, anchor="middle", rotate=-90)
    svg.text(24, 484, "Same 30 instances for both arms in every task (paired). Held-out tasks were never used in training or model selection.", 11, INK2)
    return svg.finish()


def fig_paired_discordance(detail) -> str:
    tasks = HELDOUT_NEAR + HELDOUT_FAR
    row_h, top = 30, 128
    height = top + len(tasks) * row_h + 190
    cx, half = 400, 240
    svg = Svg(
        960, height,
        "Held-out tasks: discordant pairs between the untrained model and the distilled student",
        "For each held-out task, the number of instances where only the untrained model or only the student "
        "succeeded, and the pooled counts over the 300 pairs.",
    )  # fmt: skip
    svg.text(24, 28, "Held-out tasks: instances where exactly one of the two models succeeded", 16, INK, weight="bold")
    svg.text(24, 48, "Paired on the same 30 instances per task. Right: only the student succeeded. Left: only the untrained model.", 12, INK2)
    svg.text(24, 66, "p: exact two-sided McNemar test per task (descriptive; instances of one task are not independent).", 12, INK2)
    svg.text(cx - 8, top - 12, "only untrained succeeds", 12, INK2, anchor="end")
    svg.text(cx + 8, top - 12, "only student succeeds", 12, INK2)
    scale = half / 15
    y = top
    for task in tasks:
        d = detail[("heldout", "task", task, "success")]
        bx, by = d["t"][0], d["t"][1]
        bar_y = y + (row_h - 18) / 2
        svg.text(24, y + row_h / 2 + 4, task, 12, INK)
        if bx:
            svg.path(hbar_path(cx, bar_y, bx * scale, 18, +1), COLORS["student"])
        if by:
            svg.path(hbar_path(cx, bar_y, by * scale, 18, -1), COLORS["untrained"])
        svg.text(cx + bx * scale + 6, y + row_h / 2 + 4, str(bx), 12, INK)
        svg.text(cx - by * scale - 6, y + row_h / 2 + 4, str(by), 12, INK, anchor="end")
        svg.text(cx + half + 40, y + row_h / 2 + 4, "p = " + fmt_p(d["p"]), 12, INK)
        y += row_h
    svg.line(cx, top + 2, cx, y + 2, AXIS, 1)
    svg.line(cx - half, y + 2, cx + half, y + 2, AXIS, 1)
    for v in (-15, -10, -5, 0, 5, 10, 15):
        xx = cx + v * scale
        svg.line(xx, y + 2, xx, y + 7, AXIS, 1)
        svg.text(xx, y + 21, str(abs(v)), 11, INK2, anchor="middle")
    svg.text(cx, y + 38, "number of instances (per task)", 11, INK2, anchor="middle")
    h = detail[("heldout", "pooled", "heldout", "success")]
    y += 70
    svg.text(24, y, "All 10 tasks pooled (300 pairs, own scale)", 13, INK, weight="bold")
    y += 12
    sc2 = half / 50
    bar_y = y + 6
    bx, by = h["t"][0], h["t"][1]
    svg.path(hbar_path(cx, bar_y, bx * sc2, 22, +1), COLORS["student"])
    svg.path(hbar_path(cx, bar_y, by * sc2, 22, -1), COLORS["untrained"])
    svg.text(cx + bx * sc2 + 6, bar_y + 16, str(bx), 12, INK)
    svg.text(cx - by * sc2 - 6, bar_y + 16, str(by), 12, INK, anchor="end")
    svg.text(cx + half + 40, bar_y + 16, "p = " + fmt_p(h["p"]), 12, INK)
    svg.line(cx, bar_y - 4, cx, bar_y + 28, AXIS, 1)
    tl = detail[("heldout", "task-level", "heldout", "success")]
    ptxt = "no test (fewer than 6 non-tied tasks)" if tl["p"] is None else "sign test p = " + fmt_p(tl["p"])
    svg.text(24, bar_y + 56, "Task level: %d tasks where the student has more successes, %d ties, %d where it has fewer (%s)." % (
        tl["w"], tl["t"], tl["l"], ptxt), 11, INK2)  # fmt: skip
    return svg.finish()


def fig_success_by_role(totals) -> str:
    svg = Svg(
        900, 470,
        "Success rate by evaluation role",
        "Success rate with exact 95% Clopper-Pearson intervals for the untrained model and the distilled student on "
        "the held-out tasks, on new instances of the training tasks, and on the Pick-place and Push instances of stage 2.",
    )  # fmt: skip
    svg.text(24, 28, "Success rate by evaluation role", 16, INK, weight="bold")
    svg.text(24, 48, "Whiskers: exact 95% Clopper-Pearson interval over pooled episodes (episodes of one task are not independent).", 12, INK2)
    legend(svg, 24, 74)
    left, base_y, ph = 70, 360, 230
    right = 870
    y_grid(svg, left, right, base_y, ph)
    roles = [("heldout", "Held-out tasks", "10 tasks, 300 pairs"), ("intask", "Training tasks, new instances", "8 tasks, 78 pairs"),
             ("stage2", "Pick-place and Push, stage 2 instances", "2 tasks, 100 pairs")]  # fmt: skip
    slot = (right - left) / 3
    for i, (role, title, sub) in enumerate(roles):
        cxm = left + slot * (i + 0.5)
        for j, arm in enumerate(("untrained", "student")):
            t = totals[(arm, role, "POOL:ALL")]
            bar_with_whisker(svg, cxm + (-45 if j == 0 else 45), base_y, ph, t["ok"], t["n"], arm, bw=60, show_pct=True)
        svg.text(cxm, base_y + 20, title, 12, INK, anchor="middle", weight="bold")
        svg.text(cxm, base_y + 36, sub, 11, INK2, anchor="middle")
    svg.text(26, base_y - ph / 2, "success rate", 11, INK2, anchor="middle", rotate=-90)
    svg.text(24, 436, "Registered primary outcome is the held-out column only. The other two roles are descriptive.", 11, INK2)
    svg.text(24, 454, "Stage 2: both arms are at 0/100 (floor), so that column carries no information about the arms.", 11, INK2)
    return svg.finish()


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------


def build_outputs(runs_root: Path, compare: bool = True) -> tuple[dict[str, str], list[str]]:
    data, _ = load_all(runs_root)
    out, aux, mismatches = render_tables(data, runs_root, compare)
    out["figures/heldout_by_task.svg"] = fig_heldout_by_task(aux["totals"])
    out["figures/paired_discordance.svg"] = fig_paired_discordance(aux["detail"])
    out["figures/success_by_role.svg"] = fig_success_by_role(aux["totals"])
    return out, mismatches


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-root", required=True, type=Path, help="directory holding base-q17 and expert-mt-q17")
    ap.add_argument("--out", required=True, type=Path, help="output directory, e.g. results/mt-distill")
    ap.add_argument("--check", action="store_true", help="recompute and fail if committed outputs differ")
    ap.add_argument("--skip-report-comparison", action="store_true",
                    help="do not compare with the numbers of the registered report (for synthetic test data)")  # fmt: skip
    args = ap.parse_args(argv)

    outputs, mismatches = build_outputs(args.runs_root, compare=not args.skip_report_comparison)
    for m in mismatches:
        print("MISMATCH with the reference:", m, file=sys.stderr)
    status = 1 if mismatches else 0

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
        return status

    for rel, text in sorted(outputs.items()):
        path = args.out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(text.encode("utf-8"))
    print(f"wrote {len(outputs)} files under {args.out}")
    return status


if __name__ == "__main__":
    sys.exit(main())
