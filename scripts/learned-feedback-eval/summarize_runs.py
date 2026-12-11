"""Summarize Oracle baseline and all LLM / distilled-student runs under team-learned-feedback."""
from __future__ import annotations

import ast
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent
RUNS = ROOT / "runs"
MW_BENCH = ROOT / "mw_results" / "bench_all_seeds101-130.txt"

ORIG_TASKS = [
    "reach", "hand-insert", "assembly", "push",
    "button-press-topdown", "drawer-open", "door-open", "stick-push",
]
CLEAN_TASKS = [
    "reach", "hand-insert", "box-close", "push",
    "button-press-topdown", "drawer-close", "door-unlock", "hammer",
]
MODELS = [
    "qwen3-1.7b",
    "qwen3-1.7b-distill",
    "gemma-4-e4b-it",
    "gemma-4-e4b-distill",
    "qwen3.5-9b",
    "qwen3.5-9b-distill",
    "qwen3-14b",
]
ALL_LEVELS = ["none", "original", "facts", "direction", "action"]


def parse_oracle(path: pathlib.Path, mw_bench: pathlib.Path):
    out = {}
    if mw_bench.exists():
        for line in mw_bench.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"^([a-z0-9-]+)\s+feedback_mw\.py\s+(\d+/30)\s+\([^)]+\).*?(pass|FAIL)\s*$", line.strip())
            if m:
                out[m.group(1)] = f"{m.group(2)} ({m.group(3)})"
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"^RESULT\s+([a-z0-9-]+):\s+(.+)$", line.strip())
            if m:
                task, raw = m.group(1), m.group(2)
                if task in out:
                    continue
                try:
                    val = ast.literal_eval(raw)
                    if isinstance(val, (tuple, list)) and len(val) >= 4:
                        out[task] = f"{val[2]}/30 (steps={val[3]:.1f})"
                except Exception:
                    out[task] = raw
    return out


def active_model_levels():
    pairs = []
    for m in MODELS:
        for l in ALL_LEVELS:
            d = RUNS / m / l
            if d.exists() and any(d.iterdir()):
                pairs.append((m, l))
    return pairs


def read_agg(model: str, level: str, task: str):
    env_name = f"llf-metaworld-{task}-v2"
    p = RUNS / model / level / env_name / "aggregate.json"
    if not p.exists():
        d = RUNS / model / level / env_name
        if d.exists():
            done = sum(1 for r in d.glob("run_*/summary.json"))
            if done > 0:
                return f"run({done}/30)"
        return "-"
    d = json.loads(p.read_text(encoding="utf-8"))
    return f"{d['success_count']}/{d['n_runs']} ({d['success_rate']*100:.0f}%)"


def print_table(title: str, tasks: list[str], oracle: dict, pairs):
    print(f"\n## {title}")
    cols = ["Task", "Oracle"] + [f"{m}/{l}" for m, l in pairs]
    print("| " + " | ".join(cols) + " |")
    print("|" + "|".join(["---"] * len(cols)) + "|")
    totals = {p: [0, 0] for p in pairs}
    for t in tasks:
        row = [t, oracle.get(t, "-")]
        for m, l in pairs:
            cell = read_agg(m, l, t)
            row.append(cell)
            env_name = f"llf-metaworld-{t}-v2"
            ap = RUNS / m / l / env_name / "aggregate.json"
            if ap.exists():
                d = json.loads(ap.read_text(encoding="utf-8"))
                totals[(m, l)][0] += d["success_count"]
                totals[(m, l)][1] += d["n_runs"]
        print("| " + " | ".join(row) + " |")
    trow = ["**Total**", "-"]
    for p in pairs:
        ok, n = totals[p]
        trow.append(f"**{ok}/{n} ({ok*100/n:.1f}%)**" if n else "-")
    print("| " + " | ".join(trow) + " |")


def main():
    oracle = parse_oracle(RUNS / "oracle_seeds101-130.txt", MW_BENCH)
    pairs = active_model_levels()
    print_table("Original 8 Tasks (Teammate Proposed)", ORIG_TASKS, oracle, pairs)
    print_table("Cleaned 8 Tasks", CLEAN_TASKS, oracle, pairs)


if __name__ == "__main__":
    main()
