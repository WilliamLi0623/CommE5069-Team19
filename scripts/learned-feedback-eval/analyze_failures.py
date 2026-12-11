"""Diagnose action leakage in `original` feedback and failure modes in `facts` runs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import re
import statistics
import sys

MODELS = ["qwen3-1.7b", "gemma-4-e4b-it", "qwen3.5-9b", "qwen3-14b"]

ORIG8 = [
    ("llf-metaworld-reach-v2", "reach"),
    ("llf-metaworld-hand-insert-v2", "hand-insert"),
    ("llf-metaworld-assembly-v2", "assembly"),
    ("llf-metaworld-push-v2", "push"),
    ("llf-metaworld-button-press-topdown-v2", "button-press-topdown"),
    ("llf-metaworld-drawer-open-v2", "drawer-open"),
    ("llf-metaworld-door-open-v2", "door-open"),
    ("llf-metaworld-stick-push-v2", "stick-push"),
]
CLEAN8_ONLY = [
    ("llf-metaworld-box-close-v2", "box-close"),
    ("llf-metaworld-drawer-close-v2", "drawer-close"),
    ("llf-metaworld-door-unlock-v2", "door-unlock"),
    ("llf-metaworld-hammer-v2", "hammer"),
]
ALL_TASKS = ORIG8 + CLEAN8_ONLY

# Primary Stage-1 object key per task (None for `reach`, which moves directly to goal_pos)
OBJ_KEY_BY_TASK = {
    "reach": None,
    "hand-insert": "obj_pos",
    "assembly": "wrench_pos",
    "push": "puck_pos",
    "button-press-topdown": "button_pos",
    "drawer-open": "drwr_pos",
    "door-open": "door_pos",
    "stick-push": "stick_pos",
    "box-close": "lid_pos",
    "drawer-close": "drwr_pos",
    "door-unlock": "lock_pos",
    "hammer": "hammer_pos",
}

ACTION_VEC_RE = re.compile(
    r"\[\s*-?\d+(?:\.\d+)?\.?(?:\s+|,\s*)-?\d+(?:\.\d+)?\.?(?:\s+|,\s*)-?\d+(?:\.\d+)?\.?(?:\s+|,\s*)-?\d+(?:\.\d+)?\.?\s*\]"
)
STAGE_RE = re.compile(r"Stage\s+(\d+)/(\d+)\s*-\s*([a-z_]+)")


def parse_vec(val) -> list[float] | None:
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        return [float(x) for x in val]
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", str(val))
    if not nums:
        return None
    return [float(x) for x in nums]


def parse_obs_vec(obs_str: str | None, key: str | None) -> list[float] | None:
    if not obs_str or not key:
        return None
    try:
        obs = json.loads(obs_str)
    except Exception:
        return None
    return parse_vec(obs.get(key))


def euclid3(a: list[float] | None, b: list[float] | None) -> float | None:
    if not a or not b or len(a) < 3 or len(b) < 3:
        return None
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def analyze_original_leakage(runs_root: pathlib.Path) -> list[dict]:
    rows = []
    for model in MODELS:
        for env, task in ALL_TASKS:
            tdir = runs_root / model / "original" / env
            total_steps = 0
            vec_steps = 0
            sample = ""
            for rdir in sorted(tdir.glob("run_*")):
                sf = rdir / "steps.jsonl"
                if not sf.exists():
                    continue
                for line in sf.read_text(encoding="utf-8", errors="replace").splitlines():
                    rec = json.loads(line)
                    if rec.get("t", 0) == 0:
                        continue
                    total_steps += 1
                    fb = rec.get("feedback") or ""
                    if (
                        "I would try the target" in fb
                        or "One thing to try is to go to" in fb
                        or ACTION_VEC_RE.search(fb)
                    ):
                        vec_steps += 1
                        if not sample:
                            sample = " ".join(fb.split())[:180]
            pct = (100.0 * vec_steps / total_steps) if total_steps else 0.0
            rows.append({
                "model": model,
                "env": env,
                "task": task,
                "total_steps": total_steps,
                "steps_with_action_vec": vec_steps,
                "pct_with_action_vec": f"{pct:.2f}",
                "sample_feedback": sample,
            })
    return rows


def analyze_facts_failures(runs_root: pathlib.Path) -> list[dict]:
    rows = []
    for model in MODELS:
        for env, task in ALL_TASKS:
            tdir = runs_root / model / "facts" / env
            obj_key = OBJ_KEY_BY_TASK[task]
            n_runs = 0
            succ_runs = 0
            failed_runs = 0
            total_steps = 0
            stage1_steps = 0
            stage1_copy_steps = 0
            failed_stuck_stage1 = 0
            repeat_steps = 0
            max_consec_repeat = 0
            blocked_note_steps = 0
            failed_with_blocked = 0
            failed_min_dists = []

            for rdir in sorted(tdir.glob("run_*")):
                sf = rdir / "steps.jsonl"
                if not sf.exists():
                    continue
                n_runs += 1
                recs = [json.loads(line) for line in sf.read_text(encoding="utf-8", errors="replace").splitlines()]
                ep_succ = any((r.get("info") or {}).get("success") for r in recs)
                if ep_succ:
                    succ_runs += 1
                else:
                    failed_runs += 1

                max_stage_seen = 0
                ep_blocked = False
                ep_min_dist = None
                prev_act = None
                streak = 0
                ep_max_streak = 0

                for i, r in enumerate(recs):
                    fb = r.get("feedback") or ""
                    m = STAGE_RE.search(fb)
                    if m:
                        max_stage_seen = max(max_stage_seen, int(m.group(1)))

                    t = r.get("t", 0)
                    if t >= 1:
                        total_steps += 1
                        if any(
                            k in fb
                            for k in (
                                "stopped short of your target",
                                "The hand did not go down",
                                "stopped moving",
                            )
                        ):
                            blocked_note_steps += 1
                            ep_blocked = True

                        prev_rec = recs[i - 1] if i > 0 else {}
                        prev_fb = prev_rec.get("feedback") or ""
                        pm = STAGE_RE.search(prev_fb)
                        in_stage1 = bool(pm and int(pm.group(1)) == 1)
                        act_vec = parse_vec(r.get("action"))

                        if in_stage1:
                            stage1_steps += 1
                            if obj_key is not None and act_vec is not None:
                                obj_vec = parse_obs_vec(prev_rec.get("observation"), obj_key)
                                d = euclid3(act_vec, obj_vec)
                                if d is not None and d <= 0.015:
                                    stage1_copy_steps += 1

                        if act_vec is not None and len(act_vec) >= 4:
                            rounded = tuple(round(x, 3) for x in act_vec[:4])
                            if prev_act is not None and rounded == prev_act:
                                repeat_steps += 1
                                streak += 1
                            else:
                                streak = 1
                            prev_act = rounded
                            ep_max_streak = max(ep_max_streak, streak)

                        d_targ = (r.get("info") or {}).get("obj_to_target")
                        if d_targ is not None:
                            d_val = float(d_targ)
                            ep_min_dist = d_val if ep_min_dist is None else min(ep_min_dist, d_val)

                max_consec_repeat = max(max_consec_repeat, ep_max_streak)
                if not ep_succ:
                    if max_stage_seen == 1:
                        failed_stuck_stage1 += 1
                    if ep_blocked:
                        failed_with_blocked += 1
                    if ep_min_dist is not None:
                        failed_min_dists.append(ep_min_dist)

            pct_s1 = (100.0 * stage1_steps / total_steps) if total_steps else 0.0
            pct_rep = (100.0 * repeat_steps / total_steps) if total_steps else 0.0
            pct_copy = (100.0 * stage1_copy_steps / stage1_steps) if (stage1_steps and obj_key is not None) else 0.0
            med_dist = f"{statistics.median(failed_min_dists):.4f}" if failed_min_dists else ""
            rows.append({
                "model": model,
                "env": env,
                "task": task,
                "n_runs": n_runs,
                "success_count": succ_runs,
                "failed_runs": failed_runs,
                "total_steps": total_steps,
                "pct_steps_stage1": f"{pct_s1:.2f}",
                "failed_stuck_stage1": failed_stuck_stage1,
                "pct_steps_repeat_action": f"{pct_rep:.2f}",
                "max_consec_repeat": max_consec_repeat,
                "blocked_note_steps": blocked_note_steps,
                "failed_with_blocked": failed_with_blocked,
                "pct_stage1_copy_obj_pos": f"{pct_copy:.2f}",
                "median_min_obj_to_target_failed": med_dist,
            })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze original feedback leakage and facts failure modes.")
    ap.add_argument("--runs-root", type=pathlib.Path, default=pathlib.Path("runs"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    ap.add_argument("--json", action="store_true", help="Print JSON payload to stdout.")
    args = ap.parse_args()

    leakage = analyze_original_leakage(args.runs_root)
    failures = analyze_facts_failures(args.runs_root)

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for name, rows in [("original_leakage.csv", leakage), ("facts_failure_modes.csv", failures)]:
            if not rows:
                continue
            with (args.out_dir / name).open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)

    if args.json or args.out_dir is None:
        print(json.dumps({"original_leakage": leakage, "facts_failure_modes": failures}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
