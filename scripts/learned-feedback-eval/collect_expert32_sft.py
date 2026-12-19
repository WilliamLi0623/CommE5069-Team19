"""Collect a 32-task Meta-World scripted-expert multi-turn SFT dataset on the exact 640 (task, seed) pairs
used by `sft_matched/sft_matched_32tasks.jsonl`.

Uses LLF-Bench's built-in `env.expert_action` (which wraps `metaworld.policies.Sawyer*V2Policy`,
including `peg-insert-side -> SawyerPegInsertionSideV2Policy` and `SawyerDrawerOpenV2Policy`)
to produce absolute `[x, y, z, g]` target poses matching `sft_matched_32tasks.jsonl` schema byte-for-byte.

Zero-leakage invariant verified before exit:
  - Exact same 640 (task, seed) pairs as `sft_matched_32tasks.jsonl`
  - 0 shared layout indices or t=0 observation SHA-256 hashes with evaluation seeds
  - Keeps only episodes where `info['success']` is True within `max_steps=30`
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")

ROOT = pathlib.Path("/u701/x366li/llf/team-learned-feedback")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "gen3_check"))

import mw_env  # noqa: E402
from fresh_layout_seeds import layout_index  # noqa: E402
from newtasks_bed import BED_SEEDS  # noqa: E402

ORIG8 = {
    "reach", "hand-insert", "assembly", "push",
    "button-press-topdown", "drawer-open", "door-open", "stick-push",
}
DEV_SEEDS = list(range(101, 131))

FORMAT_HINT_MW = (
    "Reply with at most two sentences of reasoning, then a final line of the form\n"
    "Action: [x, y, z, g]\n"
    "with four numbers: the target gripper position x, y, z in the same "
    "coordinates as the observation, and g = 0 to open or 1 to close the gripper."
)


class NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)


def obs_to_text(o) -> str:
    if isinstance(o, str):
        return o
    if isinstance(o, dict):
        o = {k: v for k, v in o.items() if not (isinstance(v, np.ndarray) and v.ndim >= 2)}
    return json.dumps(o, cls=NpEncoder)


def _extract_waypoints(trace: list[tuple[np.ndarray, float]], stride: int, max_steps: int) -> list[np.ndarray]:
    """Subsample a native micro-step (hand_pos, grab_effort) trace to <= max_steps macro waypoints,
    preserving gripper-sign transitions and the terminal pose."""
    n = len(trace)
    if n == 0:
        return []
    picks = set(range(stride - 1, n, stride))
    picks.add(n - 1)
    # Preserve gripper sign flips
    prev_sign = 1 if trace[0][1] >= 0.0 else -1
    for i in range(1, n):
        cur_sign = 1 if trace[i][1] >= 0.0 else -1
        if cur_sign != prev_sign:
            picks.add(i)
            prev_sign = cur_sign
    idxs = sorted(picks)
    if len(idxs) > max_steps:
        # Evenly thin while keeping terminal index
        sel = np.linspace(0, len(idxs) - 1, num=max_steps, dtype=int)
        idxs = sorted({idxs[j] for j in sel} | {idxs[-1]})
    return [np.array([trace[i][0][0], trace[i][0][1], trace[i][0][2], trace[i][1]], dtype=float) for i in idxs[:max_steps]]


def try_native_waypoint_replay(env, seed: int, max_steps: int, max_micro: int = 500):
    """Run native env.mw_policy.get_action micro-steps, extract <=max_steps waypoints, and
    strictly replay them through unmodified env.step(act_str)."""
    obs, _ = mw_env.reset(env, seed)
    env_inst = str(obs["instruction"]).strip()
    mw = env.mw_env
    pol = env.mw_policy
    raw_obs = env.current_observation
    trace: list[tuple[np.ndarray, float]] = []
    native_ok = False
    for _ in range(max_micro):
        raw_a = np.asarray(pol.get_action(raw_obs), dtype=float)
        raw_obs, _, term, trunc, info = mw.step(raw_a)
        hp = np.asarray(pol._parse_obs(raw_obs)["hand_pos"], dtype=float)
        trace.append((hp, float(raw_a[-1])))
        if info.get("success"):
            native_ok = True
            break
        if term or trunc:
            break
    if not native_ok or not trace:
        return False, None, 0

    for stride in (20, 15, 10, 25, 30):
        wps = _extract_waypoints(trace, stride=stride, max_steps=max_steps)
        if not wps:
            continue
        obs, _ = mw_env.reset(env, seed)
        obs_str = obs_to_text(obs["observation"])
        obs_hash = hashlib.sha256(obs_str.encode("utf-8")).hexdigest()
        messages = [{"role": "system", "content": env_inst + "\n\n" + FORMAT_HINT_MW}]
        ok = False
        steps = 0
        for wp in wps:
            ea = np.clip(wp, -1.0, 1.0)
            act_str = f"[{ea[0]:.3f}, {ea[1]:.3f}, {ea[2]:.3f}, {ea[3]:.3f}]"
            messages.append({"role": "user", "content": f"Observation: {obs_str}"})
            messages.append({"role": "assistant", "content": f"Action: {act_str}"})
            obs, _, term, trunc, info = env.step(act_str)
            steps += 1
            if info.get("success"):
                ok = True
                break
            if term or trunc:
                break
            obs_str = obs_to_text(obs["observation"])
        if ok:
            return True, (obs_hash, messages), steps
    return False, None, 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matched-jsonl", default=str(ROOT / "sft_matched" / "sft_matched_32tasks.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "sft_expert32" / "sft_expert32_32tasks.jsonl"))
    ap.add_argument("--max-steps", type=int, default=30)
    args = ap.parse_args()

    matched_path = pathlib.Path(args.matched_jsonl)
    pairs_by_task: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    for line in matched_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        pairs_by_task[r["task"]].append((r["env"], int(r["seed"])))

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path = out_path.with_suffix(".jsonl.stats.json")

    kept_rows = []
    per_task = {}
    total_pairs = 0
    total_solved = 0
    total_via_llf = 0
    total_via_native = 0
    total_turns = 0
    eval_overlap_total = 0

    for task in sorted(pairs_by_task):
        pairs = pairs_by_task[task]
        env_name = pairs[0][0]
        eval_seeds = DEV_SEEDS if task in ORIG8 else BED_SEEDS
        eval_layouts = {layout_index(s) for s in eval_seeds}

        env = mw_env.make(env_name, visual=False, text=True)
        if hasattr(env, "control_mode"):
            env.control_mode("absolute")
        t_llf = 0
        t_native = 0
        t_turns = 0
        t_overlap = 0
        t_err = 0
        try:
            eval_obs_hashes = set()
            for es in eval_seeds:
                eo, _ = mw_env.reset(env, es)
                eval_obs_hashes.add(hashlib.sha256(obs_to_text(eo["observation"]).encode("utf-8")).hexdigest())

            for _, seed in pairs:
                total_pairs += 1
                lidx = layout_index(seed)
                if lidx in eval_layouts:
                    t_overlap += 1
                obs, info = mw_env.reset(env, seed)
                env_inst = str(obs["instruction"]).strip()
                obs_str = obs_to_text(obs["observation"])
                obs_hash = hashlib.sha256(obs_str.encode("utf-8")).hexdigest()
                if obs_hash in eval_obs_hashes:
                    t_overlap += 1
                messages = [{"role": "system", "content": env_inst + "\n\n" + FORMAT_HINT_MW}]
                ok = False
                steps = 0
                source = "llf_expert_action"
                try:
                    for t in range(args.max_steps):
                        ea = np.asarray(env.expert_action, dtype=float)
                        ea = np.clip(ea, -1.0, 1.0)
                        act_str = f"[{ea[0]:.3f}, {ea[1]:.3f}, {ea[2]:.3f}, {ea[3]:.3f}]"
                        messages.append({"role": "user", "content": f"Observation: {obs_str}"})
                        messages.append({"role": "assistant", "content": f"Action: {act_str}"})
                        obs, _, term, trunc, info = env.step(act_str)
                        steps += 1
                        if info.get("success"):
                            ok = True
                            break
                        if term or trunc:
                            break
                        obs_str = obs_to_text(obs["observation"])

                    if not ok:
                        ok2, res2, steps2 = try_native_waypoint_replay(env, seed, args.max_steps)
                        if ok2 and res2 is not None:
                            ok = True
                            obs_hash, messages = res2
                            steps = steps2
                            source = "native_waypoint_replay"
                except Exception as exc:
                    t_err += 1
                    print(f"WARN {task} seed={seed} err={exc}", flush=True)
                    continue

                if ok:
                    if source == "llf_expert_action":
                        t_llf += 1
                    else:
                        t_native += 1
                    t_turns += steps
                    kept_rows.append({
                        "env": env_name,
                        "task": task,
                        "seed": seed,
                        "layout_index": lidx,
                        "goal": [obs_hash],
                        "num_steps": steps,
                        "success": True,
                        "source": source,
                        "messages": messages,
                    })
        finally:
            env.close()

        t_solved = t_llf + t_native
        total_solved += t_solved
        total_via_llf += t_llf
        total_via_native += t_native
        total_turns += t_turns
        eval_overlap_total += t_overlap
        per_task[task] = {
            "n_pairs": len(pairs),
            "solved": t_solved,
            "via_llf_expert_action": t_llf,
            "via_native_waypoint_replay": t_native,
            "assistant_turns": t_turns,
            "errors": t_err,
            "eval_overlap": t_overlap,
        }
        print(f"[EXPERT32] {task:26s}: {t_solved:2d}/{len(pairs):2d} (llf={t_llf:2d}, nat={t_native:2d}) turns={t_turns:3d} err={t_err} ov={t_overlap}", flush=True)

    with out_path.open("w", encoding="utf-8") as f:
        for r in kept_rows:
            f.write(json.dumps(r, cls=NpEncoder) + "\n")

    raw_bytes = out_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    stats = {
        "teacher": "hybrid: llfbench expert_action + verified native Sawyer*V2Policy waypoint replay",
        "matched_source": str(matched_path),
        "out_jsonl": str(out_path),
        "jsonl_sha256": sha,
        "jsonl_sha256_12": sha[:12],
        "n_tasks": len(per_task),
        "tasks_with_demos": sum(1 for v in per_task.values() if v["solved"] > 0),
        "total_pairs": total_pairs,
        "total_conversations": total_solved,
        "solved_via_llf_expert_action": total_via_llf,
        "solved_via_native_waypoint_replay": total_via_native,
        "total_assistant_turns": total_turns,
        "eval_overlap_total": eval_overlap_total,
        "per_task": per_task,
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"DONE_EXPERT32 solved={total_solved}/{total_pairs} (llf={total_via_llf}, nat={total_via_native}) tasks={stats['tasks_with_demos']}/32 turns={total_turns} ov={eval_overlap_total} sha12={sha[:12]}", flush=True)
    return 0 if eval_overlap_total == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
