"""Collect a matched-coverage 35-task multi-turn SFT dataset from feedback_mw.py Oracle play.

Tasks (35 distinct):
  - Original 8 (ORIG8): reach, hand-insert, assembly, push, button-press-topdown,
    drawer-open, door-open, stick-push
    -> Training layouts: fresh_seeds(101..130, 1) (disjoint from eval seeds 101..130)
  - 27 external STAY tasks (STAY_TASKS):
    -> Training layouts: fresh_seeds(BED_SEEDS, 1) (disjoint from eval BED_SEEDS)

Zero-leakage invariant verified before exit:
  - 0 shared layout indices between train demos and that task's eval seeds
  - 0 shared initial-observation SHA-256 hashes between train demos and that task's eval seeds
  - Uses feedback_mw.py suggested_action() self-play ONLY (no Meta-World scripted expert).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fresh_layout_seeds import fresh_seeds, layout_index  # noqa: E402
from newtasks_bed import BED_GROUPS, BED_SEEDS  # noqa: E402

ORIG8 = [
    "reach", "hand-insert", "assembly", "push",
    "button-press-topdown", "drawer-open", "door-open", "stick-push",
]
STAY_TASKS = [t for ts in BED_GROUPS.values() for t in ts if t != "dial-turn"]
CONSTANT_START_EXCLUDED = {"plate-slide-back", "plate-slide-side", "plate-slide-back-side"}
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


def suggested_action(fb: str):
    m = re.search(r"Suggested next action:\s*\[([^\]]*)\]", fb)
    if not m:
        return None
    return np.array([float(x) for x in m.group(1).split(",")], dtype=float)


def collect_task(env, prog, env_name: str, train_seeds: list[int], eval_seeds: list[int],
                 max_episodes: int, max_steps: int, mw_env):
    eval_layouts = {layout_index(s) for s in eval_seeds}
    eval_obs_hashes = set()
    for es in eval_seeds:
        obs, _ = mw_env.reset(env, es)
        obs_str = obs_to_text(obs["observation"])
        eval_obs_hashes.add(hashlib.sha256(obs_str.encode("utf-8")).hexdigest())

    kept = []
    seen_obs_hashes = set()
    skipped_eval_overlap = 0
    skipped_dup_obs = 0
    failed_oracle = 0

    for seed in train_seeds:
        if len(kept) >= max_episodes:
            break
        if layout_index(seed) in eval_layouts:
            skipped_eval_overlap += 1
            continue

        obs, info = mw_env.reset(env, seed)
        obs0_str = obs_to_text(obs["observation"])
        obs0_hash = hashlib.sha256(obs0_str.encode("utf-8")).hexdigest()
        if obs0_hash in eval_obs_hashes:
            skipped_eval_overlap += 1
            continue
        if obs0_hash in seen_obs_hashes:
            skipped_dup_obs += 1
            continue

        sys_prompt = str(obs["instruction"]).strip() + "\n\n" + FORMAT_HINT_MW
        spec = prog.make_spec(env_name, max_steps)
        st = prog.parse_state(obs["observation"], spec)
        traj = [prog.Record(state=st, info=info, stage=prog.infer_stage(spec, st, info))]
        fb = prog.make_feedback(spec, st, info, traj, level="action")

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Observation: " + obs0_str},
        ]
        done = False
        success = False
        steps_taken = 0
        for _ in range(max_steps):
            a = suggested_action(fb)
            if a is None:
                break
            a = np.clip(a, -1.0, 1.0)
            act_nums = [round(float(x), 3) for x in a]
            messages.append({
                "role": "assistant",
                "content": f"Action: [{act_nums[0]:.3f}, {act_nums[1]:.3f}, {act_nums[2]:.3f}, {act_nums[3]:.3f}]",
            })
            obs, r, term, trunc, info = env.step(str(act_nums))
            steps_taken += 1
            st = prog.parse_state(obs["observation"], spec)
            traj.append(prog.Record(state=st, info=info, action=np.array(act_nums, dtype=float),
                                    reward=r, stage=prog.infer_stage(spec, st, info)))
            fb = prog.make_feedback(spec, st, info, traj, level="action")
            success = bool(info.get("success", False))
            done = bool(term or trunc or success)
            if done:
                break
            messages.append({"role": "user", "content": "Observation: " + obs_to_text(obs["observation"])})

        if not success:
            failed_oracle += 1
            continue

        seen_obs_hashes.add(obs0_hash)
        task_short = env_name[len("llf-metaworld-"):-len("-v2")]
        kept.append({
            "env": env_name,
            "task": task_short,
            "seed": seed,
            "layout_index": layout_index(seed),
            "goal": [obs0_hash],
            "num_steps": steps_taken,
            "success": True,
            "messages": messages,
        })

    return kept, {
        "eval_seeds": len(eval_seeds),
        "train_candidates": len(train_seeds),
        "conversations": len(kept),
        "assistant_turns": sum(sum(1 for m in r["messages"] if m["role"] == "assistant") for r in kept),
        "failed_oracle": failed_oracle,
        "skipped_dup_obs": skipped_dup_obs,
        "skipped_eval_overlap": skipped_eval_overlap,
        "eval_overlap": 0 if not any(layout_index(r["seed"]) in eval_layouts or r["goal"][0] in eval_obs_hashes for r in kept) else 1,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", default=".", help="Cluster directory containing mw_env.py and feedback_mw.py")
    ap.add_argument("--program", default="feedback_mw.py")
    ap.add_argument("--out", default="sft_matched/sft_matched_32tasks.jsonl")
    ap.add_argument("--max-episodes", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--min-per-task", type=int, default=15)
    a = ap.parse_args()

    work_dir = pathlib.Path(a.work_dir).resolve()
    if str(work_dir) not in sys.path:
        sys.path.insert(0, str(work_dir))

    import mw_env  # noqa: E402
    import run_vllm_meta  # noqa: E402

    assert set(ORIG8).isdisjoint(set(STAY_TASKS)), "ORIG8 and STAY_TASKS must be disjoint"
    assert len(ORIG8) + len(STAY_TASKS) == 35

    prog, prog_path, prog_sha = run_vllm_meta.load_feedback_program(work_dir / a.program)
    orig_train_seeds, orig_used = fresh_seeds(DEV_SEEDS, 1)
    stay_train_seeds, stay_used = fresh_seeds(BED_SEEDS, 1)
    assert len(orig_used) == 18 and len(orig_train_seeds) == 32
    assert len(stay_used) == 20 and len(stay_train_seeds) == 30

    out_path = pathlib.Path(a.out)
    if not out_path.is_absolute():
        out_path = work_dir / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_rows = []
    per_task = {}
    short_tasks = []

    task_specs = [(t, "ORIG8", orig_train_seeds, DEV_SEEDS) for t in ORIG8] + [
        (t, "STAY27", stay_train_seeds, BED_SEEDS) for t in STAY_TASKS
    ]
    for task, suite, tr_seeds, ev_seeds in task_specs:
        env_name = f"llf-metaworld-{task}-v2"
        env = mw_env.make(env_name)
        try:
            rows, stat = collect_task(env, prog, env_name, tr_seeds, ev_seeds, a.max_episodes, a.max_steps, mw_env)
        finally:
            env.close()
        stat["suite"] = suite
        per_task[task] = stat
        all_rows.extend(rows)
        print(f"[{suite}] {task:28s}: {stat['conversations']:2d} eps, {stat['assistant_turns']:3d} turns "
              f"(oracle_fail={stat['failed_oracle']}, dup_obs={stat['skipped_dup_obs']}, "
              f"ev_skip={stat['skipped_eval_overlap']}, overlap={stat['eval_overlap']})",
              flush=True)
        if stat["eval_overlap"] != 0:
            raise SystemExit(f"FATAL: eval overlap detected on {task}")
        if task in CONSTANT_START_EXCLUDED:
            assert stat["conversations"] == 0 and stat["skipped_eval_overlap"] == len(tr_seeds), (task, stat)
        elif stat["conversations"] < a.min_per_task:
            short_tasks.append((task, stat["conversations"]))

    with out_path.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    jsonl_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    stats = {
        "teacher": "feedback_mw.py (level=action self-play Oracle)",
        "feedback_program_path": prog_path,
        "feedback_program_sha256_12": prog_sha,
        "jsonl_sha256": jsonl_sha,
        "total_tasks_checked": len(per_task),
        "covered_tasks": sum(1 for s in per_task.values() if s["conversations"] > 0),
        "constant_start_excluded": sorted(CONSTANT_START_EXCLUDED),
        "total_conversations": len(all_rows),
        "total_assistant_turns": sum(s["assistant_turns"] for s in per_task.values()),
        "eval_overlap_total": sum(s["eval_overlap"] for s in per_task.values()),
        "short_tasks_below_min": short_tasks,
        "per_task": per_task,
    }
    stats_path = pathlib.Path(str(out_path) + ".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_path} ({len(all_rows)} eps, {stats['total_assistant_turns']} turns, sha256={jsonl_sha[:12]})")
    if short_tasks:
        raise SystemExit(f"Tasks below --min-per-task={a.min_per_task}: {short_tasks}")


if __name__ == "__main__":
    main()
