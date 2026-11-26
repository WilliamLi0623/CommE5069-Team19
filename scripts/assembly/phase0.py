"""Phase 0 Assembly baseline using unmodified LLF-Bench and MetaWorld."""

import argparse
import importlib.metadata as md
import json
import platform
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

from assembly import (
    ACTIONS,
    BANK_SEED,
    ENV_ID,
    audit_state,
    emit,
    environment,
    fault_action,
    fault_outcome,
    load_manifest,
    parse_skyline,
    step,
)
from provenance import git_commit

CASES = ("noop", "random", "expert", "printed_future", "open_then_future",
         "closed_approach", "reopen_recover", *ACTIONS[1:])


def wilson(count, total):
    p = count / total
    z = 1.95996398454
    center = (p + z*z / (2*total)) / (1 + z*z/total)
    half = z * (p*(1-p)/total + z*z/(4*total*total))**0.5 / (1 + z*z/total)
    return [max(0.0, center-half), min(1.0, center+half)]


def versions():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": git_commit(),
        **{key: md.version(key) for key in ("llfbench", "metaworld", "mujoco", "gymnasium", "numpy")},
    }


def run_case(seed, horizon, case, writer):
    rng = np.random.default_rng(seed)
    with environment(paraphrase=0) as (env, wrapper, chain):
        obs, _ = env.reset(seed=seed)
        initial = obs
        state = audit_state(wrapper)
        task = state["task_hash"]
        tape = []
        prefix = []
        for index in range(horizon):
            action = fault_action(case, index, state) if case in ACTIONS else None
            if action is not None:
                source = "manual_fault"
            elif case == "noop" or (case == "printed_future" and index == 0):
                action, source = np.r_[state["hand"], 0.0], "hold_current_position"
            elif case == "random":
                action = rng.uniform([-0.5, 0.4, 0.05, 0.0], [0.5, 1.0, 0.5, 1.0])
                source = "uniform_workspace"
            elif case == "open_then_future" and index < 2:
                action, source = fault_action("open_at_handle", index, state), "manual_open_approach"
            elif case in ("printed_future", "open_then_future"):
                action, source = parse_skyline(obs["feedback"]), "printed_expert_rounded"
            elif case == "closed_approach" and index < 6:
                if index < 3:
                    target = state["hand"]
                else:
                    z = 0.10 if index == 3 else 0.03
                    target = np.array(state["wrench"]) + [-0.02, 0.0, z]
                action, source = np.r_[target, 1.0], "manual_closed_approach"
            elif case == "reopen_recover" and index < 5:
                if index < 3:
                    action = fault_action("empty_close", index, state)
                elif index == 3:
                    action = np.r_[np.array(state["wrench"]) + [-0.02, 0.0, 0.1], -1.0]
                else:
                    action = np.r_[np.array(state["wrench"]) + [-0.02, 0.0, 0.03], 0.6]
                source = "manual_reopen_recover"
            else:
                action, source = wrapper.expert_action, "upstream_expert_wrapper"

            next_obs, row = step(env, wrapper, action, state)
            row.update(
                case=case, seed=seed, horizon=horizon, index=index + 1, source=source,
                visible_before=obs["observation"], visible_after=next_obs["observation"],
                instruction=initial["instruction"], next_expert_action=wrapper.expert_action.tolist(),
            )
            emit(writer, row)
            tape.append(row)
            if source == "manual_fault":
                prefix.append(row)
            state = row["after"]
            obs = next_obs
            if row["success"] or row["truncated"] or row["terminated"]:
                break
        last = tape[-1]
        verified = fault_outcome(case, prefix) if case in ACTIONS[1:] else None
        return dict(
            case=case, seed=seed, horizon=horizon, task_hash=task,
            success=last["success"], terminated=last["terminated"], truncated=last["truncated"],
            steps=len(tape), low_steps=state["low_steps"], return_sum=sum(t["reward"] for t in tape),
            fault_verified=None if verified is None else bool(verified),
            prefix_steps=len(prefix), chain=chain,
        )


def run_native(seed, writer):
    with environment(paraphrase=0) as (env, wrapper, _):
        env.reset(seed=seed)
        native = wrapper.mw_env
        observation = wrapper.current_observation
        for index in range(1, 601):
            action = wrapper.mw_policy.get_action(observation)
            next_observation, reward, terminated, truncated, info = native.step(action)
            success = bool(info["success"])
            emit(writer, dict(seed=seed, index=index, observation=observation.tolist(),
                              action=action.tolist(), next_observation=next_observation.tolist(),
                              reward=float(reward), success=success,
                              terminated=terminated, truncated=truncated))
            observation = next_observation
            if success or terminated or truncated:
                break
        return dict(seed=seed, success=success, low_steps=index,
                    terminated=terminated, truncated=truncated)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=None, help="Smoke-run first N train seeds")
    args = parser.parse_args()
    manifest = load_manifest()
    seeds = manifest["phase0_train"][:args.limit]
    assert seeds
    args.output.mkdir(parents=True, exist_ok=False)
    versions_and_config = dict(
        versions=versions(), env_id=ENV_ID, benchmark_bank_seed=BANK_SEED,
        construction="upstream gym registration",
        raw_native_limit=600, paraphrase_index=0, selected_seeds=seeds, all_manifest=manifest,
        cases=CASES, horizons=manifest["diagnostic_horizons"],
    )
    (args.output / "config.json").write_text(json.dumps(versions_and_config, indent=2))
    groups = defaultdict(list)
    native = []
    warnings.filterwarnings("once", message=r"Constant\(s\) may be too high.*")
    with (
        (args.output / "transitions.jsonl").open("x") as transitions,
        (args.output / "episodes.jsonl").open("x") as episodes,
        (args.output / "native.jsonl").open("x") as native_transitions,
    ):
        for seed in seeds:
            for horizon in manifest["diagnostic_horizons"]:
                for case in CASES:
                    result = run_case(seed, horizon, case, transitions)
                    emit(episodes, result)
                    groups[case, horizon].append(result)
            native.append(run_native(seed, native_transitions))
            print(f"Phase 0 seed {seed} complete", flush=True)
    metrics = []
    for (case, horizon), rows in groups.items():
        count = sum(row["success"] for row in rows)
        metrics.append(dict(case=case, horizon=horizon, successes=count, total=len(rows),
                            ci95=wilson(count, len(rows)),
                            verified=sum(row["fault_verified"] is True for row in rows),
                            success_steps=[row["steps"] for row in rows if row["success"]]))
    summary = dict(high_level=metrics, native=native)
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
