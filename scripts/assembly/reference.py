"""Execute printed LLF expert-pose feedback verbatim as an evaluator-only control."""

import argparse
import json
from pathlib import Path

import numpy as np

from assembly import audit_state, emit, environment, load_manifest, parse_action, parse_skyline, recovery_now, step
from phase0 import versions
from pilot import frame_writer, make_prefix, physical_record


def run(output, seed, fault, horizon, frame_every, reopen=False):
    prefix, eligible = make_prefix(seed, fault)
    name = f"{seed}-{fault}-{'reopen' if reopen else 'direct'}"
    with environment("a", paraphrase=0) as (env, wrapper, _), (output / f"{name}.jsonl").open("x") as tape:
        obs, _ = env.reset(seed=seed)
        state = audit_state(wrapper)
        emit(tape, dict(kind="reset", episode=name, instruction=obs["instruction"],
                        observation=obs["observation"], task_hash=state["task_hash"]))
        capture = frame_writer(output, name, wrapper, frame_every)
        return_sum = 0.0
        recovered = False
        for index in range(horizon):
            injected = index < len(prefix)
            if injected:
                action = parse_action(json.dumps(prefix[index]["action"]))
            elif index == 0:
                action = np.r_[state["hand"], -1.0]
            else:
                action = parse_skyline(obs["feedback"])
            override = reopen and index == len(prefix)
            if override:
                # Change exactly one gripper scalar, with the upstream position still fixed.
                assert fault == "empty_close" and action[3] == 0.0
                action[3] = -1.0
            next_obs, row = step(env, wrapper, action, state)
            row.update(visible_before=obs["observation"], visible_after=next_obs["observation"])
            if injected:
                assert physical_record(row) == physical_record(prefix[index])
            if eligible and not injected and recovery_now(fault, row, prefix):
                recovered = True
            frame = None
            if capture and (index == 0 or (index + 1) % frame_every == 0 or row["success"]):
                frame = capture(index + 1)
            emit(tape, dict(kind="transition", episode=name, index=index+1, injected=injected,
                            visible_feedback=next_obs["feedback"], frame=frame, reopen_override=override,
                            **row))
            return_sum += row["reward"]
            state, obs = row["after"], next_obs
            if row["success"] or row["terminated"] or row["truncated"]:
                break
    return dict(episode=name, seed=seed, fault=fault, arm="reopen" if reopen else "direct", decisions=index+1,
                low_steps=state["low_steps"], success=row["success"], status="completed",
                task_hash=state["task_hash"], fault_verified=eligible, recovered=recovered,
                return_sum=return_sum)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--frame-every", type=int, default=2)
    parser.add_argument("--reopen", action="store_true", help="Override the first post-fault grip effort once")
    args = parser.parse_args()
    manifest = load_manifest()
    seeds, horizon = manifest["phase1_dev"], manifest["primary_horizon"]
    faults = ("empty_close",) if args.reopen else ("nominal", "empty_close")
    frames = args.frame_every
    if frames < 0:
        parser.error("--frame-every must be nonnegative")
    trajectories = args.output / "trajectories"
    trajectories.mkdir(parents=True, exist_ok=False)
    config = dict(model="Direct skyline transcription", horizon=horizon, seeds=seeds,
                  arms=["reopen" if args.reopen else "direct"], faults=faults, versions=versions(),
                  frame_every=frames, reopen_override=args.reopen)
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    with (args.output / "episodes.jsonl").open("x") as writer:
        for fault in faults:
            for seed in seeds:
                episode = run(trajectories, seed, fault, horizon, frames, args.reopen)
                emit(writer, episode)
                print(json.dumps(episode), flush=True)


if __name__ == "__main__":
    main()
