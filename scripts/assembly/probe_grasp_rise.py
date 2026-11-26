"""Paired one-step probe for the rise mechanism on the mid-close-near state."""

import argparse
import json
from pathlib import Path

import numpy as np

from assembly import MOCAP_HIGH, MOCAP_LOW, audit_state, emit, environment, parse_action, step
from feedback import RISE_MECHANISM
from pilot import LocalLM, physical_record


def restore_and_execute(seed, history, action, *, observe=None):
    """Replay recorded rows, assert physical equality, then execute one new action."""
    with environment("n", paraphrase=0) as (env, wrapper, _):
        obs, _ = env.reset(seed=seed)
        state = audit_state(wrapper)
        for expected in history:
            next_obs, actual = step(env, wrapper, parse_action(json.dumps(expected["action"])), state)
            actual.update(visible_before=obs["observation"], visible_after=next_obs["observation"])
            assert physical_record(actual) == physical_record(expected)
            obs, state = next_obs, actual["after"]
        next_obs, executed = step(env, wrapper, action, state)
        if observe is not None:
            observe(wrapper, next_obs, executed)
        return executed["after"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads((args.run / "config.json").read_text())
    assert config["arms"] == ["B3-workspace", "L3-workspace"]
    base_arm = "L3-workspace"
    decoding = {"port": config["port"], "model": config["model"], "max_tokens": config["max_tokens"],
                "action_grammar": config["action_grammar"], "system_prompt": config["system_prompt"],
                "harmony_prefill": config["harmony_prefill"]}
    with args.output.open("x") as writer:
        for seed in config["seeds"]:
            tape = [json.loads(line) for line in (
                args.run / "trajectories" / f"{seed}-empty_close-{base_arm}.jsonl"
            ).read_text().splitlines()]
            transitions = [row for row in tape if row["kind"] == "transition"]
            model_rows = [row for row in transitions if not row["injected"]]
            first_prefix = len(transitions) - len(model_rows)

            def entering_state(position):
                features = transitions[position - 1]["diagnostic"]["features"]
                return features["aperture"] == "unknown" and features["proximity"] == "near"

            k = next(k for k in range(1, len(model_rows)) if entering_state(first_prefix + k))
            position = first_prefix + k
            entering = transitions[position - 1]["visible_feedback"]
            original = model_rows[k]
            messages = original["call"]["messages"]
            last = messages[-1]["content"]
            marker = f"Latest feedback: {entering}\nLatest suggested action: null"
            assert last.count(marker) == 1
            changed = last.replace(marker, f"Latest feedback: {entering} {RISE_MECHANISM}"
                                           "\nLatest suggested action: null")
            lm = LocalLM(decoding, config["student_seeds"][str(seed)])
            content, _ = lm.generate(changed)
            cue_raw = parse_action(content)
            constrained = np.clip(np.asarray(cue_raw[:3], dtype=float), MOCAP_LOW, MOCAP_HIGH)
            cue_executed = np.r_[constrained, cue_raw[3]]
            hand_z = transitions[position - 1]["after"]["hand"][2]
            after = restore_and_execute(seed, transitions[:position], cue_executed)
            data = dict(seed=seed, moment="first_mid_close_near", decision=k + 1,
                        entering_feedback=entering, entering_hand_z=hand_z, cue=RISE_MECHANISM,
                        original_raw=original["raw_action"], original_executed=original["action"],
                        original_aperture=original["after"]["aperture"],
                        cue_raw=cue_raw.tolist(), cue_executed=cue_executed.tolist(),
                        cue_aperture=after["aperture"], cue_wrench_z=after["wrench"][2],
                        grip_retained=bool(cue_raw[3] >= 0.6),
                        rise_signal=bool(cue_raw[2] >= hand_z + 0.02),
                        changed=bool(np.any(np.asarray(cue_raw) != np.asarray(original["raw_action"]))),
                        cue_user_message=changed, usage=lm.last.get("usage"))
            emit(writer, data)
            print(seed, f"decision {k + 1}",
                  f"grip {original['raw_action'][3]:.1f} -> {cue_raw[3]:.1f}"
                  f" retained={data['grip_retained']}",
                  f"z {original['raw_action'][2]:.3f} -> {cue_raw[2]:.3f}"
                  f" (hand {hand_z:.3f}) rise={data['rise_signal']}",
                  f"aperture {data['original_aperture']:.3f} -> {data['cue_aperture']:.3f}",
                  f"wrench_z {after['wrench'][2]:.3f}", flush=True)


if __name__ == "__main__":
    main()
