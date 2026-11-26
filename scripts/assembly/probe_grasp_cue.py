"""Paired one-step language probe on the post-reopen grasp decisions."""

import argparse
import json
from pathlib import Path

import numpy as np

from assembly import MOCAP_HIGH, MOCAP_LOW, audit_state, emit, environment, parse_action, step
from feedback import GRASP_MECHANISM
from pilot import LocalLM, physical_record

PROXIMITY = "The open gripper is near the wrench. Proximity does not confirm a grasp."
UNCERTAIN = "This observation does not verify a grasp."
TRIGGERS = (PROXIMITY, UNCERTAIN)


def entering_feedback(transitions, position):
    """Feedback displayed at a decision: the previous tape row's visible feedback."""
    if position == 0:
        raise ValueError("Probe decisions must follow at least one recorded row")
    return transitions[position - 1]["visible_feedback"]


def restore_and_execute(seed, history, action):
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
        return executed["after"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads((args.run / "config.json").read_text())
    assert config["arms"] == ["B3-box", "B3-workspace"]
    assert config["decoder_map"]["B3-workspace"] == "workspace"
    base_arm = "B3-workspace"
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
            moments = [("first_post_prefix", 0)]
            close_at = next((k for k, row in enumerate(model_rows) if row["action"][3] >= 0.6), None)
            if close_at is None:
                close_at = next(k for k, row in enumerate(model_rows)
                                if (entering_feedback(transitions, len(transitions) - len(model_rows) + k)
                                    or "").startswith(PROXIMITY))
            moments.append(("first_close_or_proximity", close_at))
            lm = LocalLM(decoding, config["student_seeds"][str(seed)])
            for name, k in moments:
                position = len(transitions) - len(model_rows) + k
                entering = entering_feedback(transitions, position)
                assert any((entering or "").startswith(trigger) for trigger in TRIGGERS), entering
                original = model_rows[k]
                messages = original["call"]["messages"]
                last = messages[-1]["content"]
                marker = f"Latest feedback: {entering}\nLatest suggested action: null"
                assert last.count(marker) == 1
                changed = last.replace(marker, f"Latest feedback: {entering} {GRASP_MECHANISM}"
                                               "\nLatest suggested action: null")
                content, _ = lm.generate(changed)
                cue_raw = parse_action(content)
                constrained = np.clip(np.asarray(cue_raw[:3], dtype=float), MOCAP_LOW, MOCAP_HIGH)
                cue_executed = np.r_[constrained, cue_raw[3]]
                after = restore_and_execute(seed, transitions[:position], cue_executed)
                data = dict(seed=seed, moment=name, decision=k + 1, entering_feedback=entering,
                            cue=GRASP_MECHANISM,
                            original_raw=original["raw_action"], original_executed=original["action"],
                            original_aperture=original["after"]["aperture"],
                            cue_raw=cue_raw.tolist(), cue_executed=cue_executed.tolist(),
                            cue_aperture=after["aperture"], cue_wrench_z=after["wrench"][2],
                            changed=bool(np.any(np.asarray(cue_raw) != np.asarray(original["raw_action"]))),
                            original_user_message=last, cue_user_message=changed, usage=lm.last.get("usage"))
                emit(writer, data)
                print(seed, name, f"decision {k + 1}",
                      f"grip {original['raw_action'][3]:.1f} -> {cue_raw[3]:.1f}",
                      f"raw_xyz {[round(v, 3) for v in original['raw_action'][:3]]}"
                      f" -> {[round(v, 3) for v in cue_raw[:3]]}",
                      f"aperture {data['original_aperture']:.3f} -> {data['cue_aperture']:.3f}",
                      f"changed={data['changed']}", flush=True)


if __name__ == "__main__":
    main()
