"""Nine matched student decisions from three verified frozen simulator states."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from assembly import MOCAP_HIGH, MOCAP_LOW, emit, parse_action
from feedback import HANDCRAFTED, MAX_BYTES, explain_grasping, explain_rising, extract, interpret
from lift_cue import LIFT_WHEN, lift_candidate_feedback, load_lift_candidate
from pilot import LocalLM, frame_writer
from probe_grasp_rise import restore_and_execute
from provenance import CONFIG_DIR, git_commit

DESIGN = CONFIG_DIR / "synthesized-rise-cue-design.json"


def hash_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def entering_features(row):
    return extract(row["visible_before"], row["action"], row["visible_after"])


def load_frozen_case(run, seed, base_arm):
    path = run / "trajectories" / f"{seed}-empty_close-{base_arm}.jsonl"
    with path.open(encoding="utf-8") as file:
        tape = [row for row in map(json.loads, file) if row["kind"] == "transition"]
    assert len(tape) == 30
    for index, row in enumerate(tape, 1):
        assert row["index"] == index and row["injected"] == (index <= 5)
    position = next(index for index in range(5, len(tape)) if all(
        getattr(entering_features(tape[index - 1]), key) == value for key, value in LIFT_WHEN.items()
    ))
    previous = tape[position - 1]
    original = tape[position]
    features = entering_features(previous)
    base = explain_grasping(interpret(HANDCRAFTED, features))
    assert original["before"] == previous["after"]
    assert base.text == previous["visible_feedback"]
    messages = original["call"]["messages"]
    assert len(messages) == 2 and messages[1]["role"] == "user"
    return tape[:position], original, features, base


def run_probe(output, model_config, seed, arm, history, original, feedback, base, design):
    at = original["index"]
    name = f"{seed}-empty_close-{arm}-probe"
    original_prompt = original["call"]["messages"][-1]["content"]
    marker = f"Latest feedback: {base.text}\nLatest suggested action: null"
    replacement = f"Latest feedback: {feedback.text}\nLatest suggested action: null"
    assert original_prompt.count(marker) == 1
    assert len(feedback.text.encode("ascii")) <= MAX_BYTES
    prompt = original_prompt.replace(marker, replacement)
    assert prompt.replace(replacement, marker, 1) == original_prompt
    state = original["before"]
    lm = LocalLM(model_config, model_config["student_seeds"][str(seed)])
    with (output / "trajectories" / f"{name}.jsonl").open("x", encoding="utf-8") as tape:
        emit(tape, dict(kind="reset", episode=name, observation=original["visible_before"],
                        task_hash=state["task_hash"]))
        content, _ = lm.generate(prompt)
        try:
            raw_action = parse_action(content)
        except ValueError as error:
            emit(tape, dict(kind="invalid_action", episode=name, index=at, call=lm.last,
                            action_text=content, error=str(error)))
            return dict(seed=seed, arm=arm, episode=name, decision=at, valid_action=False,
                        action_gate_pass=False, one_step_lift=False, success=False)
        action = np.r_[np.clip(raw_action[:3], MOCAP_LOW, MOCAP_HIGH), raw_action[3]]
        execution = {}

        def observe(wrapper, next_obs, row):
            capture = frame_writer(output / "trajectories", name, wrapper, 1)
            execution.update(row, visible_feedback=feedback.text, frame=capture(at),
                             visible_before=original["visible_before"], visible_after=next_obs["observation"])

        after = restore_and_execute(seed, history, action, observe=observe)
        assert execution["before"] == state
        emit(tape, dict(kind="transition", episode=name, index=at, injected=False,
                        raw_action=raw_action.tolist(), call=lm.last, **execution))
    settings = design["primary_gate"]
    raw_target_delta = float(raw_action[2] - state["hand"][2])
    executed_target_delta = float(action[2] - state["hand"][2])
    rise_pass = min(raw_target_delta, executed_target_delta) >= settings["minimum_rise_target_m"]
    grip_pass = raw_action[3] >= settings["minimum_grip"]
    delta = after["wrench"][2] - state["wrench"][2]
    separation = math.dist(after["hand"], after["wrench"])
    lift = delta > design["physical_lift_delta_m"] and after["aperture"] < 0.65 and separation < 0.065
    return dict(seed=seed, arm=arm, episode=name, decision=at, valid_action=True,
                entering_aperture=state["aperture"], entering_hand_z=state["hand"][2],
                base_user_prompt_sha256=hash_text(original_prompt),
                grip_retained=bool(grip_pass), raw_target_rise_m=raw_target_delta,
                executed_target_rise_m=executed_target_delta, raw_action=raw_action.tolist(),
                executed_action=action.tolist(), action_gate_pass=bool(grip_pass and rise_pass),
                post_aperture=after["aperture"], wrench_rise_m=delta, post_hand_wrench_distance=separation,
                one_step_lift=lift, success=bool(execution["success"]), feedback_bytes=len(feedback.text.encode("ascii")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base_run", type=Path)
    parser.add_argument("candidate_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    design = json.loads(DESIGN.read_text(encoding="utf-8"))
    base = json.loads((args.base_run / "config.json").read_text(encoding="utf-8"))
    assert base["seeds"] == design["dev_seeds"] and base["split"] == "phase1_dev"
    assert base["model"] == design["student"] and base["post_reopen"] and base["horizon"] == design["original_horizon"]
    assert base["decoder_map"][design["base_arm"]] == "workspace"
    assert base["harmony_prefill"] and base["latest_feedback_field"]
    with urlopen(f"http://127.0.0.1:{base['port']}/props", timeout=8) as reply:
        server = json.load(reply)
    assert server["model_alias"] == base["model"] and server["total_slots"] == design["student_parallel_slots"]
    teacher = json.loads((args.candidate_dir / "teacher_call.json").read_text(encoding="utf-8"))
    source = (args.candidate_dir / "candidate.json").read_text(encoding="utf-8")
    assert teacher["status"] == "validated" and teacher["protocol"] == design["protocol"]
    assert teacher["candidate_sha256"] == hash_text(source) and teacher["request_count"] == 1
    candidate = load_lift_candidate(source)
    config = {key: base[key] for key in (
        "model", "model_sha256", "server_version", "port", "max_tokens", "action_grammar", "temperature",
        "system_prompt", "system_prompt_sha256", "harmony_prefill", "student_seeds", "seeds", "faults", "horizon",
    )}
    config.update(arms=design["arms"], design=design, candidate_sha256=hash_text(source),
                  teacher_model=teacher["model_version"], base_run=str(args.base_run),
                  transport="llama.cpp Harmony prefilling, one slot, sequential", student_step_budget_per_trial=1,
                  git_commit=git_commit())
    (args.output / "trajectories").mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    records = []
    with ((args.output / "episodes.jsonl").open("x", encoding="utf-8") as episodes,
          (args.output / "frozen-prefixes.jsonl").open("x", encoding="utf-8") as prefixes):
        for seed, order in zip(design["dev_seeds"], design["variant_order"]):
            history, original, features, baseline = load_frozen_case(args.base_run, seed, design["base_arm"])
            emit(prefixes, dict(seed=seed, decision=original["index"], prefix=history))
            arms = {"L3": baseline, "L3R": explain_rising(baseline, features),
                    "L3C": lift_candidate_feedback(baseline, features, candidate)}
            for arm in order.split("/"):
                record = run_probe(args.output, config, seed, arm, history, original, arms[arm], baseline, design)
                records.append(record)
                emit(episodes, dict(record, status="completed"))
                print(seed, arm, record["action_gate_pass"], record.get("wrench_rise_m"), flush=True)
    groups = {}
    for arm in design["arms"]:
        rows = [row for row in records if row["arm"] == arm]
        assert len(rows) == len(design["dev_seeds"])
        groups[arm] = dict(trials=len(rows), valid_actions=sum(row["valid_action"] for row in rows),
                           action_gate_passes=sum(row["action_gate_pass"] for row in rows),
                           one_step_lifts=sum(row["one_step_lift"] for row in rows))
    gate = groups["L3C"]["action_gate_passes"] >= design["primary_gate"]["minimum_passing_seeds"]
    summary = dict(groups=groups, candidate_passes_gate=gate, records=records)
    (args.output / "probe-results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"groups": groups, "candidate_passes_gate": gate}, indent=2))


if __name__ == "__main__":
    main()
