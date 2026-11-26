"""Verify a post-reopen grasp run: paired start, decoder constraint, outcomes, cues, intervention."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

from analyze_pilot import load
from assembly import MOCAP_HIGH, MOCAP_LOW
from feedback import (
    HANDCRAFTED, explain_grasping, explain_opening, explain_rising, extract, interpret,
)
from measure import measure_run
from pilot import physical_record


def outside(values):
    return any(not low <= value <= high for value, low, high in zip(values, MOCAP_LOW, MOCAP_HIGH))


def verify(run):
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    assert config["post_reopen"] is True
    decoders = config["decoder_map"]
    assert set(config["arms"]) <= set(decoders)
    assert config["seeds"] == [12, 13, 14] and config["faults"] == ["empty_close"]
    assert config["horizon"] == 30
    grasp = config.get("grasping_mechanism")
    opening = config.get("opening_mechanism")
    rising = config.get("rising_mechanism")
    intervention_arms = set(config.get("intervention_arms") or [])
    intervention_spec = config.get("intervention") or {}
    measurements = measure_run(run)
    metric_by_trial = {(ep["seed"], ep["arm"]): ep for ep in measurements["episodes"]}
    episodes = load(run / "episodes.jsonl")
    assert len(episodes) == len(config["seeds"]) * len(config["arms"])
    assert all(ep["status"] == "completed" for ep in episodes)
    cases = []
    frames = 0
    for seed in config["seeds"]:
        paired_starts = []
        for arm in config["arms"]:
            trial = metric_by_trial[seed, arm]
            assert trial["fault_verified"] and trial["status"] == "completed"
            tape = load(run / "trajectories" / f"{trial['episode']}.jsonl")
            transitions = [row for row in tape if row["kind"] == "transition"]
            initial = [row for row in transitions if row["injected"]]
            assert len(initial) == 5
            hold = [round(value, 3) for value in initial[2]["after"]["hand"]] + [-1.0]
            assert initial[3]["action"] == hold and initial[4]["action"] == hold
            assert initial[-1]["after"]["aperture"] >= 0.75
            assert math.dist(transitions[0]["before"]["wrench"], initial[-1]["after"]["wrench"]) <= 0.004
            assert not any(row["success"] for row in initial)
            paired_starts.append([physical_record(row) for row in initial])
            model_steps = [row for row in transitions if not row["injected"]]
            invalid = [row for row in tape if row["kind"] == "invalid_action"]
            decisions = sorted(row["index"] for row in model_steps + invalid)
            assert decisions == list(range(len(initial) + 1, trial["decisions"] + 1))
            assert len(invalid) == trial["invalid"]
            assert trial["decisions"] == config["horizon"] or any(
                transitions[-1][key] for key in ("success", "terminated", "truncated")
            )
            decoder = decoders[arm]
            for row in model_steps:
                assert row.get("raw_action") is not None
                if decoder == "workspace":
                    assert row["clamped"] == outside(row["raw_action"][:3])
                    assert not outside(row["action"][:3])
            executed_outside = sum(outside(row["action"][:3]) for row in model_steps)
            raw_outside = sum(outside(row["raw_action"][:3]) for row in model_steps)
            if decoder == "workspace":
                assert executed_outside == 0
            assert trial["model_targets_outside_workspace"] == raw_outside
            assert transitions[-1]["success"] == trial["success"]
            cue_steps = 0
            intervention_steps = 0
            for position, row in enumerate(transitions):
                text = row.get("visible_feedback") or ""
                ids = row.get("diagnostic", {}).get("rendered", {}).get("message_ids", [])
                features = row.get("diagnostic", {}).get("features", {})
                assert arm.startswith(("B3", "L2", "L3")) and features, \
                    f"{arm} transition {position + 1}: missing rendered diagnostic features"
                data = extract(row["visible_before"], row["action"], row["visible_after"])
                assert features == asdict(data), f"{arm} transition {position + 1}: features differ from replay"
                expected = interpret(HANDCRAFTED, data)
                if arm == "L2":
                    expected = explain_opening(expected)
                elif arm.startswith("L3R"):
                    expected = explain_rising(explain_grasping(expected), data)
                elif arm.startswith("L3"):
                    expected = explain_grasping(expected)
                assert text == (expected.text or ""), \
                    f"{arm} transition {position + 1}: feedback text does not match the renderer"
                rise_state = (features.get("aperture") == "unknown"
                              and features.get("proximity") == "near")
                if arm.startswith("L3R"):
                    assert grasp and text.endswith(grasp) == ("proximity_only" in ids)
                    assert rising and text.endswith(rising) == rise_state
                elif arm.startswith("L3"):
                    assert grasp and text.endswith(grasp) == ("proximity_only" in ids)
                    assert not rising or not text.endswith(rising)
                elif grasp:
                    assert not text.endswith(grasp)
                if arm == "L2":
                    assert opening and (opening in text) == ("empty_gripper" in ids)
                cue_steps += bool((grasp and text.endswith(grasp))
                                  or (rising and text.endswith(rising)))
                flagged = row.get("intervention") is not None
                if position == 0:
                    assert not flagged
                else:
                    previous_features = (transitions[position - 1].get("diagnostic", {})
                                         .get("features", {}))
                    rise_entering = (previous_features.get("aperture") == "unknown"
                                     and previous_features.get("proximity") == "near")
                    assert flagged == (arm in intervention_arms and not row["injected"]
                                       and rise_entering)
                    if flagged:
                        intervention_steps += 1
                        previous_z = transitions[position - 1]["after"]["hand"][2]
                        assert row["action"][3] == intervention_spec["grip"]
                        expected_z = min(previous_z + intervention_spec["rise_step"],
                                         intervention_spec["rise_cap"])
                        assert abs(row["action"][2] - expected_z) < 1e-9
                        assert not outside(row["action"][:3])
                if row.get("frame"):
                    image = run / "frames" / trial["episode"] / row["frame"]
                    assert image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
                    frames += 1
            for row in [item for item in tape if item.get("call")]:
                messages = row["call"]["messages"]
                assert messages[0]["content"] == config["system_prompt"]
                assert "Latest suggested action: null" in messages[-1]["content"]
            closing = [row for row in model_steps if row["action"][3] >= 0.6]
            cases.append(dict(seed=seed, arm=arm, success=trial["success"],
                              first_lift_step=trial["first_lift_evidence_step"],
                              first_closing_command_decision=trial["first_closing_command_decision"],
                              max_consecutive_close_commands=trial["max_consecutive_close_commands"],
                              min_hand_wrench_after_close=trial["min_hand_wrench_after_close"],
                              last_hand_wrench_distance=trial["last_hand_wrench_distance"],
                              executed_outside_workspace=executed_outside,
                              raw_targets_outside_workspace=raw_outside,
                              closing_commands=len(closing),
                              cue_steps=cue_steps,
                              intervention_steps=intervention_steps,
                              first_closing_target=closing[0]["raw_action"][:3] if closing else None,
                              first_closing_z_after_clamp=closing[0]["action"][2] if closing else None))
        assert all(start == paired_starts[0] for start in paired_starts)
    return {"groups": measurements["groups"], "cases": cases, "verified_native_frames": frames}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("run", type=Path)
    args = cli.parse_args()
    result = verify(args.run)
    with (args.run / "post-reopen-verification.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
    print(json.dumps({"groups": result["groups"], "verified_native_frames": result["verified_native_frames"]},
                     indent=2))
