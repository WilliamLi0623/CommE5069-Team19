"""Validate the matched probe and check mechanical feasibility on the same states."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from assembly import MOCAP_HIGH, MOCAP_LOW, parse_action
from feedback import MAX_BYTES, RISE_MECHANISM
from lift_cue import CUE_CHOICES, load_lift_candidate
from pilot import grasp_intervention
from probe_grasp_rise import restore_and_execute
from probe_synthesized_lift import load_frozen_case


def rows(path):
    with path.open(encoding="utf-8") as file:
        return list(map(json.loads, file))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("candidate_dir", type=Path)
    args = parser.parse_args()
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((args.run / "probe-results.json").read_text(encoding="utf-8"))
    design = config["design"]
    candidate_text = (args.candidate_dir / "candidate.json").read_text(encoding="utf-8")
    candidate = load_lift_candidate(candidate_text)
    assert hashlib.sha256(candidate_text.encode()).hexdigest() == config["candidate_sha256"]
    _, (selected,) = candidate.rules[0]
    recorded_prefixes = {row["seed"]: row for row in rows(args.run / "frozen-prefixes.jsonl")}
    episodes = rows(args.run / "episodes.jsonl")
    by_case = {(row["seed"], row["arm"]): row for row in episodes}
    assert len(episodes) == len(by_case) == 9
    reference = []
    verified_frames = 0
    compared = 0
    for seed in design["dev_seeds"]:
        previous, source, features, base = load_frozen_case(Path(config["base_run"]), seed, design["base_arm"])
        assert previous == recorded_prefixes[seed]["prefix"]
        expected = source["call"]["messages"][-1]["content"]
        expected_marker = f"Latest feedback: {base.text}\nLatest suggested action: null"
        assert expected.count(expected_marker) == 1
        for arm, ending in {"L3": "", "L3R": RISE_MECHANISM, "L3C": CUE_CHOICES[selected]}.items():
            episode = by_case[seed, arm]
            reset, row = rows(args.run / "trajectories" / f"{episode['episode']}.jsonl")
            assert reset["kind"] == "reset" and row["kind"] == "transition"
            assert row["index"] == source["index"] and row["before"] == source["before"]
            assert row["visible_before"] == source["visible_before"]
            text = f"{base.text} {ending}".rstrip()
            assert row["visible_feedback"] == text and len(text.encode("ascii")) <= MAX_BYTES
            replacement = f"Latest feedback: {text}\nLatest suggested action: null"
            assert row["call"]["messages"] == [
                source["call"]["messages"][0],
                {"role": "user", "content": expected.replace(expected_marker, replacement)},
            ]
            raw = parse_action(row["call"]["response"])
            assert raw.tolist() == episode["raw_action"] == row["raw_action"]
            actual = np.r_[np.clip(raw[:3], MOCAP_LOW, MOCAP_HIGH), raw[3]]
            assert actual.tolist() == episode["executed_action"] == row["action"]
            state = row["before"]
            delta = min(raw[2], actual[2]) - state["hand"][2]
            passed = actual[3] >= design["primary_gate"]["minimum_grip"] and delta >= design["primary_gate"]["minimum_rise_target_m"]
            assert bool(passed) == episode["action_gate_pass"]
            delta_wrench = row["after"]["wrench"][2] - state["wrench"][2]
            assert delta_wrench == episode["wrench_rise_m"]
            image = args.run / "frames" / episode["episode"] / row["frame"]
            assert image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
            verified_frames += 1
            compared += 1

        # Post-hoc evaluator reference. Keep the student's executed XY and apply
        # the same earlier keep-closed/rise intervention without querying either model.
        student = by_case[seed, "L3C"]
        state = source["before"]
        forced, intervened = grasp_intervention(
            np.array(student["executed_action"]),
            {"aperture": features.aperture, "proximity": features.proximity}, state["hand"][2],
        )
        assert intervened and forced[:2].tolist() == student["executed_action"][:2]
        after = restore_and_execute(seed, previous, forced)
        rise = after["wrench"][2] - state["wrench"][2]
        separation = math.dist(after["hand"], after["wrench"])
        reference.append(dict(seed=seed, frozen_decision=source["index"],
                              entering_aperture=state["aperture"], forced_action=forced.tolist(),
                              wrench_rise_m=rise, aperture=after["aperture"], separation_m=separation,
                              one_step_lift=rise > design["physical_lift_delta_m"]
                              and after["aperture"] < 0.65 and separation < 0.065))

    for arm in design["arms"]:
        arm_rows = [row for row in episodes if row["arm"] == arm]
        assert summary["groups"][arm]["action_gate_passes"] == sum(row["action_gate_pass"] for row in arm_rows)
        assert summary["groups"][arm]["one_step_lifts"] == sum(row["one_step_lift"] for row in arm_rows)
    result = dict(verified_matched_decisions=compared, verified_native_frames=verified_frames,
                  candidate_cue=selected, evaluator_reference=reference)
    with (args.run / "probe-verification.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
