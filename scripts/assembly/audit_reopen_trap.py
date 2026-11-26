"""Check the two-decision assay and the physical feasibility after reclosure."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np

from assembly import MOCAP_HIGH, MOCAP_LOW, parse_action
from feedback import OPEN, _visible, extract
from pilot import grasp_intervention
from probe_grasp_rise import restore_and_execute
from probe_reopen_trap import read_rows, visible_gate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    study = config["design"]
    prefix_by_seed = {row["seed"]: row for row in read_rows(args.run / "frozen-prefixes.jsonl")}
    episodes = read_rows(args.run / "episodes.jsonl")
    assert len(episodes) == 6
    by_case = {(row["seed"], row["arm"]): row for row in episodes}
    checked = frames = 0
    followup = []
    for seed in study["seeds"]:
        start = prefix_by_seed[seed]
        past = start["prefix"]
        reset_z = _visible(past[0]["visible_before"])[1][2]
        assert visible_gate(past[-1], reset_z)
        first_prompts = []
        for arm in study["student_arms"]:
            episode = by_case[seed, arm]
            tape = read_rows(args.run / "trajectories" / f"{episode['episode']}.jsonl")
            assert tape[0]["kind"] == "reset"
            actual = tape[1:]
            assert len(actual) == 2 and actual[0]["before"] == past[-1]["after"]
            assert episode["reopened"] == any(row["after"]["aperture"] >= OPEN for row in actual)
            previous = past[-1]
            for row in actual:
                assert row["kind"] == "transition" and row["before"] == previous["after"]
                raw = parse_action(row["call"]["response"])
                assert raw.tolist() == row["raw_action"]
                assert np.r_[np.clip(raw[:3], MOCAP_LOW, MOCAP_HIGH), raw[3]].tolist() == row["action"]
                msg = row["call"]["messages"][-1]["content"]
                received = row["received_feedback"] or "None"
                assert f"Latest feedback: {received}\nLatest suggested action: null" in msg
                assert (study["cue"] in received) == (arm == "L3_reopen" and visible_gate(previous, reset_z))
                assert len(received.encode("ascii")) <= study["feedback_byte_cap"]
                img = args.run / "frames" / episode["episode"] / row["frame"]
                assert img.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
                checked += 1
                frames += 1
                previous = row
            first = actual[0]["call"]["messages"][-1]["content"]
            first_prompts.append(first.replace(" " + study["cue"], ""))
            if arm != "L3_reopen":
                continue
            assert episode["reopened"]
            latest = actual[-1]
            features = extract(latest["visible_before"], latest["action"], latest["visible_after"])
            state = latest["after"]
            forced, flag = grasp_intervention(np.array(latest["action"]), asdict(features), state["hand"][2])
            result = dict(seed=seed, eligible_mid_close_near=bool(flag), aperture=state["aperture"])
            if flag:
                after = restore_and_execute(seed, past + actual, forced)
                delta = after["wrench"][2] - state["wrench"][2]
                result.update(forced_action=forced.tolist(), wrench_rise_m=delta,
                              one_step_lift=delta > 0.025 and after["aperture"] < 0.65
                              and math.dist(after["hand"], after["wrench"]) < 0.065)
            followup.append(result)
        assert len(set(first_prompts)) == 1
    result = dict(verified_paired_student_decisions=checked, frames=frames, evaluator_lift_after_reclosure=followup)
    with (args.run / "probe-verification.json").open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
