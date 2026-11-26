"""Summarize the development traces, including visible skyline uptake."""

import argparse
import json
import math
from pathlib import Path

from analyze_pilot import MOCAP_HIGH, MOCAP_LOW, load
from assembly import parse_skyline
from feedback import OPEN


def shown_suggestion(call):
    """Extract only the most recent advice shown in the actual inference prompt."""
    user = call["messages"][-1]["content"]
    structured = [line.removeprefix("Latest suggested action: ") for line in user.splitlines()
                  if line.startswith("Latest suggested action: ")]
    if structured:
        return json.loads(structured[-1])
    feedbacks = [line.removeprefix("Feedback: ") for line in user.splitlines()
                 if line.startswith("Feedback: ")]
    if feedbacks:
        try:
            return parse_skyline(feedbacks[-1]).tolist()
        except ValueError:
            return None
    return None


def measure_episode(episode, trace):
    actions = []
    invalid = 0
    suggested = 0
    exact = 0
    elevated_at = None
    first_reopen = None
    raw_outside = 0
    first_close = None
    distances_after_close = []
    final_distance = None
    close_run = 0
    max_close_run = 0
    prefix_end = max((row["index"] for row in trace if row.get("injected")), default=0)
    original_z = next((row["before"]["wrench"][2] for row in trace if row["kind"] == "transition"), None)
    for row in trace:
        call = row.get("call")
        next_pose = shown_suggestion(call) if call else None
        suggested += next_pose is not None
        invalid += row["kind"] == "invalid_action"
        if row["kind"] != "transition":
            continue
        if call and next_pose is not None:
            exact += row["action"] == next_pose
        if call:
            actions.append(row["action"])
            raw = row.get("raw_action")
            if raw is not None:
                raw_outside += any(not lo <= value <= hi for value, lo, hi
                                   in zip(raw[:3], MOCAP_LOW, MOCAP_HIGH))
            if first_close is None and row["action"][3] >= 0.6:
                first_close = row["index"] - prefix_end
            if row["action"][3] >= 0.6:
                close_run += 1
                max_close_run = max(max_close_run, close_run)
            else:
                close_run = 0
        after = row["after"]
        distance = math.dist(after["hand"], after["wrench"])
        final_distance = distance
        if first_close is not None:
            distances_after_close.append(distance)
        if (episode["fault"] == "empty_close" and prefix_end and first_reopen is None
                and row["index"] > prefix_end and after["aperture"] >= OPEN):
            first_reopen = row["index"] - prefix_end
        if (elevated_at is None and original_z is not None and after["wrench"][2] - original_z > 0.025
                and math.dist(after["wrench"], after["hand"]) < 0.065 and after["aperture"] < 0.65):
            elevated_at = row["index"]
    outside = sum(any(not lo <= value <= hi for lo, hi, value in zip(MOCAP_LOW, MOCAP_HIGH, action))
                  for action in actions)
    return {**episode, "model_actions_executed": len(actions), "invalid": invalid,
            "actions_outside_workspace": outside,
            "model_targets_outside_workspace": raw_outside,
            "first_closing_command_decision": first_close,
            "max_consecutive_close_commands": max_close_run,
            "min_hand_wrench_after_close": min(distances_after_close) if distances_after_close else None,
            "last_hand_wrench_distance": final_distance,
            "visible_suggestions": suggested,
            "executed_exact_suggestions": exact, "first_lift_evidence_step": elevated_at,
            "first_reopen_post_fault_decision": first_reopen,
            "reopened_within_two_decisions": first_reopen is not None and first_reopen <= 2}


def measure_run(run):
    episodes = load(run / "episodes.jsonl")
    measured = [measure_episode(ep, load(run / "trajectories" / f"{ep['episode']}.jsonl"))
                for ep in episodes if ep["status"] == "completed"]
    groups = []
    for fault, arm in sorted({(ep["fault"], ep["arm"]) for ep in measured}):
        subset = [ep for ep in measured if ep["fault"] == fault and ep["arm"] == arm]
        groups.append(dict(
            fault=fault, arm=arm, completed=len(subset), successes=sum(ep["success"] for ep in subset),
            recovered=sum(ep["recovered"] for ep in subset), lifted=sum(ep["first_lift_evidence_step"] is not None
                                                                      for ep in subset),
            reopened_within_two_decisions=sum(ep["reopened_within_two_decisions"] for ep in subset),
            reopened_anytime=sum(ep["first_reopen_post_fault_decision"] is not None for ep in subset),
            decisions=[ep["decisions"] for ep in subset],
            **{key: sum(ep[key] for ep in subset)
               for key in ("model_actions_executed", "invalid", "actions_outside_workspace",
                           "model_targets_outside_workspace", "visible_suggestions",
                           "executed_exact_suggestions")},
            first_closing_command_decision=[ep["first_closing_command_decision"] for ep in subset],
            max_consecutive_close_commands=[ep["max_consecutive_close_commands"] for ep in subset],
            min_hand_wrench_after_close=[ep["min_hand_wrench_after_close"] for ep in subset],
            last_hand_wrench_distance=[ep["last_hand_wrench_distance"] for ep in subset],
        ))
    return {"groups": groups, "episodes": measured}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    measurement = measure_run(args.run)
    with (args.run / "development-metrics.json").open("x") as output:
        json.dump(measurement, output, indent=2)
    print(json.dumps(measurement["groups"], indent=2))
