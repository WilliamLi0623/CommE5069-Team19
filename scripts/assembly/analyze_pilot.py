"""Summarize parser, repetition, feedback channels and paired results from recorded tapes."""

import argparse
import collections
import json
from pathlib import Path
from statistics import mean

from assembly import ARRAY_PATTERN

from assembly import MOCAP_HIGH, MOCAP_LOW


def load(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def analyze(run):
    episodes = load(run / "episodes.jsonl")
    summary = collections.defaultdict(collections.Counter)
    returns = collections.defaultdict(list)
    for episode in episodes:
        arm = episode["arm"]
        counts = summary[arm]
        counts["planned"] += 1
        counts[episode["status"]] += 1
        if episode["status"] != "completed":
            continue
        returning = episode["return_sum"]
        returns[arm].append(returning)
        counts["success"] += episode["success"]
        counts["recovered"] += episode["recovered"]
        counts["budget_exhausted"] += episode["budget_exhausted"]
        counts["prompt_tokens"] += episode["prompt_tokens"]
        counts["completion_tokens"] += episode["completion_tokens"]
        counts["low_steps"] += episode["low_steps"]
        previous_action = None
        tapes = load(run / "trajectories" / (episode["episode"] + ".jsonl"))
        for row in tapes:
            kind = row["kind"]
            call = row.get("call")
            if call:
                counts["calls"] += 1
                counts["length_capped"] += call["finish_reason"] == "length"
            if kind == "invalid_action":
                counts["invalid"] += 1
                counts["invalid_and_length_capped"] += call["finish_reason"] == "length"
            if kind != "transition":
                continue
            if not row["injected"]:
                counts["physical_actions"] += 1
                counts["repeated_physical_actions"] += row["action"] == previous_action
                counts["outside_mocap_workspace"] += any(
                    value < low or value > high
                    for value, low, high in zip(row["action"][:3], MOCAP_LOW, MOCAP_HIGH)
                )
            previous_action = row["action"]
            text = row["visible_feedback"]
            if text:
                counts["feedback_outputs"] += 1
                counts["explicit_four_vector_outputs"] += bool(ARRAY_PATTERN.search(text))
        assert episode["model_calls"] == sum(bool(row.get("call")) for row in tapes)
        assert episode["invalid"] == sum(row["kind"] == "invalid_action" for row in tapes)
    return {arm: dict(counts, mean_return=mean(returns[arm]) if returns[arm] else None)
            for arm, counts in summary.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = analyze(args.run)
    with args.output.open("x") as dest:
        json.dump(result, dest, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
