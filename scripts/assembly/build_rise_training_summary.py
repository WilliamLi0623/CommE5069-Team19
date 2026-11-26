"""Export only categorical evidence from the declared Phase 0 training split."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from assembly import load_manifest
from feedback import DOMAINS, extract
from lift_cue import LIFT_WHEN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase0_transitions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = load_manifest()
    train = set(manifest["phase0_train"])
    assert train.isdisjoint(manifest["phase1_dev"] + manifest["reserved_test"])
    with args.phase0_transitions.open(encoding="utf-8") as file:
        manual = {(r["seed"], r["case"], r["index"]): r
                  for r in map(json.loads, file) if r["seed"] in train and r["horizon"] == 30
                  and r["source"] == "manual_fault"}
    counts = Counter()
    eligible_seeds = set()
    for (seed, case, index), row in manual.items():
        following = manual.get((seed, case, index + 1))
        if following is None:
            continue
        features = extract(row["visible_before"], row["action"], row["visible_after"])
        if any(getattr(features, key) != value for key, value in LIFT_WHEN.items()):
            continue
        assert row["after"] == following["before"]
        state = following["after"]
        delta = state["wrench"][2] - row["after"]["wrench"][2]
        if delta > 0.025 and state["aperture"] < 0.65 and math.dist(state["hand"], state["wrench"]) < 0.065:
            outcome = "wrench_rises_near_hand"
        elif delta < -0.025 and state["aperture"] >= 0.75:
            outcome = "aperture_opens_and_wrench_descends"
        else:
            outcome = "no_lift_evidence"
        eligible_seeds.add(seed)
        counts[tuple(getattr(features, key) for key in DOMAINS), outcome] += 1
    assert eligible_seeds == train
    cases = [dict(features=dict(zip(DOMAINS, features)), observation=outcome, count=count)
             for (features, outcome), count in sorted(counts.items())]
    with args.output.open("x", encoding="utf-8") as out:
        json.dump({"version": 1, "cases": cases}, out, indent=2)
    print(f"{sum(counts.values())} categorical transitions from {len(eligible_seeds)} training seeds")


if __name__ == "__main__":
    main()
