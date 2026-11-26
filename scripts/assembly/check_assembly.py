"""Verify exact physical replay and audit observation-only diagnoses."""

import argparse
import collections
import json
import random
from pathlib import Path

import numpy as np

from assembly import ACTIONS, ARMS, audit_state, emit, environment, load_manifest, parse_action, step
from pilot import channel, make_prefix, physical_record


def replay(seed, arm, prefix, expected=None):
    records = []
    with environment(ARMS[arm], paraphrase=0) as (env, wrapper, _):
        obs, _ = env.reset(seed=seed)
        st = audit_state(wrapper)
        initial = (obs["observation"], st)
        actions = [parse_action(json.dumps(row["action"])) for row in prefix]
        if expected is None:
            actions.extend([np.array([0.0, 0.60, 0.20, -1.0])] * (30 - len(actions)))
        else:
            actions = [parse_action(json.dumps(row["action"])) for row in expected]
        for i, action in enumerate(actions):
            next_obs, row = step(env, wrapper, action, st)
            row.update(visible_before=obs["observation"], visible_after=next_obs["observation"])
            if expected is not None:
                assert physical_record(row) == physical_record(expected[i]), (seed, arm, i+1)
            if i < len(prefix):
                assert physical_record(row) == physical_record(prefix[i]), (seed, arm, i+1, "prefix")
            text, diagnostic = channel(arm, obs["observation"], next_obs, row, None)
            records.append(dict(rendered_feedback=text, diagnostic=diagnostic, **row))
            obs, st = next_obs, row["after"]
            if row["terminated"] or row["truncated"] or row["success"]:
                break
    return initial, records


def audit_phase0(path, writer):
    targets = {
        ("open_at_handle", 2): "proximity_only",
        ("empty_close", 3): "empty_gripper",
        ("drop", 3): "comotion",
        ("drop", 4): "downward",
        ("underreach", 1): "underreach",
    }
    counts = collections.defaultdict(collections.Counter)
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        key = (row["case"], row["index"])
        if row["horizon"] != 30 or row["source"] != "manual_fault" or key not in targets:
            continue
        wanted = targets[key]
        before, after = row["before"], row["after"]
        hand_wrench_distance = np.linalg.norm(np.subtract(after["hand"], after["wrench"]))
        raw_label = {
            "proximity_only": after["aperture"] > 0.65 and hand_wrench_distance < 0.07,
            "empty_gripper": after["aperture"] < 0.37 and hand_wrench_distance > 0.085
            and row["wrench_movement"] < 0.004,
            "comotion": after["wrench"][2] - before["wrench"][2] > 0.03
            and after["hand"][2] - before["hand"][2] > 0.03 and hand_wrench_distance < 0.07,
            "downward": before["wrench"][2] - after["wrench"][2] > 0.025
            and after["hand"][2] > before["hand"][2] - 0.015,
            "underreach": row["position_error_linf"] > 0.04 and row["low_steps"] == 20,
        }[wanted]
        text, diagnostic = channel("B3", row["visible_before"], {"observation": row["visible_after"]}, row, None)
        ids = diagnostic["rendered"]["message_ids"]
        matched = wanted in ids
        label = ("hit" if matched else "miss") if raw_label else ("false_positive" if matched else "true_negative")
        counts[wanted][label] += 1
        emit(writer, dict(case=row["case"], index=row["index"], seed=row["seed"],
                          expected=wanted, evaluator_raw_label=bool(raw_label), result=label,
                          rendered_text=text, diagnostic=diagnostic,
                          aperture=after["aperture"], separation=float(hand_wrench_distance),
                          wrench_movement=row["wrench_movement"]))
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase0", required=True, type=Path)
    args = parser.parse_args()
    manifest = load_manifest()
    seeds = [seed for group in ("phase0_train", "phase1_dev", "phase1_pilot", "reserved_test")
             for seed in manifest[group]]
    slots = {seed: random.Random(seed).randrange(50) for seed in seeds}
    assert len(slots) == len(seeds) == len(set(slots.values())), slots
    for text in ("[0,0.6,0.1,1]", "[0. 0.6 0.1 0.]", "[0, 6e-1, +.1, -1]"):
        assert parse_action(text).shape == (4,)
    for text in ("[0,,0.6,0.1,1]", "[0,0.6,0.1,nan]", "[0,0.6,0.1,2]",
                 "[0,0.6,0.1,1,0]", "[0,0.6,0.1,1]\n[0,0,0,0]"):
        try:
            parse_action(text)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Accepted a malformed action {text}")

    args.output.mkdir(parents=True, exist_ok=False)
    cases = []
    with (args.output / "replays.jsonl").open("x") as writer:
        for seed in manifest["phase1_dev"]:
            for fault in ACTIONS:
                prefix, eligible = make_prefix(seed, fault)
                initial, reference = replay(seed, "B0", prefix)
                arms_passed = []
                for arm in ("R", "B1", "B2", "B3"):
                    comparison_initial, comparison = replay(seed, arm, prefix, reference)
                    assert comparison_initial == initial and len(comparison) == len(reference)
                    arms_passed.append(arm)
                    emit(writer, dict(seed=seed, fault=fault, arm=arm, raw_initial=initial,
                                      transitions=comparison))
                emit(writer, dict(seed=seed, fault=fault, arm="B0", raw_initial=initial,
                                  transitions=reference))
                cases.append(dict(seed=seed, fault=fault, verified=eligible,
                                  arms=arms_passed, transitions=len(reference),
                                  task_hash=initial[1]["task_hash"]))
            print(f"Replay invariant passed for dev seed {seed}", flush=True)
    with (args.output / "diagnostic_audit.jsonl").open("x") as writer:
        counts = audit_phase0(args.phase0, writer)
    summary = dict(cases=cases, audit=counts, bank_slots=slots,
                   equal_transitions=sum(len(row["arms"]) * row["transitions"] for row in cases))
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(dict(equal_transitions=summary["equal_transitions"], audit=counts), indent=2))


if __name__ == "__main__":
    main()
