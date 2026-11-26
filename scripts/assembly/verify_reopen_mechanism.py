"""Verify the paired closed-empty runs and write an independent outcome audit."""

import argparse
import json
from pathlib import Path

from analyze_pilot import load
from assembly import ARRAY_PATTERN
from measure import measure_run
from pilot import physical_record
from provenance import CONFIG_DIR

DESIGN = CONFIG_DIR / "reopen-mechanism-design.json"


def verify(run):
    design = json.loads(DESIGN.read_text(encoding="utf-8"))
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    measurements = measure_run(run)
    metric_by_trial = {(ep["seed"], ep["arm"]): ep for ep in measurements["episodes"]}
    episodes = load(run / "episodes.jsonl")
    assert config["seeds"] == design["seeds"] and config["arms"] == design["arms"]
    assert config["horizon"] == design["decision_budget_including_prefix"]
    assert config["opening_mechanism"] == design["l2_message"]
    assert config["faults"] == ["empty_close"] and config["split"] == design["split"]
    assert len(episodes) == len(metric_by_trial) == len(design["seeds"]) * len(design["arms"])
    prefix_length = design["prefix_decisions"]
    threshold = design["primary_outcome"]["threshold_inclusive"]
    deadline = design["primary_outcome"]["deadline_post_prefix_decisions"]
    cases = []
    frames = 0
    for seed in design["seeds"]:
        paired_prefixes = []
        for arm in design["arms"]:
            trial = metric_by_trial[seed, arm]
            assert trial["status"] == "completed" and trial["fault_verified"]
            tape = load(run / "trajectories" / f"{trial['episode']}.jsonl")
            transitions = [row for row in tape if row["kind"] == "transition"]
            initial = [row for row in transitions if row["injected"]]
            assert len(initial) == prefix_length
            paired_prefixes.append([physical_record(row) for row in initial])
            student_steps = [row for row in transitions if not row["injected"]]
            early = [row for row in student_steps if 1 <= row["index"] - prefix_length <= deadline]
            assert trial["reopened_within_two_decisions"] == any(
                row["after"]["aperture"] >= threshold for row in early
            )
            assert transitions[-1]["success"] == trial["success"]
            assert len(student_steps) + trial["invalid"] + prefix_length == trial["decisions"]
            for row in [item for item in tape if item.get("call")]:
                messages = row["call"]["messages"]
                assert messages[0]["content"] == config["system_prompt"]
                assert "Latest suggested action: null" in messages[-1]["content"]
                assert "You should go to [" not in messages[-1]["content"]
            count = 0
            for row in transitions:
                for text in (row["visible_feedback"], row["original_feedback"]):
                    assert not text or not ARRAY_PATTERN.search(text)
                if row.get("frame"):
                    image = run / "frames" / trial["episode"] / row["frame"]
                    assert image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
                    frames += 1
                ids = row["diagnostic"].get("rendered", {}).get("message_ids", [])
                cue = design["l2_message"] in (row["visible_feedback"] or "")
                assert cue == (arm == "L2" and "empty_gripper" in ids)
                count += cue
            if arm == "L2":
                assert count > 0 and design["l2_message"] in initial[-1]["visible_feedback"]
            cases.append(dict(seed=seed, arm=arm, success=trial["success"], early_open=trial["reopened_within_two_decisions"],
                              first_open_post_fault=trial["first_reopen_post_fault_decision"],
                              first_lift_step=trial["first_lift_evidence_step"], feedbacks_with_cue=count,
                              first_two=[dict(decision=row["index"] - prefix_length, action=row["action"],
                                              aperture=row["after"]["aperture"], substeps=row["low_steps"])
                                         for row in early]))
        assert all(prefix == paired_prefixes[0] for prefix in paired_prefixes)
    return {"groups": measurements["groups"], "cases": cases, "verified_native_frames": frames}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("run", type=Path)
    args = cli.parse_args()
    result = verify(args.run)
    with (args.run / "mechanism-verification.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
    print(json.dumps({"groups": result["groups"], "verified_native_frames": result["verified_native_frames"]}, indent=2))
