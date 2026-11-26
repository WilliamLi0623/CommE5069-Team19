"""Two-decision frozen-state probe for language-only opening after early closure."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from feedback import OPEN, _visible, extract
from provenance import CONFIG_DIR, git_commit

DESIGN_PATH = CONFIG_DIR / "reopen-trap-probe-design.json"


def trap_gate(features, wrench_z, reset_z):
    return (features.aperture == "closed" and features.motion == "stationary"
            and features.grasp != "carried_likely" and wrench_z <= reset_z + 0.004)


def reopen_feedback(base, arm, gated, cue, cap):
    text = f"{base or ''} {cue}".strip() if arm == "L3_reopen" and gated else base
    if text and len(text.encode("ascii")) > cap:
        raise ValueError("Feedback exceeds the fixed byte cap")
    return text


def visible_gate(row, reset_z):
    features = extract(row["visible_before"], row["action"], row["visible_after"])
    return trap_gate(features, _visible(row["visible_after"])[1][2], reset_z)


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return list(map(json.loads, file))


def choose_case(path):
    rows = read_rows(path)
    transitions = [row for row in rows if row["kind"] == "transition"]
    assert len(transitions) == 30 and all(row["index"] == i for i, row in enumerate(transitions, 1))
    reset_z = _visible(transitions[0]["visible_before"])[1][2]
    position = next(i for i in range(5, 29) if visible_gate(transitions[i - 1], reset_z))
    assert rows[0]["kind"] == "reset" and not transitions[position]["injected"]
    return rows[0], transitions[:position], transitions[position], reset_z


def snapshot(wrapper, directory, decision):
    import mujoco
    from PIL import Image

    native = wrapper.mw_env
    renderer = mujoco.Renderer(native.model, height=240, width=320)
    renderer.update_scene(native.data, camera="corner2")
    name = f"{decision:03d}.png"
    with (directory / name).open("xb") as file:
        Image.fromarray(renderer.render()).save(file, format="PNG")
    return name


def run_student(output, config, seed, arm, reset, prefix, source, reset_z):
    import numpy as np

    from assembly import MOCAP_HIGH, MOCAP_LOW, emit, parse_action
    from pilot import HISTORY, LatestFeedbackAgent, LocalLM, channel
    from probe_grasp_rise import restore_and_execute

    episode = f"{seed}-empty_close-{arm}-trap"
    frame_dir = output / "frames" / episode
    frame_dir.mkdir(parents=True, exist_ok=False)
    lm = LocalLM(config, config["student_seeds"][str(seed)])
    agent = LatestFeedbackAgent(lm, "L3-workspace", HISTORY)
    agent.reset(reset["instruction"])
    for old in prefix[-HISTORY:]:
        raw_text = (json.dumps(old["action"]) if old["injected"]
                    else old["call"]["response"].split("Response:")[-1].strip())
        agent.buffer.append(observation=old["visible_before"], action=raw_text,
                            feedback=old["visible_feedback"], next_observation=old["visible_after"])

    visible = source["visible_before"]
    agent.latest = prefix[-1]["visible_feedback"]
    original_prompt = agent.prompt_template.format(history=agent.history, observation=visible, instruction=agent.docstring)
    assert original_prompt == source["call"]["messages"][-1]["content"]
    assert source["call"]["messages"][0]["content"] == config["system_prompt"]
    starting_state = prefix[-1]["after"]
    assert starting_state == source["before"]
    history = list(prefix)
    last_base = prefix[-1]["visible_feedback"]
    results = []
    cue = config["design"]["cue"]
    cap = config["design"]["feedback_byte_cap"]
    with (output / "trajectories" / f"{episode}.jsonl").open("x", encoding="utf-8") as tape:
        emit(tape, dict(kind="reset", episode=episode, observation=visible, task_hash=starting_state["task_hash"]))
        for offset in range(config["design"]["student_max_decisions_per_assay"]):
            public = reopen_feedback(last_base, arm, visible_gate(history[-1], reset_z), cue, cap)
            raw_text = agent.act(visible, public)
            decision = source["index"] + offset
            if offset == 0:
                current = lm.last["messages"][-1]["content"]
                latest_line = f"Latest feedback: {public or 'None'}\nLatest suggested action: null"
                control_line = f"Latest feedback: {last_base or 'None'}\nLatest suggested action: null"
                # act() also formats feedback attached to the last replay-buffer row.
                if arm == "L3_reopen":
                    current = current.replace(f"Feedback: {public}\n", f"Feedback: {last_base}\n", 1)
                assert current.replace(latest_line, control_line, 1) == original_prompt
            try:
                raw = parse_action(raw_text)
            except ValueError as error:
                emit(tape, dict(kind="invalid_action", episode=episode, index=decision,
                                action_text=raw_text, call=lm.last, error=str(error)))
                results.append(dict(decision=decision, valid=False, cue_exposed=public != last_base))
                continue
            action = np.r_[np.clip(raw[:3], MOCAP_LOW, MOCAP_HIGH), raw[3]]
            executed = {}

            def observe(wrapper, next_obs, row):
                row.update(visible_before=visible, visible_after=next_obs["observation"])
                text, diagnostic = channel("L3-workspace", visible, next_obs, row, None)
                row.update(visible_feedback=text, diagnostic=diagnostic,
                           frame=snapshot(wrapper, frame_dir, decision))
                executed.update(row)

            after = restore_and_execute(seed, history, action, observe=observe)
            assert executed["before"] == history[-1]["after"]
            base_next = executed["visible_feedback"]
            next_feedback = reopen_feedback(base_next, arm, visible_gate(executed, reset_z), cue, cap)
            emit(tape, dict(kind="transition", episode=episode, index=decision, injected=False,
                            call=lm.last, raw_action=raw.tolist(), received_feedback=public,
                            **{**executed, "visible_feedback": next_feedback}))
            results.append(dict(decision=decision, valid=True, grip=float(raw[3]), aperture=after["aperture"],
                                cue_exposed=public != last_base,
                                wrench_rise_m=after["wrench"][2] - starting_state["wrench"][2],
                                success=executed["success"]))
            history.append(executed)
            visible = executed["visible_after"]
            last_base = base_next
            if executed["success"] or executed["terminated"] or executed["truncated"]:
                break
    return dict(episode=episode, seed=seed, arm=arm, decisions=results, status="completed",
                reopened=any(row.get("aperture", 0) >= OPEN for row in results),
                success=any(row.get("success") for row in results))


def evaluator_reference(seed, prefix, max_decisions):
    import numpy as np
    from probe_grasp_rise import restore_and_execute

    history = list(prefix)
    hold = np.array([round(x, 3) for x in history[-1]["after"]["hand"]] + [-1.0])
    apertures = []
    for _ in range(max_decisions):
        step_record = {}

        def record(wrapper, next_obs, row):
            step_record.update(row, visible_before=history[-1]["visible_after"],
                               visible_after=next_obs["observation"])

        after = restore_and_execute(seed, history, hold, observe=record)
        history.append(step_record)
        apertures.append(after["aperture"])
    return dict(seed=seed, aperture_by_decision=apertures, reopened=max(apertures) >= OPEN,
                action=hold.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base_run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from assembly import emit

    design = json.loads(DESIGN_PATH.read_text(encoding="utf-8"))
    base = json.loads((args.base_run / "config.json").read_text(encoding="utf-8"))
    assert base["split"] == design["split"] and base["seeds"] == design["seeds"]
    assert base["decoder_map"][design["base_arm"]] == "workspace"
    with urlopen(f"http://127.0.0.1:{base['port']}/props", timeout=8) as reply:
        props = json.load(reply)
    assert props["model_alias"] == base["model"] and props["total_slots"] == 1
    config = {key: base[key] for key in (
        "model", "model_sha256", "server_version", "port", "max_tokens", "action_grammar", "temperature",
        "system_prompt", "system_prompt_sha256", "harmony_prefill", "student_seeds", "seeds", "faults", "horizon",
    )}
    assert config["system_prompt_sha256"] == hashlib.sha256(config["system_prompt"].encode()).hexdigest()
    config.update(arms=design["student_arms"], design=design, base_run=str(args.base_run),
                  parallel_slots=1, git_commit=git_commit())
    (args.output / "trajectories").mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    results, references = [], []
    with ((args.output / "episodes.jsonl").open("x", encoding="utf-8") as trials,
          (args.output / "frozen-prefixes.jsonl").open("x", encoding="utf-8") as starts):
        for seed, order in zip(design["seeds"], design["order"]):
            reset, history, source, reset_z = choose_case(
                args.base_run / "trajectories" / f"{seed}-empty_close-L3-workspace.jsonl",
            )
            state = history[-1]["after"]
            emit(starts, dict(seed=seed, decision=source["index"], prefix=history, entering_aperture=state["aperture"]))
            for arm in order.split("/"):
                result = run_student(args.output, config, seed, arm, reset, history, source, reset_z)
                results.append(result)
                emit(trials, result)
                print(seed, arm, [round(r.get("aperture", 0), 5) for r in result["decisions"]], flush=True)
            references.append(evaluator_reference(seed, history, design["student_max_decisions_per_assay"]))
    groups = {}
    for arm in design["student_arms"]:
        selected = [row for row in results if row["arm"] == arm]
        assert len(selected) == len(design["seeds"])
        groups[arm] = dict(trials=len(selected), reopened=sum(row["reopened"] for row in selected),
                           model_decisions=sum(len(row["decisions"]) for row in selected),
                           negative_grip_decisions=sum(r.get("grip", 0) < 0 for row in selected for r in row["decisions"]))
    result = dict(groups=groups, evaluator_reference=references, records=results)
    (args.output / "probe-results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"groups": groups, "evaluator_reference": references}, indent=2))


if __name__ == "__main__":
    main()
