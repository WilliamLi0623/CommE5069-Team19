"""Matched Assembly pilot using the upstream BasicAIAgent with local inference."""

import argparse
import concurrent.futures
import hashlib
import itertools
import json
import math
import multiprocessing
import time
import warnings

import numpy as np
from dataclasses import asdict
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from llfbench.agents.basic_ai_agent import BasicAIAgent

from assembly import (
    ACTIONS, ARMS, MOCAP_HIGH, MOCAP_LOW, audit_state, emit, environment,
    fault_action, fault_outcome, load_manifest, parse_action, parse_skyline,
    recovery_now, step,
)
from feedback import (
    DOMAINS, GRASP_MECHANISM, HANDCRAFTED, HANDCRAFTED_SOURCE, MAX_BYTES, OPENING_MECHANISM,
    RISE_MECHANISM, FeedbackInput, explain_grasping, explain_opening, explain_rising, extract,
    interpret, load_program,
)
from phase0 import versions, wilson

HISTORY = 5
MAX_TOKENS = 88
INVALID = "Invalid action format. Supply one finite bracketed four-vector in the action space."
DECODER_MAP = {"B3-box": "box", "B3-workspace": "workspace", "L3-box": "box", "L3-workspace": "workspace",
               "L3R-box": "box", "L3R-workspace": "workspace",
               "L3I-box": "box", "L3I-workspace": "workspace"}
INTERVENTION_ARMS = {"L3I-box", "L3I-workspace"}
RISE_STEP = 0.05
RISE_CAP = 0.35
SUSTAIN_GRIP = 0.6
VECTOR_PROMPT = (
    "Control the Sawyer arm using the Instruction and Current observation. Consider feedback "
    "from the history when available. Output exactly one JSON array of four numbers "
    "[x,y,z,grip], with values in [-1,1]."
)
VECTOR_GRAMMAR = r'''
root ::= "[" ws number ws "," ws number ws "," ws number ws "," ws number ws "]"
number ::= "-"? ("0" ("." [0-9] [0-9]? [0-9]?)? | "1" ("." "0" "0"? "0"?)?)
ws ::= " "?
'''


def post(port, route, body, timeout=60):
    request = Request(f"http://127.0.0.1:{port}/{route}", json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


class LocalLM:
    def __init__(self, config, seed):
        self.port = config["port"]
        self.system = config["system_prompt"]
        self.harmony_prefill = config.get("harmony_prefill", False)
        self.decoding = {"model": config["model"], "seed": seed, "temperature": 0.0,
                         "max_tokens": config["max_tokens"], "stream": False}
        if config["action_grammar"]:
            self.decoding["grammar"] = config["action_grammar"]
        self.last = None

    def _complete_harmony(self, messages):
        formatted = post(self.port, "apply-template", {"messages": messages})["prompt"]
        before, assistant, suffix = formatted.rpartition("<|start|>assistant")
        if not assistant or suffix not in ("", "<|channel|>analysis<|message|>", "<|channel|>final<|message|>"):
            raise ValueError("Unexpected Harmony assistant header")
        final_prefix = before + assistant + "<|channel|>final<|message|>"
        result = post(self.port, "completion", {
            "prompt": final_prefix, "n_predict": self.decoding["max_tokens"],
            "temperature": self.decoding["temperature"], "seed": self.decoding["seed"],
            "grammar": self.decoding["grammar"], "stream": False,
        })
        finish_reason = "length" if result["stop_type"] == "limit" else "stop"
        return {
            "choices": [{"message": {"content": result["content"]}, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": result["tokens_evaluated"],
                      "completion_tokens": result["tokens_predicted"]},
            "model": result.get("model") or self.decoding["model"],
        }

    def generate(self, prompt, **kwargs):
        messages = [{"role": "system", "content": self.system},
                    {"role": "user", "content": prompt}]
        self.last = {"messages": messages, "usage": None}
        start = time.perf_counter()
        try:
            data = (self._complete_harmony(messages) if self.harmony_prefill else
                    post(self.port, "v1/chat/completions", {**self.decoding, "messages": messages}))
        except HTTPError as error:
            self.last.update(http_status=error.code, error_type=type(error).__name__)
            raise
        finally:
            self.last["latency_ms"] = (time.perf_counter() - start) * 1000
        choice = data["choices"][0]
        content = choice["message"]["content"] or ""
        self.last.update(response=content, finish_reason=choice["finish_reason"], usage=data.get("usage"),
                         response_id=data.get("id"), returned_model=data.get("model"))
        return content, None


class LatestFeedbackAgent(BasicAIAgent):
    """Place the last feedback in a separate field after the observation."""

    def __init__(self, llm, arm, buffer_size):
        super().__init__(llm, buffer_size=buffer_size, prompt_template=(
            "Instruction: {instruction}\nCurrent observation: {observation}\n{history}"
        ))
        self.arm = arm
        self.latest = None

    def act(self, observation, feedback, **kwargs):
        self.latest = feedback
        return super().act(observation, feedback, **kwargs)

    @property
    def history(self):
        suggestion = None
        if self.arm == "B2" and self.latest:
            try:
                suggestion = parse_skyline(self.latest).tolist()
            except ValueError:
                pass
        return (f"Recent transitions:\n{super().history}\nLatest feedback: {self.latest or 'None'}\n"
                f"Latest suggested action: {json.dumps(suggestion)}\nAction:")


def channel(arm, source, obs, transition, generated):
    if arm in ("B3", "B3-box", "B3-workspace", "L2", "L3-box", "L3-workspace",
               "L3R-box", "L3R-workspace", "L3I-box", "L3I-workspace", "O1"):
        data = extract(source, transition["action"], obs["observation"])
        result = interpret(generated if arm == "O1" else HANDCRAFTED, data)
        if arm == "L2":
            result = explain_opening(result)
        elif arm.startswith("L3R"):
            result = explain_rising(explain_grasping(result), data)
        elif arm.startswith("L3"):
            result = explain_grasping(result)
        return result.text or None, {"features": asdict(data), "rendered": asdict(result)}
    return obs["feedback"] or None, {}


def grasp_intervention(action, entering, hand_z):
    """Evaluator-side post-processor: sustain the close and rise in the mid-close-near state.

    Fires exactly on the entering visible features aperture==unknown (normalized
    aperture in (0.36, 0.75)) and proximity==near (<0.065 m). The grip is forced to
    the hold value and the z target rises by a fixed increment from the measured
    hand height, capped well below the workspace ceiling. xy keeps the model's
    workspace-clamped target. If the grasp is lost the state leaves the trigger and
    the model regains full control.
    """
    if entering is None or entering.get("aperture") != "unknown" or entering.get("proximity") != "near":
        return action, None
    return np.r_[action[:2], min(hand_z + RISE_STEP, RISE_CAP), SUSTAIN_GRIP], \
        dict(grip=True, rise=True)


def make_prefix(seed, fault, warmup_hold=False, post_reopen=False):
    """Prespecified prefix. post_reopen appends two scripted reopening holds after empty_close.

    The hold target rounds the measured hand XYZ after the fault steps to 0.001 m and
    keeps grip at -1.0, mirroring the reopening pattern observed in successful students.
    """
    tape = []
    if fault == "nominal" and not warmup_hold:
        return tape, None
    with environment(paraphrase=0) as (env, wrapper, _):
        obs, _ = env.reset(seed=seed)
        state = audit_state(wrapper)
        hold = None
        for index in range(10):
            if fault == "nominal":
                action = parse_action(json.dumps([*state["hand"], -1.0])) if index == 0 else None
            elif post_reopen and fault == "empty_close" and index in (3, 4):
                if hold is None:
                    hold = [round(value, 3) for value in tape[-1]["after"]["hand"]] + [-1.0]
                action = parse_action(json.dumps(hold))
            else:
                action = fault_action(fault, index, state)
            if action is None:
                break
            next_obs, row = step(env, wrapper, action, state)
            row.update(visible_before=obs["observation"], visible_after=next_obs["observation"])
            tape.append(row)
            obs, state = next_obs, row["after"]
    if fault == "nominal":
        eligible = None
    elif post_reopen:
        eligible = (bool(fault_outcome(fault, tape[:3]))
                    and tape[-1]["after"]["aperture"] >= 0.75
                    and math.dist(tape[0]["before"]["wrench"], tape[-1]["after"]["wrench"]) <= 0.004)
    else:
        eligible = bool(fault_outcome(fault, tape))
    return tape, eligible


def physical_record(row):
    return tuple(row[key] for key in ("before", "action", "after", "visible_before", "visible_after",
                                      "reward", "success", "terminated", "truncated", "low_steps"))


def frame_writer(output, episode_name, wrapper, interval):
    """Return an optional read-only MuJoCo frame recorder."""
    if not interval:
        return None
    import mujoco
    from PIL import Image

    path = output.parent / "frames" / episode_name
    path.mkdir(parents=True, exist_ok=False)
    native = wrapper.mw_env
    renderer = mujoco.Renderer(native.model, height=240, width=320)

    def capture(index):
        renderer.update_scene(native.data, camera="corner2")
        filename = f"{index:03d}.png"
        with (path / filename).open("xb") as file:
            Image.fromarray(renderer.render()).save(file, format="PNG")
        return filename

    return capture


def run_episode(output, config, plan):
    seed, fault, arm, prefix, eligible = plan
    name = f"{seed}-{fault}-{arm}"
    episode = dict(episode=name, seed=seed, fault=fault, arm=arm, fault_verified=eligible,
                   horizon=config["horizon"], success=False, recovered=False, recovery_steps=None,
                   return_sum=0.0, decisions=0, low_steps=0, invalid=0, model_calls=0,
                   completion_tokens=0, prompt_tokens=0, terminated=False, truncated=False,
                   status="completed")
    if eligible is False:
        episode["status"] = "fault_not_verified"
        return episode
    generated = load_program(config["candidate"]) if arm == "O1" else None
    lm = LocalLM(config, config["student_seeds"][str(seed)])
    agent = (LatestFeedbackAgent(lm, arm, HISTORY) if config.get("latest_feedback_field")
             else BasicAIAgent(lm, buffer_size=HISTORY))
    with (
        environment(ARMS[arm], paraphrase=0) as (env, wrapper, _),
        (output / f"{name}.jsonl").open("x") as writer,
    ):
        obs, _ = env.reset(seed=seed)
        visible = obs["observation"]
        state = audit_state(wrapper)
        episode["task_hash"] = state["task_hash"]
        emit(writer, dict(kind="reset", episode=name, instruction=obs["instruction"],
                          observation=visible, task_hash=state["task_hash"]))
        agent.reset(obs["instruction"])
        interval = config.get("frame_every", 0)
        capture = frame_writer(output, name, wrapper, interval)
        feedback = None
        entering_features = None
        for index in range(config["horizon"]):
            injected = index < len(prefix)
            raw_target = None
            clamped = False
            if injected:
                action = parse_action(json.dumps(prefix[index]["action"]))
                raw_action = json.dumps(prefix[index]["action"])
                if index:
                    agent.buffer.update(feedback=feedback, next_observation=visible)
                agent.buffer.append(observation=visible, action=raw_action, feedback=None, next_observation=None)
                call = None
            else:
                episode["model_calls"] += 1
                try:
                    raw_action = agent.act(visible, feedback)
                except (URLError, TimeoutError, KeyError, ValueError, IndexError) as error:
                    emit(writer, dict(kind="inference_error", episode=name, index=index+1,
                                      error_type=type(error).__name__, call=lm.last))
                    episode["status"] = "infrastructure_error"
                    break
                call = lm.last
                if call["usage"]:
                    for key in ("prompt_tokens", "completion_tokens"):
                        episode[key] += call["usage"].get(key, 0)
                try:
                    action = parse_action(raw_action)
                except ValueError as error:
                    emit(writer, dict(kind="invalid_action", episode=name, index=index+1,
                                      observation=visible, action_text=raw_action, call=call, error=str(error)))
                    episode["decisions"] += 1
                    episode["invalid"] += 1
                    feedback = INVALID
                    continue
                raw_target = action.tolist()
                clamped = False
                if (config.get("decoder_map") or {}).get(arm) == "workspace":
                    constrained = np.clip(np.asarray(action[:3], dtype=float), MOCAP_LOW, MOCAP_HIGH)
                    clamped = bool(np.any(constrained != np.asarray(action[:3], dtype=float)))
                    action = np.r_[constrained, action[3]]
                intervention = None
                if arm in (config.get("intervention_arms") or []):
                    action, intervention = grasp_intervention(action, entering_features, state["hand"][2])
            next_obs, row = step(env, wrapper, action, state)
            row.update(visible_before=visible, visible_after=next_obs["observation"],
                       raw_action=None if injected else raw_target,
                       clamped=bool(clamped), intervention=None if injected else intervention)
            if injected and physical_record(row) != physical_record(prefix[index]):
                emit(writer, dict(kind="prefix_mismatch", episode=name, index=index+1,
                                  actual=row, expected=prefix[index]))
                episode["status"] = "prefix_mismatch"
                break
            feedback, diagnostic = channel(arm, visible, next_obs, row, generated)
            frame = None
            if capture and (index == 0 or (index + 1) % interval == 0 or row["success"]):
                frame = capture(index + 1)
            emit(writer, dict(kind="transition", episode=name, index=index+1, injected=injected,
                              visible_feedback=feedback, diagnostic=diagnostic, call=call, frame=frame, **row))
            if eligible and not injected and not episode["recovered"] and recovery_now(fault, row, prefix):
                episode["recovered"] = True
                episode["recovery_steps"] = index + 1 - len(prefix)
            visible, state = next_obs["observation"], row["after"]
            entering_features = diagnostic.get("features")
            episode["return_sum"] += row["reward"]
            episode["decisions"] += 1
            episode.update({key: row[key] for key in ("success", "terminated", "truncated")})
            episode["low_steps"] = state["low_steps"]
            if row["success"] or row["terminated"] or row["truncated"]:
                break
    episode["budget_exhausted"] = not episode["success"] and episode["decisions"] == config["horizon"]
    return episode


def render_check(port, programs, *, include_mechanism=False, include_grasp=False, include_rise=False):
    """Enumerate every admitted feature combination using the actual student tokenizer."""
    all_features = list(itertools.product(*DOMAINS.values()))
    outputs = {interpret(program, FeedbackInput(*features)).text
               for features in all_features for program in programs}
    if include_mechanism:
        outputs.update(explain_opening(interpret(HANDCRAFTED, FeedbackInput(*features))).text
                       for features in all_features)
    if include_grasp:
        outputs.update(explain_grasping(interpret(HANDCRAFTED, FeedbackInput(*features))).text
                       for features in all_features)
    if include_rise:
        outputs.update(explain_rising(explain_grasping(interpret(HANDCRAFTED, FeedbackInput(*features))),
                                      FeedbackInput(*features)).text
                       for features in all_features)
    counts = {}
    for output in sorted(outputs):
        if len(output.encode("ascii")) > MAX_BYTES:
            raise ValueError("Renderer exceeds the feedback byte budget")
        counts[output] = len(post(port, "tokenize", {"content": output, "add_special": False})["tokens"])
        if counts[output] > 128:
            raise ValueError("Renderer exceeds student tokenizer budget")
    return counts


def summarize(rows, arms, faults):
    metrics = []
    for fault in faults:
        for arm in arms:
            selected = [row for row in rows if row["arm"] == arm and row["fault"] == fault]
            valid = [row for row in selected if row["status"] == "completed"]
            n = len(valid)
            count = sum(row["success"] for row in valid)
            paired_b0 = {row["seed"]: row for row in rows if row["fault"] == fault
                         and row["arm"] == "B0" and row["status"] == "completed"}
            paired_deltas = [int(row["success"]) - int(paired_b0[row["seed"]]["success"])
                             for row in valid if row["seed"] in paired_b0]
            metrics.append(dict(
                fault=fault, arm=arm, valid=n, planned=len(selected), successes=count,
                ci95=wilson(count, n) if n else None,
                fault_resolved=sum(row["recovered"] for row in valid) if fault != "nominal" else None,
                paired_b0_deltas=paired_deltas, invalid=sum(row["invalid"] for row in valid),
                model_calls=sum(row["model_calls"] for row in selected),
                budget_exhausted=sum(row.get("budget_exhausted", False) for row in valid),
                success_steps=[row["decisions"] for row in valid if row["success"]],
                recovery_steps=[row["recovery_steps"] for row in valid if row["recovered"]],
                completion_tokens=sum(row["completion_tokens"] for row in selected),
                prompt_tokens=sum(row["prompt_tokens"] for row in selected),
            ))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=18931)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--server-version", required=True)
    parser.add_argument("--max-tokens", type=int, choices=(MAX_TOKENS, 256), default=MAX_TOKENS)
    parser.add_argument("--vector-output", action="store_true",
                        help="Use a numeric-only prompt and sampling grammar for every arm")
    parser.add_argument("--harmony-prefill", action="store_true",
                        help="Use constrained completion from the Harmony final-channel header")
    parser.add_argument("--system-prompt-file", type=Path,
                        help="Use the same supplied system prompt for all vector-output arms")
    parser.add_argument("--split", choices=("phase1_pilot", "phase1_dev"), default="phase1_pilot")
    parser.add_argument("--frame-every", type=int, default=0, help="Capture a MuJoCo PNG every N decisions")
    parser.add_argument("--warmup-hold", action="store_true",
                        help="Share one scripted opening action on nominal episodes")
    parser.add_argument("--post-reopen", action="store_true",
                        help="Share the scripted empty_close + reopening prefix on every episode")
    parser.add_argument("--latest-feedback-field", action="store_true",
                        help="Display the latest feedback separately and transcribe B2's visible vector")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[15, 16])
    parser.add_argument("--faults", nargs="+", choices=ACTIONS, default=["nominal", "empty_close"])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["B0", "R", "B1", "B2", "B3"])
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if len(set(args.arms)) != len(args.arms) or len(set(args.faults)) != len(args.faults):
        parser.error("Use unique arms and faults")
    manifest = load_manifest()
    if len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= set(manifest[args.split]):
        parser.error(f"Use unique prespecified seeds in {args.split}")
    if args.system_prompt_file and not args.vector_output:
        parser.error("Use --vector-output with --system-prompt-file")
    if args.post_reopen and args.faults != ["empty_close"]:
        parser.error("Post-reopen pairing requires exactly the empty_close fault")
    if args.post_reopen and not set(args.arms) <= set(DECODER_MAP):
        parser.error(f"Post-reopen pairing requires arms from {sorted(DECODER_MAP)}")
    if args.harmony_prefill and not args.vector_output:
        parser.error("Use --vector-output with --harmony-prefill")
    if args.frame_every < 0:
        parser.error("--frame-every must be nonnegative")
    if ("O1" in args.arms) != bool(args.candidate):
        parser.error("Use O1 and --candidate together")
    candidate = args.candidate.read_text(encoding="utf-8") if args.candidate else None
    programs = [HANDCRAFTED] + ([load_program(candidate)] if candidate else [])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "trajectories").mkdir()
    system_prompt = VECTOR_PROMPT if args.vector_output else BasicAIAgent.system_prompt
    if args.system_prompt_file:
        system_prompt = args.system_prompt_file.read_text(encoding="utf-8")
    student_seeds = {str(seed): manifest["student_seeds"].get(str(seed), 3000 + seed)
                     for seed in args.seeds}
    config = {
        **vars(args), "output": str(args.output), "candidate": candidate,
        "system_prompt_file": str(args.system_prompt_file) if args.system_prompt_file else None,
        "manifest": manifest, "versions": versions(),
        "horizon": manifest["primary_horizon"], "student_seeds": student_seeds,
        "temperature": 0.0, "history_transitions": HISTORY,
        "paraphrase_index": 0, "model_role": "frozen_student", "system_prompt": system_prompt,
        "system_prompt_sha256": hashlib.sha256(system_prompt.encode()).hexdigest(),
        "action_grammar": VECTOR_GRAMMAR if args.vector_output else None,
        "handcrafted_sha256": hashlib.sha256(HANDCRAFTED_SOURCE.encode()).hexdigest(),
        "candidate_sha256": hashlib.sha256(candidate.encode()).hexdigest() if candidate else None,
        "rendered_token_counts": render_check(
            args.port, programs,
            include_mechanism="L2" in args.arms,
            include_grasp=any(arm.startswith("L3") for arm in args.arms),
            include_rise=any(arm.startswith("L3R") for arm in args.arms),
        ),
        "opening_mechanism": OPENING_MECHANISM if "L2" in args.arms else None,
        "grasping_mechanism": GRASP_MECHANISM if any(arm.startswith("L3") for arm in args.arms) else None,
        "rising_mechanism": RISE_MECHANISM if any(arm.startswith("L3R") for arm in args.arms) else None,
        "post_reopen": args.post_reopen,
        "decoder_map": {arm: DECODER_MAP[arm] for arm in args.arms} if args.post_reopen else None,
        "intervention_arms": sorted(arm for arm in args.arms if arm in INTERVENTION_ARMS),
        "intervention": dict(name="grip_sustain_and_rise", grip=SUSTAIN_GRIP,
                             rise_step=RISE_STEP, rise_cap=RISE_CAP),
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    (args.output / "handcrafted.json").write_text(HANDCRAFTED_SOURCE)
    plans = []
    with (args.output / "prefixes.jsonl").open("x") as writer:
        for seed, fault in itertools.product(args.seeds, args.faults):
            prefix, eligible = make_prefix(seed, fault, args.warmup_hold, post_reopen=args.post_reopen)
            emit(writer, dict(seed=seed, fault=fault, fault_verified=eligible, prefix=prefix))
            plans.extend((seed, fault, arm, prefix, eligible) for arm in args.arms)
    rows = []
    warnings.filterwarnings("once", message=r"Constant\(s\) may be too high.*")
    with (
        (args.output / "episodes.jsonl").open("x") as writer,
        concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool,
    ):
        jobs = [pool.submit(run_episode, args.output / "trajectories", config, plan) for plan in plans]
        for job in concurrent.futures.as_completed(jobs):
            result = job.result()
            emit(writer, result)
            rows.append(result)
            print(result["episode"], result["status"], "success", result["success"],
                  "decisions", result["decisions"], "invalid", result["invalid"], flush=True)
    summary = summarize(rows, args.arms, args.faults)
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
