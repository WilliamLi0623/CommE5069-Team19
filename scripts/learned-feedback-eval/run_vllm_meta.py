"""Headless vLLM runner for learned-feedback and baseline/distillation evaluations.

Supports:
  --levels: none | original | action | direction | facts
  --eval_style:
      team          single-turn concatenated step history (optimize_meta.py style)
      multiturn_sft multi-turn chat matching mt-distill sft_expert_mt.jsonl + FORMAT_HINT
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import shutil
import sys
import time
import numpy as np
import requests
import llfbench as gym

import mw_env
import action_parser
from action_parser import parse_action, parse_changes

REQUIRED_API = ("make_spec", "parse_state", "infer_stage", "Record", "make_feedback")

SYSTEM = (
    "You control a Sawyer robot arm in a Meta-World task. "
    "Each turn you get the task instruction (shown once, at the start), the recorded history of steps "
    "(each with the action that led to it, its reward, the feedback, and the numeric observation), "
    "and the image(s) for the most recent step(s). The last recorded step is the current one. "
    "Reply with ONLY an action as a list of 4 floats: [x, y, z, gripper]. x, y, z is the ABSOLUTE target "
    "position of the robot's hand (not a change); the hand moves toward it each step. "
    "gripper is a value in [-1, 1]; follow the instruction and feedback for what it does. "
    "Example: [0.1, 0.6, 0.2, 0.5]. No explanation."
)

FORMAT_HINT_MW = (
    "Reply with at most two sentences of reasoning, then a final line of the form\n"
    "Action: [x, y, z, g]\n"
    "with four numbers: the target gripper position x, y, z in the same "
    "coordinates as the observation, and g = 0 to open or 1 to close the gripper."
)


class NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)


def load_feedback_program(path):
    path = pathlib.Path(path).resolve()
    if not path.exists():
        raise SystemExit(f"Feedback program not found: {path}")
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    missing = [n for n in REQUIRED_API if not hasattr(mod, n)]
    if missing:
        raise SystemExit(f"{path.name} is missing required names: {missing}")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return mod, str(path), sha


def normalize_env_name(name):
    return name if name.startswith("llf-") else f"llf-metaworld-{name}-v2"


def obs_to_text(o):
    if isinstance(o, str):
        return o
    if isinstance(o, dict):
        o = {k: v for k, v in o.items() if not (isinstance(v, np.ndarray) and v.ndim >= 2)}
    return json.dumps(o, cls=NpEncoder)


def hand_from_obs(obs):
    m = re.search(r"""["']hand_pos\\*["']\s*:\s*\\*["']([^"'\\]*)""", str(obs))
    if not m:
        return None
    v = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", m.group(1))]
    return v[:3] if len(v) >= 3 else None


def hold_action(obs, last_gripper):
    h = hand_from_obs(obs)
    if h is None:
        return "[0.0, 0.0, 0.0, 0.0]"
    return str([round(x, 3) for x in h] + [float(last_gripper)])


def format_record(r):
    lines = [f"[Step {r['t']}]"]
    if r["action"] is not None:
        lines.append(f"Your action: {r['action']}" + (" (invalid reply, hand held in place)" if r["invalid"] else ""))
        lines.append(f"Reward: {r['reward']:.3f}")
    if r["feedback"] is not None:
        lines.append(f"Feedback: {r['feedback']}")
    lines.append(f"Observation: {r['obs']}")
    return "\n".join(lines)


def build_prompt(first_instruction, records, history_len):
    window = records if history_len is None else records[-history_len:]
    text = "Task instruction: " + first_instruction + "\n\n"
    text += "\n\n".join(format_record(r) for r in window)
    text += "\n\nAction:"
    return text


def call_vllm_messages(base_url, model_tag, messages, max_tokens=256, max_retries=5):
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model_tag,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    last_err = None
    for attempt in range(max_retries):
        try:
            r = requests.post(url, json=body, timeout=300)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            out = r.json()
            msg = (out.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()
            usage = out.get("usage") or {}
            ptok = int(usage.get("prompt_tokens") or 0)
            ctok = int(usage.get("completion_tokens") or 0)
            return msg, ptok, ctok
        except Exception as e:
            last_err = e
            print(f"vLLM error (attempt {attempt + 1}/{max_retries}): {e}", flush=True)
            time.sleep(min(5 * (attempt + 1), 20))
    raise RuntimeError(f"vLLM request failed after {max_retries} attempts: {last_err}")


def run_is_complete(run_dir, seed=None):
    p = run_dir / "summary.json"
    if not p.exists():
        return False
    try:
        summary = json.load(open(p))
    except Exception:
        return False
    done = bool(summary.get("finished_normally", False))
    if done and seed is not None and summary.get("seed") != seed:
        raise SystemExit(f"{run_dir} holds seed {summary.get('seed')}, not {seed}: "
                         "use a fresh --runs_root for a different seed list")
    return done


def run_episode(env, env_name, run_dir, seed, run_idx, args, prog, prog_path, prog_sha, level):
    run_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(run_dir / "steps.jsonl", "a", encoding="utf-8")

    def log_step(entry):
        log_f.write(json.dumps(entry, cls=NpEncoder) + "\n")
        log_f.flush()

    observation, info = mw_env.reset(env, seed)
    env_instruction = str(observation["instruction"])
    use_prog = level in ("action", "direction", "facts")
    first_instruction = env_instruction
    orig_fb = observation["feedback"]

    if use_prog:
        spec = prog.make_spec(env_name, args.max_steps)
        if args.instruction == "program":
            first_instruction = prog.make_instruction(spec)
        state = prog.parse_state(observation["observation"], spec)
        traj = [prog.Record(state=state, info=info, stage=prog.infer_stage(spec, state, info))]
        fb = prog.make_feedback(spec, state, info, traj, level=level)
    elif level == "original":
        fb = orig_fb
    else:
        fb = None

    if args.eval_style == "multiturn_sft":
        sys_prompt = env_instruction.strip() + "\n\n" + FORMAT_HINT_MW
    else:
        sys_prompt = SYSTEM

    meta = dict(
            env=env_name, run=run_idx, seed=seed, model=args.model, max_steps=args.max_steps,
            history_len=args.history_len, image_len=0, backend="vllm", base_url=args.base_url,
            eval_style=args.eval_style, temperature=0.0, max_tokens=args.max_tokens,
            feedback_mode=("program" if use_prog else level),
            feedback_level=level,
            feedback_program=prog_path if use_prog else None,
            feedback_program_sha=prog_sha if use_prog else None,
            invalid_fallback="hold_position",
            system_prompt=sys_prompt, first_instruction=first_instruction,
            instruction_source=("program" if (use_prog and args.instruction == "program") else "env"),
            env_instruction=env_instruction,
            code_commit=args.code_commit,
            start_time=datetime.datetime.now().isoformat(),
        )
    if args.parse_corrected:
        meta["parse_corrected"] = True
        meta["evaluator_sha"] = args.evaluator_sha
        meta["parser_sha"] = args.parser_sha
    with open(run_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, cls=NpEncoder)

    obs0_str = obs_to_text(observation["observation"])
    records = [dict(
        t=0, action=None, invalid=False, reward=None,
        feedback=fb, obs=obs0_str,
    )]
    log_step(dict(
        t=0, prompt=None, raw_reply=None, action=None, invalid=False, reward=None,
        terminated=False, truncated=False, info=info,
        feedback=fb, feedback_original=orig_fb, observation=obs0_str,
    ))

    done = False
    cumulative_reward = 0.0
    t = 0
    n_invalid = 0
    success = False
    last_gripper = 0.0
    ep_ptok = 0
    ep_ctok = 0
    ep_latency = 0.0
    t_ep0 = time.time()
    history_len = None if str(args.history_len).lower() == "all" else int(args.history_len)
    mt_turns = [{"role": "user", "content": ("Feedback: " + fb + "\nObservation: " + obs0_str) if fb else ("Observation: " + obs0_str)}]

    try:
        while not done and t < args.max_steps:
            if args.eval_style == "multiturn_sft":
                messages = [{"role": "system", "content": sys_prompt}] + mt_turns
                prompt_text = messages[-1]["content"]
            else:
                prompt_text = build_prompt(first_instruction, records, history_len)
                messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt_text}]

            t0 = time.time()
            raw_reply, ptok, ctok = call_vllm_messages(
                args.base_url, args.model, messages, max_tokens=args.max_tokens
            )
            latency = time.time() - t0
            ep_ptok += ptok
            ep_ctok += ctok
            ep_latency += latency

            cut = ctok >= args.max_tokens
            action = parse_action(raw_reply, corrected=args.parse_corrected, cut=cut)
            invalid = action is None
            if invalid:
                action = hold_action(records[-1]["obs"], last_gripper)
                n_invalid += 1
            last_gripper = json.loads(action)[3]

            observation, reward, terminated, truncated, info = env.step(action)
            t += 1
            cumulative_reward += reward

            orig_fb = observation["feedback"]
            if use_prog:
                state = prog.parse_state(observation["observation"], spec)
                traj.append(prog.Record(
                    state=state, info=info, action=np.array(json.loads(action), dtype=float),
                    invalid=invalid, reward=reward, stage=prog.infer_stage(spec, state, info)))
                fb = prog.make_feedback(spec, state, info, traj, level=level)
            elif level == "original":
                fb = orig_fb
            else:
                fb = None

            obs_str = obs_to_text(observation["observation"])
            records.append(dict(
                t=t, action=action, invalid=invalid, reward=reward,
                feedback=fb, obs=obs_str,
            ))
            if args.eval_style == "multiturn_sft":
                mt_turns.append({"role": "assistant", "content": raw_reply})
                next_user = ("Feedback: " + fb + "\nObservation: " + obs_str) if fb else ("Observation: " + obs_str)
                mt_turns.append({"role": "user", "content": next_user})

            step_rec = dict(
                t=t, prompt=prompt_text,
                raw_reply=raw_reply, action=action, invalid=invalid,
                reward=reward, terminated=terminated, truncated=truncated, info=info,
                feedback=fb, feedback_original=orig_fb, observation=obs_str,
                prompt_tokens=ptok, completion_tokens=ctok, latency_s=round(latency, 3),
            )
            if args.parse_corrected:
                registered, corrected, _ = parse_changes(raw_reply, cut=cut)
                step_rec["parse_changed"] = registered != corrected
            log_step(step_rec)

            success = bool(info.get("success", False))
            done = terminated or truncated or success
    finally:
        wall_s = time.time() - t_ep0
        log_f.close()
        with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(dict(
                run=run_idx, seed=seed, total_reward=cumulative_reward, steps=t, success=success,
                invalid_replies=n_invalid, prompt_tokens=ep_ptok, completion_tokens=ep_ctok,
                llm_latency_s=round(ep_latency, 3), wall_s=round(wall_s, 3),
                finished_normally=bool(done or t >= args.max_steps),
                end_time=datetime.datetime.now().isoformat(),
            ), f, indent=2, cls=NpEncoder)

    return cumulative_reward, success, t, ep_ptok, ep_ctok, wall_s


def write_aggregate(task_dir):
    rows = []
    for run_dir in sorted(task_dir.glob("run_*")):
        p = run_dir / "summary.json"
        if p.exists():
            s = json.load(open(p, encoding="utf-8"))
            if s.get("finished_normally"):
                rows.append(s)
    if not rows:
        return None
    agg = dict(
        n_runs=len(rows),
        mean_reward=float(np.mean([r["total_reward"] for r in rows])),
        std_reward=float(np.std([r["total_reward"] for r in rows])),
        success_rate=float(np.mean([r["success"] for r in rows])),
        success_count=int(sum(1 for r in rows if r["success"])),
        mean_steps=float(np.mean([r.get("steps", 0) for r in rows])),
        total_invalid=int(sum(r.get("invalid_replies", 0) for r in rows)),
        total_prompt_tokens=int(sum(r.get("prompt_tokens", 0) for r in rows)),
        total_completion_tokens=int(sum(r.get("completion_tokens", 0) for r in rows)),
        total_wall_s=round(float(sum(r.get("wall_s", 0.0) for r in rows)), 2),
        runs=rows,
    )
    with open(task_dir / "aggregate.json", "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2, cls=NpEncoder)
    return agg


def main():
    ap = argparse.ArgumentParser(description="Headless vLLM Meta-World runner for learned feedback & baselines.")
    ap.add_argument("--env_names", nargs="+", required=True)
    ap.add_argument("--levels", nargs="+", default=["action", "direction", "facts"],
                    choices=["none", "original", "action", "direction", "facts"])
    ap.add_argument("--eval_style", choices=["team", "multiturn_sft"], default="team")
    ap.add_argument("--seed_start", type=int, default=101)
    ap.add_argument("--n_runs", type=int, default=30)
    ap.add_argument("--seeds", default=None,
                    help="comma-separated explicit seeds; overrides --seed_start/--n_runs (run_k uses the k-th seed)")
    ap.add_argument("--code_commit", default=None, help="git commit of the scripts, recorded in meta.json")
    ap.add_argument("--max_steps", type=int, default=30)
    ap.add_argument("--history_len", default="all")
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--feedback_program", default="feedback_mw.py")
    ap.add_argument("--instruction", choices=["env", "program"], default="program")
    ap.add_argument("--runs_root", required=True)
    ap.add_argument("--base_url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--parse_corrected", action="store_true", default=os.environ.get("PARSE_CORRECTED") == "1",
                    help="corrected action parser of action_parser.py (default on if PARSE_CORRECTED=1)")
    args = ap.parse_args()
    if args.parse_corrected:
        args.evaluator_sha = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()[:12]
        args.parser_sha = hashlib.sha256(pathlib.Path(action_parser.__file__).read_bytes()).hexdigest()[:12]
        print(f"parse_corrected=1 evaluator_sha={args.evaluator_sha} parser_sha={args.parser_sha}", flush=True)

    if args.seeds:
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
        if not seeds or len(set(seeds)) != len(seeds):
            raise SystemExit(f"--seeds must be a non-empty list without repeats: {args.seeds!r}")
    else:
        seeds = [args.seed_start + k for k in range(args.n_runs)]

    need_prog = any(l in ("action", "direction", "facts") for l in args.levels)
    prog = prog_path = prog_sha = None
    if need_prog:
        prog, prog_path, prog_sha = load_feedback_program(args.feedback_program)

    env_names = [normalize_env_name(n) for n in args.env_names]
    if prog and hasattr(prog, "supports"):
        unsupported = [e for e in env_names if not prog.supports(e)]
        if unsupported:
            raise SystemExit(f"Unsupported tasks: {unsupported}")

    runs_root = pathlib.Path(args.runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for level in args.levels:
        level_dir = runs_root / level
        level_dir.mkdir(parents=True, exist_ok=True)
        if level in ("action", "direction", "facts") and prog is not None:
            snap = level_dir / f"feedback_program_{prog_sha}.py"
            if not snap.exists():
                shutil.copy(prog_path, snap)
            if hasattr(prog, "knowledge_path"):
                for e in env_names:
                    kp = pathlib.Path(prog.knowledge_path(e))
                    if kp.exists():
                        ksha = hashlib.sha1(kp.read_bytes()).hexdigest()[:10]
                        ks = level_dir / f"knowledge_{e}_{ksha}.json"
                        if not ks.exists():
                            shutil.copy(kp, ks)

        for env_name in env_names:
            task_dir = level_dir / env_name
            task_dir.mkdir(parents=True, exist_ok=True)
            env = mw_env.make(env_name, visual=False, text=True)
            try:
                for k, seed in enumerate(seeds, 1):
                    run_dir = task_dir / f"run_{k:02d}"
                    if run_is_complete(run_dir, seed):
                        continue
                    if run_dir.exists():
                        shutil.rmtree(run_dir)
                    reward, success, steps, ptok, ctok, wall_s = run_episode(
                        env, env_name, run_dir, seed, k, args, prog, prog_path, prog_sha, level
                    )
                    print(f"[{level}] {env_name} run {k:02d}/{len(seeds)} seed={seed} "
                          f"success={success} steps={steps} ptok={ptok} ctok={ctok} wall={wall_s:.1f}s", flush=True)
            finally:
                env.close()
                agg = write_aggregate(task_dir)
                if agg:
                    summary_rows.append((
                        level, env_name, agg["n_runs"], agg["success_count"], agg["success_rate"],
                        agg["mean_steps"], agg["total_invalid"], agg["total_prompt_tokens"],
                        agg["total_completion_tokens"], agg["total_wall_s"]
                    ))
                    print(f"=== AGG [{level}] {env_name}: {agg['success_count']}/{agg['n_runs']} "
                          f"({agg['success_rate']*100:.1f}%) mean_steps={agg['mean_steps']:.2f} "
                          f"ptok={agg['total_prompt_tokens']} ctok={agg['total_completion_tokens']} ===", flush=True)

    tsv = runs_root / f"summary_{args.model}_{int(time.time())}.tsv"
    with open(tsv, "w", encoding="utf-8") as f:
        f.write("level\tenv\tn_runs\tsuccess_count\tsuccess_rate\tmean_steps\ttotal_invalid\tprompt_tokens\tcompletion_tokens\twall_s\n")
        for row in summary_rows:
            f.write("\t".join(str(x) for x in row) + "\n")
    print(f"SUMMARY TSV written: {tsv}", flush=True)


if __name__ == "__main__":
    main()
