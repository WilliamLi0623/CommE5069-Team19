"""Parallel vLLM Meta-World rollout & held-out evaluation runner for MT3 / MT10 GRPO & RLOO.

Supports:
  --suite:    mt3 (reach, push, pick-place) | mt10 (10 verified clean tasks) | custom (--tasks)
  --env-mode:
      none      Old Env primary: native Meta-World instruction + numeric obs + scalar reward (fb=None)
      hn        Old Env optional: native instruction + LLF-Bench non-oracle ['r','hp','hn'] feedback (zero fp coords)
      hint      Instruction-only ablation: feedback_mw_gen1.py target instruction at t=0 + numeric obs (fb=None every step)
      facts     New Env primary: feedback_mw_gen1.py program instruction + structured stage/state facts (zero coords)
      direction Program instruction + facts + directional Next line (upper-bound ablation)
      action    Program instruction + facts + direction + suggested action (oracle upper-bound ablation)
  --reward-mode:
      shaped    Default terminal-dominant shaped return Eq. (1)
      binary    Pure binary terminal outcome R(tau) = 1[success]
  --mode:
      eval      Greedy held-out evaluation (temperature=0.0, group_size=1) on EVAL_LAYOUTS=0, BED_SEEDS (20 distinct layouts)
      rollout   Grouped exploration rollouts (temperature=0.7, group_size=6) on disjoint TRAIN_LAYOUTS=1000
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import hashlib
import importlib.util
import json
import math
import pathlib
import random
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import requests

warnings.filterwarnings("ignore")

SUITES: Dict[str, List[str]] = {
    "mt3": [
        "reach",
        "push",
        "pick-place",
    ],
    "mt10": [
        "reach",
        "push",
        "pick-place",
        "door-open",
        "drawer-open",
        "drawer-close",
        "button-press-topdown",
        "peg-insert-side",
        "window-open",
        "window-close",
    ],
    "llf8": [
        "reach",
        "push",
        "pick-place",
        "button-press-wall",
        "bin-picking",
        "hand-insert",
        "faucet-open",
        "assembly",
    ],
}

EVAL_LAYOUTS = 0
TRAIN_LAYOUTS = 1000
N_MW_LAYOUTS = 50

# Canonical 20 BED evaluation seeds selecting 20 distinct layouts in EVAL_LAYOUTS=0 (seed 402 collides with 401).
DEFAULT_EVAL_SEEDS: List[int] = [401] + list(range(403, 422))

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

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_LABEL = re.compile(r"^\s*[*_`#>\-\s]*action[*_`\s]*:(.*)$", re.I)
_COORD_LEAK_RE = re.compile(
    r"(Suggested next action|you should go to|\[\s*" + _NUM + r"\s*,\s*" + _NUM + r"\s*,\s*" + _NUM + r"(?:\s*,\s*" + _NUM + r")?\s*\])",
    re.I,
)

_ENV_MAKE_LOCK = threading.Lock()


class NpEncoder(json.JSONEncoder):
    def default(self, o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)


def layout_index(seed: int, n: int = N_MW_LAYOUTS) -> int:
    rng = random.Random(seed)
    return rng.choice(range(n))


def distinct_layout_seeds(start: int = 1001, k: int = 40, n: int = N_MW_LAYOUTS) -> List[int]:
    if k > n:
        raise ValueError(f"Cannot pick {k} distinct layouts from pool of {n}")
    seen = set()
    out: List[int] = []
    s = start
    while len(out) < k:
        idx = layout_index(s, n)
        if idx not in seen:
            seen.add(idx)
            out.append(s)
        s += 1
    return out


def select_iter_train_seeds(pool: Sequence[int], per_task: int, iter_idx: int, base_seed: int = 42) -> List[int]:
    pool_list = list(pool)
    if per_task >= len(pool_list):
        return pool_list
    epoch = (iter_idx * per_task) // len(pool_list)
    offset = (iter_idx * per_task) % len(pool_list)
    rng = random.Random(base_seed + epoch * 9973)
    perm = list(pool_list)
    rng.shuffle(perm)
    chosen = perm[offset : offset + per_task]
    if len(chosen) < per_task:
        rng2 = random.Random(base_seed + (epoch + 1) * 9973)
        perm2 = list(pool_list)
        rng2.shuffle(perm2)
        need = per_task - len(chosen)
        chosen.extend([s for s in perm2 if s not in chosen][:need])
    return sorted(chosen)


def compute_episode_return(
    success: bool,
    steps: int,
    max_steps: int,
    total_reward: float,
    invalid_replies: int,
    reward_mode: str = "shaped",
) -> float:
    """Identical scalar episode return across Old Env and New Env.

    reward_mode == "shaped" (default):
      fast solve (1.07..1.35) > slow solve (1.00..1.07) > high-reward near-miss (0.04..0.14)
      > far failure (0.00..0.01) > invalid-heavy failure (-0.05..0.00).
    reward_mode == "binary":
      pure binary terminal outcome R(tau) = 1.0 if success else 0.0.
    """
    if reward_mode == "binary":
        return 1.0 if success else 0.0
    if reward_mode != "shaped":
        raise ValueError(f"Unknown reward_mode={reward_mode!r}")
    eff_steps = max(int(steps), 1)
    eff_max = max(int(max_steps), 1)
    mean_step_rew = float(total_reward) / eff_steps
    dense_bonus = 0.15 * math.tanh(mean_step_rew / 5.0)
    speed_bonus = (1.0 + 0.2 * max(0, eff_max - int(steps)) / eff_max) if success else 0.0
    invalid_pen = 0.05 * (int(invalid_replies) / eff_steps)
    return float(speed_bonus + dense_bonus - invalid_pen)


def normalize_env_name(name: str) -> str:
    return name if name.startswith("llf-") else f"llf-metaworld-{name}-v2"


def short_task_name(env_name: str) -> str:
    if env_name.startswith("llf-metaworld-") and env_name.endswith("-v2"):
        return env_name[len("llf-metaworld-") : -len("-v2")]
    return env_name


def parse_action(text: str) -> Optional[str]:
    if not text:
        return None
    lines = text.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        m = _LABEL.match(lines[i])
        if m:
            rest = m.group(1).strip().strip("*_` ")
            if not rest:
                rest = next((l.strip() for l in lines[i + 1 :] if l.strip()), "")
            bracket = re.search(r"\[([^\[\]]*)\]", rest)
            nums = re.findall(_NUM, bracket.group(1) if bracket else rest)
            if len(nums) == 4:
                vals = [max(-1.0, min(1.0, float(x))) for x in nums]
                return str(vals)
    nums = re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", text)
    if len(nums) < 4:
        return None
    vals = [max(-1.0, min(1.0, float(x))) for x in nums[:4]]
    return str(vals)


def obs_to_text(o: Any) -> str:
    if isinstance(o, str):
        return o
    if isinstance(o, dict):
        o = {k: v for k, v in o.items() if not (isinstance(v, np.ndarray) and v.ndim >= 2)}
    return json.dumps(o, cls=NpEncoder)


def hand_from_obs(obs: Any) -> Optional[List[float]]:
    m = re.search(r"""["']hand_pos\\*["']\s*:\s*\\*["']([^"'\\]*)""", str(obs))
    if not m:
        return None
    v = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", m.group(1))]
    return v[:3] if len(v) >= 3 else None


def hold_action(obs: Any, last_gripper: float) -> str:
    h = hand_from_obs(obs)
    if h is None:
        return "[0.0, 0.0, 0.0, 0.0]"
    return str([round(x, 3) for x in h] + [float(last_gripper)])


def format_record(r: Dict[str, Any]) -> str:
    lines = [f"[Step {r['t']}]"]
    if r["action"] is not None:
        lines.append(
            f"Your action: {r['action']}" + (" (invalid reply, hand held in place)" if r["invalid"] else "")
        )
        lines.append(f"Reward: {r['reward']:.3f}")
    if r["feedback"] is not None and str(r["feedback"]).strip():
        lines.append(f"Feedback: {r['feedback']}")
    lines.append(f"Observation: {r['obs']}")
    return "\n".join(lines)


def build_prompt(first_instruction: str, records: List[Dict[str, Any]], history_len: Optional[int]) -> str:
    window = records if history_len is None else records[-history_len:]
    text = "Task instruction: " + first_instruction + "\n\n"
    text += "\n\n".join(format_record(r) for r in window)
    text += "\n\nAction:"
    return text


def assert_no_action_leak(feedback_text: Optional[str], env_mode: str) -> None:
    if env_mode == "hint" and feedback_text is not None:
        raise RuntimeError(f"Per-step feedback must be None in env_mode='hint', got {feedback_text!r}")
    if not feedback_text or env_mode in ("action",):
        return
    if env_mode == "hn":
        m = _COORD_LEAK_RE.search(feedback_text)
        if m:
            raise RuntimeError(f"Coordinate leak detected in env_mode={env_mode}: {m.group(0)!r} in {feedback_text!r}")
    elif env_mode == "facts":
        if "Suggested next action" in feedback_text or "\nNext:" in feedback_text or feedback_text.startswith("Next:"):
            raise RuntimeError(f"Imperative/action leak detected in facts feedback: {feedback_text!r}")


def load_feedback_program(path: str):
    p = pathlib.Path(path).resolve()
    if not p.exists():
        raise SystemExit(f"Feedback program not found: {p}")
    if str(p.parent) not in sys.path:
        sys.path.insert(0, str(p.parent))
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    missing = [n for n in REQUIRED_API if not hasattr(mod, n)]
    if missing:
        raise SystemExit(f"{p.name} is missing required names: {missing}")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
    return mod, str(p), sha


def make_rl_env(root_dir: pathlib.Path, env_name: str, layouts: int, env_mode: str):
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))
    import mw_env  # imports llfbench & applies _patch_handle_pull_expert()
    import llfbench as gym

    with _ENV_MAKE_LOCK:
        if env_mode == "hn":
            st = np.random.get_state()
            np.random.seed(layouts)
            try:
                raw_env = gym.make(env_name, visual=False, feedback_type=["r", "hp", "hn"])
            finally:
                np.random.set_state(st)
            return gym.envs.env_wrappers.TextWrapper(raw_env)
        return mw_env.make(env_name, layouts=layouts, visual=False, text=True)


def reset_rl_env(root_dir: pathlib.Path, env: Any, seed: int):
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))
    import mw_env

    with _ENV_MAKE_LOCK:
        return mw_env.reset(env, seed)


def call_vllm_chat(
    session: requests.Session,
    base_url: str,
    model_tag: str,
    messages: List[Dict[str, str]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    req_seed: Optional[int],
    max_retries: int = 5,
) -> Tuple[str, int, int]:
    url = base_url.rstrip("/") + "/chat/completions"
    body: Dict[str, Any] = {
        "model": model_tag,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    if temperature > 0.0:
        body["top_p"] = float(top_p)
        if req_seed is not None:
            body["seed"] = int(req_seed)
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            r = session.post(url, json=body, timeout=300)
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
            time.sleep(min(3 * (attempt + 1), 15))
    raise RuntimeError(f"vLLM request failed after {max_retries} attempts: {last_err}")


def run_single_episode(
    env: Any,
    session: requests.Session,
    root_dir: pathlib.Path,
    env_name: str,
    seed: int,
    group_member: int,
    iter_idx: int,
    env_mode: str,
    temperature: float,
    top_p: float,
    max_steps: int,
    max_tokens: int,
    history_len: Optional[int],
    base_url: str,
    model_tag: str,
    prog: Any,
    prog_sha: Optional[str],
    record_turns: bool,
    reward_mode: str = "shaped",
) -> Dict[str, Any]:
    t_ep0 = time.time()
    observation, info = reset_rl_env(root_dir, env, seed)
    env_instruction = str(observation["instruction"])
    use_prog_step = env_mode in ("facts", "direction", "action")
    use_prog_inst = use_prog_step or (env_mode == "hint")
    first_instruction = env_instruction
    spec = None
    traj = None

    if use_prog_inst:
        spec = prog.make_spec(env_name, max_steps)
        first_instruction = prog.make_instruction(spec)
    if use_prog_step:
        state = prog.parse_state(observation["observation"], spec)
        traj = [prog.Record(state=state, info=info, stage=prog.infer_stage(spec, state, info))]
        fb = prog.make_feedback(spec, state, info, traj, level=env_mode)
    elif env_mode == "hn":
        fb = observation.get("feedback") or None
    else:
        fb = None

    assert_no_action_leak(fb, env_mode)

    obs0_str = obs_to_text(observation["observation"])
    records: List[Dict[str, Any]] = [
        dict(t=0, action=None, invalid=False, reward=None, feedback=fb, obs=obs0_str)
    ]

    done = False
    cumulative_reward = 0.0
    t = 0
    n_invalid = 0
    success = False
    last_gripper = 0.0
    ep_ptok = 0
    ep_ctok = 0
    turns: List[Dict[str, Any]] = []

    while not done and t < max_steps:
        prompt_text = build_prompt(first_instruction, records, history_len)
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt_text},
        ]
        req_seed = None
        if temperature > 0.0:
            h_in = f"{iter_idx}:{env_name}:{seed}:{group_member}:{t}".encode("utf-8")
            req_seed = int.from_bytes(hashlib.sha256(h_in).digest()[:4], "little") & 0x7FFFFFFF

        raw_reply, ptok, ctok = call_vllm_chat(
            session=session,
            base_url=base_url,
            model_tag=model_tag,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            req_seed=req_seed,
        )
        ep_ptok += ptok
        ep_ctok += ctok

        parsed = parse_action(raw_reply)
        invalid = parsed is None
        if invalid:
            exec_action = hold_action(records[-1]["obs"], last_gripper)
            n_invalid += 1
        else:
            exec_action = parsed
        last_gripper = float(json.loads(exec_action)[3])

        observation, reward, terminated, truncated, info = env.step(exec_action)
        t += 1
        reward_f = float(reward)
        cumulative_reward += reward_f

        if record_turns:
            turns.append(
                {
                    "t": t,
                    "messages": messages + [{"role": "assistant", "content": raw_reply}],
                    "raw_reply": raw_reply,
                    "action": exec_action,
                    "invalid": bool(invalid),
                    "reward": reward_f,
                    "prompt_tokens": ptok,
                    "completion_tokens": ctok,
                }
            )

        if use_prog_step:
            state = prog.parse_state(observation["observation"], spec)
            assert traj is not None
            traj.append(
                prog.Record(
                    state=state,
                    info=info,
                    action=np.array(json.loads(exec_action), dtype=float),
                    invalid=invalid,
                    reward=reward_f,
                    stage=prog.infer_stage(spec, state, info),
                )
            )
            fb = prog.make_feedback(spec, state, info, traj, level=env_mode)
        elif env_mode == "hn":
            fb = observation.get("feedback") or None
        else:
            fb = None

        assert_no_action_leak(fb, env_mode)
        obs_str = obs_to_text(observation["observation"])
        records.append(
            dict(t=t, action=exec_action, invalid=invalid, reward=reward_f, feedback=fb, obs=obs_str)
        )

        success = bool(info.get("success", False))
        done = bool(terminated or truncated or success)

    wall_s = time.time() - t_ep0
    ep_return = compute_episode_return(
        success=success,
        steps=t,
        max_steps=max_steps,
        total_reward=cumulative_reward,
        invalid_replies=n_invalid,
        reward_mode=reward_mode,
    )
    return {
        "iter": iter_idx,
        "env": env_name,
        "task": short_task_name(env_name),
        "seed": int(seed),
        "layout_idx": layout_index(int(seed)),
        "group_member": int(group_member),
        "env_mode": env_mode,
        "reward_mode": reward_mode,
        "feedback_program_sha": prog_sha if use_prog_inst else None,
        "temperature": float(temperature),
        "success": bool(success),
        "steps": int(t),
        "total_reward": round(float(cumulative_reward), 6),
        "episode_return": round(float(ep_return), 6),
        "invalid_replies": int(n_invalid),
        "prompt_tokens": int(ep_ptok),
        "completion_tokens": int(ep_ctok),
        "wall_s": round(float(wall_s), 3),
        "turns": turns if record_turns else [],
    }


def summarize_episodes(
    episodes: List[Dict[str, Any]],
    mode: str,
    iter_idx: int,
    env_mode: str,
    suite: str,
    tasks: List[str],
    layouts: int,
    prog_sha: Optional[str],
    wall_total_s: float,
) -> Dict[str, Any]:
    n_eps = len(episodes)
    solved = sum(1 for e in episodes if e["success"])
    solved_steps = [e["steps"] for e in episodes if e["success"]]

    by_group: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for e in episodes:
        by_group.setdefault((e["task"], int(e["seed"])), []).append(e)

    n_groups = len(by_group)
    n_active_groups = 0
    n_mixed_solve_groups = 0
    for grp in by_group.values():
        rets = [g["episode_return"] for g in grp]
        succs = [1 if g["success"] else 0 for g in grp]
        if max(rets) - min(rets) >= 1e-5:
            n_active_groups += 1
        if 0 < sum(succs) < len(succs):
            n_mixed_solve_groups += 1

    per_task: Dict[str, Any] = {}
    for t in tasks:
        t_eps = [e for e in episodes if e["task"] == t]
        if not t_eps:
            continue
        t_solved = sum(1 for e in t_eps if e["success"])
        t_ssteps = [e["steps"] for e in t_eps if e["success"]]
        per_task[t] = {
            "n_episodes": len(t_eps),
            "success_count": t_solved,
            "success_rate": round(t_solved / len(t_eps), 6),
            "mean_steps": round(float(np.mean([e["steps"] for e in t_eps])), 3),
            "mean_solved_steps": round(float(np.mean(t_ssteps)), 3) if t_ssteps else None,
            "mean_reward": round(float(np.mean([e["total_reward"] for e in t_eps])), 4),
            "mean_episode_return": round(float(np.mean([e["episode_return"] for e in t_eps])), 5),
            "invalid_replies": int(sum(e["invalid_replies"] for e in t_eps)),
        }

    pair_outcomes = {}
    if mode == "eval":
        for e in sorted(episodes, key=lambda x: (x["task"], x["seed"])):
            pair_outcomes[f"{e['task']}:{e['seed']}"] = {
                "success": bool(e["success"]),
                "steps": int(e["steps"]),
                "episode_return": float(e["episode_return"]),
            }

    return {
        "finished_normally": True,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "mode": mode,
        "iter": int(iter_idx),
        "suite": suite,
        "tasks": tasks,
        "env_mode": env_mode,
        "layouts_pool": int(layouts),
        "feedback_program_sha": prog_sha,
        "n_episodes": n_eps,
        "success_count": int(solved),
        "success_rate": round(solved / max(n_eps, 1), 6),
        "mean_steps": round(float(np.mean([e["steps"] for e in episodes])), 3) if episodes else 0.0,
        "mean_solved_steps": round(float(np.mean(solved_steps)), 3) if solved_steps else None,
        "mean_reward": round(float(np.mean([e["total_reward"] for e in episodes])), 4) if episodes else 0.0,
        "mean_episode_return": round(float(np.mean([e["episode_return"] for e in episodes])), 5) if episodes else 0.0,
        "total_invalid_replies": int(sum(e["invalid_replies"] for e in episodes)),
        "total_prompt_tokens": int(sum(e["prompt_tokens"] for e in episodes)),
        "total_completion_tokens": int(sum(e["completion_tokens"] for e in episodes)),
        "n_groups": int(n_groups),
        "n_active_groups": int(n_active_groups),
        "n_mixed_solve_groups": int(n_mixed_solve_groups),
        "wall_s": round(float(wall_total_s), 2),
        "per_task": per_task,
        "pair_outcomes": pair_outcomes,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="MT3 / MT10 parallel vLLM rollout & eval runner for GRPO/RLOO.")
    ap.add_argument("--root-dir", default="/u701/x366li/llf/team-learned-feedback")
    ap.add_argument("--suite", choices=["mt3", "mt10", "llf8", "custom"], default="mt3")
    ap.add_argument("--tasks", default=None, help="'+' or ',' separated task names when --suite custom (or override)")
    ap.add_argument("--env-mode", choices=["none", "hn", "hint", "facts", "direction", "action"], required=True)
    ap.add_argument("--reward-mode", choices=["shaped", "binary"], default="shaped")
    ap.add_argument("--mode", choices=["eval", "rollout"], required=True)
    ap.add_argument("--iter", type=int, default=0)
    ap.add_argument("--eval-seeds", default=None, help="Explicit '+' or ',' separated eval seeds (default: 20 BED seeds)")
    ap.add_argument("--train-pool-size", type=int, default=40, help="Distinct layouts in TRAIN_LAYOUTS=1000")
    ap.add_argument("--train-seeds-per-task", type=int, default=6)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--schedule-seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--history-len", default="all")
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--feedback-program", default="feedback_mw_gen1.py")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--out-summary", required=True)
    args = ap.parse_args(argv)

    root_dir = pathlib.Path(args.root_dir).resolve()
    if args.tasks:
        tasks = [short_task_name(x.strip()) for x in re.split(r"[+,]", args.tasks) if x.strip()]
    else:
        if args.suite == "custom":
            raise SystemExit("--tasks required when --suite custom")
        tasks = list(SUITES[args.suite])

    env_names = [normalize_env_name(t) for t in tasks]
    history_len = None if str(args.history_len).lower() == "all" else int(args.history_len)

    if args.mode == "eval":
        layouts = EVAL_LAYOUTS
        group_size = 1
        temperature = 0.0 if args.temperature is None else float(args.temperature)
        record_turns = False
        if args.eval_seeds:
            seeds = [int(x) for x in re.split(r"[+,]", args.eval_seeds) if x.strip()]
        else:
            seeds = list(DEFAULT_EVAL_SEEDS)
    else:
        layouts = TRAIN_LAYOUTS
        group_size = int(args.group_size)
        temperature = 0.7 if args.temperature is None else float(args.temperature)
        record_turns = True
        pool = distinct_layout_seeds(start=1001, k=args.train_pool_size)
        seeds = select_iter_train_seeds(
            pool=pool,
            per_task=args.train_seeds_per_task,
            iter_idx=args.iter,
            base_seed=args.schedule_seed,
        )

    expected_n = len(env_names) * len(seeds) * group_size
    out_summary_p = pathlib.Path(args.out_summary)
    out_jsonl_p = pathlib.Path(args.out_jsonl)
    if out_summary_p.exists() and out_jsonl_p.exists():
        try:
            prev = json.loads(out_summary_p.read_text(encoding="utf-8"))
            if prev.get("finished_normally") and prev.get("n_episodes") == expected_n:
                print(
                    f"[SKIP] {args.mode} iter={args.iter} already complete ({prev['success_count']}/{expected_n})",
                    flush=True,
                )
                return
        except Exception:
            pass

    use_prog = args.env_mode in ("hint", "facts", "direction", "action")
    prog = prog_sha = None
    if use_prog:
        fb_path = pathlib.Path(args.feedback_program)
        if not fb_path.is_absolute():
            fb_path = root_dir / fb_path
        prog, _, prog_sha = load_feedback_program(str(fb_path))
        if hasattr(prog, "supports"):
            unsupported = [e for e in env_names if not prog.supports(e)]
            if unsupported:
                raise SystemExit(f"Unsupported tasks for {fb_path.name}: {unsupported}")

    jobs: List[Tuple[int, str, int, int]] = []
    job_idx = 0
    for env_name in env_names:
        for s in seeds:
            for g in range(group_size):
                jobs.append((job_idx, env_name, int(s), int(g)))
                job_idx += 1

    import queue
    n_workers = max(1, min(int(args.workers), len(jobs)))
    slot_pool: "queue.Queue[Tuple[Dict[str, Any], requests.Session]]" = queue.Queue()
    created_envs: List[Any] = []
    for _ in range(n_workers):
        slot_envs: Dict[str, Any] = {}
        for env_name in env_names:
            env = make_rl_env(root_dir=root_dir, env_name=env_name, layouts=layouts, env_mode=args.env_mode)
            slot_envs[env_name] = env
            created_envs.append(env)
        slot_pool.put((slot_envs, requests.Session()))

    def worker_fn(item: Tuple[int, str, int, int]) -> Tuple[int, Dict[str, Any]]:
        idx, env_name, s, g = item
        slot_envs, session = slot_pool.get()
        try:
            ep = run_single_episode(
                env=slot_envs[env_name],
                session=session,
                root_dir=root_dir,
                env_name=env_name,
                seed=s,
                group_member=g,
                iter_idx=args.iter,
                env_mode=args.env_mode,
                temperature=temperature,
                top_p=args.top_p,
                max_steps=args.max_steps,
                max_tokens=args.max_tokens,
                history_len=history_len,
                base_url=args.base_url,
                model_tag=args.model,
                prog=prog,
                prog_sha=prog_sha,
                record_turns=record_turns,
                reward_mode=args.reward_mode,
            )
            return idx, ep
        finally:
            slot_pool.put((slot_envs, session))

    print(
        f"[START] mode={args.mode} iter={args.iter} env_mode={args.env_mode} layouts={layouts} "
        f"tasks={len(tasks)} seeds={len(seeds)} G={group_size} total_eps={expected_n} temp={temperature}",
        flush=True,
    )
    t0 = time.time()
    results: List[Optional[Dict[str, Any]]] = [None] * expected_n
    done_cnt = 0
    solved_cnt = 0

    try:
        with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
            futs = [ex.submit(worker_fn, item) for item in jobs]
            for fut in as_completed(futs):
                idx, ep = fut.result()
                results[idx] = ep
                done_cnt += 1
                if ep["success"]:
                    solved_cnt += 1
                if done_cnt == 1 or done_cnt % 20 == 0 or done_cnt == expected_n:
                    print(
                        f"  [{args.mode} iter={args.iter}] {done_cnt}/{expected_n} "
                        f"solved={solved_cnt} ({solved_cnt/done_cnt*100:.1f}%) elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )
    finally:
        for env in created_envs:
            try:
                env.close()
            except Exception:
                pass

    episodes = [r for r in results if r is not None]
    if len(episodes) != expected_n:
        raise RuntimeError(f"Expected {expected_n} episodes, got {len(episodes)}")

    wall_total_s = time.time() - t0
    out_jsonl_p.parent.mkdir(parents=True, exist_ok=True)
    out_summary_p.parent.mkdir(parents=True, exist_ok=True)

    tmp_jsonl = out_jsonl_p.with_suffix(".jsonl.tmp")
    with open(tmp_jsonl, "w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(ep, cls=NpEncoder) + "\n")
    tmp_jsonl.replace(out_jsonl_p)

    summary = summarize_episodes(
        episodes=episodes,
        mode=args.mode,
        iter_idx=args.iter,
        env_mode=args.env_mode,
        suite=args.suite,
        tasks=tasks,
        layouts=layouts,
        prog_sha=prog_sha,
        wall_total_s=wall_total_s,
    )
    tmp_sum = out_summary_p.with_suffix(".json.tmp")
    tmp_sum.write_text(json.dumps(summary, indent=2, cls=NpEncoder), encoding="utf-8")
    tmp_sum.replace(out_summary_p)

    print(
        f"[DONE] mode={args.mode} iter={args.iter} env_mode={args.env_mode}: "
        f"{summary['success_count']}/{summary['n_episodes']} ({summary['success_rate']*100:.1f}%) "
        f"mean_steps={summary['mean_steps']:.2f} return={summary['mean_episode_return']:.4f} "
        f"active_groups={summary['n_active_groups']}/{summary['n_groups']} wall={wall_total_s:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
