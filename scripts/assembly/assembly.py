"""Read-only instrumentation around the pinned upstream Assembly environment."""

import hashlib
import json
import random
import re
import time
from contextlib import contextmanager

import gymnasium as gym
import llfbench  # registers the environment
import numpy as np

from provenance import CONFIG_DIR
from llfbench.envs.metaworld.wrapper import MetaworldWrapper

ENV_ID = "llf-metaworld-assembly-v2"
BANK_SEED = 19026
ARMS = {"B0": "n", "R": "r", "B1": ["r", "hp", "hn"], "B2": "a", "B3": "n", "L2": "n", "O1": "n",
        "B3-box": "n", "B3-workspace": "n", "L3-box": "n", "L3-workspace": "n",
        "L3R-box": "n", "L3R-workspace": "n", "L3I-box": "n", "L3I-workspace": "n"}
# Native mocap workspace established in Phase 0 (see analyze_pilot.MOCAP_LOW/HIGH).
MOCAP_LOW = (-0.5, 0.4, 0.05)
MOCAP_HIGH = (0.5, 1.0, 0.5)
ACTIONS = ("nominal", "open_at_handle", "empty_close", "drop", "underreach")
DECIMAL = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
ARRAY_PATTERN = re.compile(r"\[\s*(" + DECIMAL + r"(?:(?: *, *| +)" + DECIMAL + r"){3})\s*\]")


def parse_action(text):
    """Accept a finite four-vector in decimal/scientific notation, without executing text."""
    if not isinstance(text, str) or len(text) > 128:
        raise ValueError("Expected one bracketed four-vector")
    match = ARRAY_PATTERN.fullmatch(text.strip())
    if match is None:
        raise ValueError("Expected one bracketed four-vector")
    action = np.array([float(value) for value in re.split(r"[ ,]+", match[1])])
    if not np.isfinite(action).all() or np.abs(action).max() > 1.0:
        raise ValueError("Action is nonfinite or outside the declared Box")
    return action


def parse_skyline(text):
    matches = list(ARRAY_PATTERN.finditer(text))
    if len(matches) != 1:
        raise ValueError("Expected exactly one upstream future-action array")
    return parse_action(matches[0][0])


@contextmanager
def environment(feedback_type="a", paraphrase="random"):
    # The upstream factory calls MT1 without passing a seed. Its task bank uses
    # the global NumPy RNG, whereas reset(seed=...) selects a bank index.
    np.random.seed(BANK_SEED)
    random.seed(BANK_SEED)
    env = llfbench.make(ENV_ID, feedback_type=feedback_type)
    wrapper = env
    chain = []
    while not isinstance(wrapper, MetaworldWrapper):
        chain.append(type(wrapper).__name__)
        wrapper = wrapper.env
    chain.extend([type(wrapper).__name__, type(wrapper.env).__name__, type(wrapper.mw_env).__name__])
    wrapper.set_paraphrase_method(paraphrase)
    try:
        yield env, wrapper, chain
    finally:
        env.close()


def audit_state(wrapper):
    """Evaluator data. Never pass this object to the feedback program or student."""
    native = wrapper.mw_env
    raw = wrapper.current_observation
    handle_id = native.data.geom("WrenchHandle").id
    touching = native.touching_object(handle_id)
    contact_names = {
        tuple(sorted((native.model.geom(contact.geom1).name, native.model.geom(contact.geom2).name)))
        for contact in native.data.contact
    }
    return {
        "raw": raw.tolist(),
        "hand": raw[:3].tolist(),
        "aperture": float(raw[3]),
        "wrench": raw[4:7].tolist(),
        "peg": raw[-3:].tolist(),
        "wrench_center": native.data.site("RoundNut").xpos.tolist(),
        "both_pads_touch_handle": bool(touching),
        "contact_geom_pairs": sorted([list(pair) for pair in contact_names]),
        "low_steps": int(native.curr_path_length),
        "physics_frame_skip": native.frame_skip,
        "task_hash": hashlib.sha256(native._last_rand_vec.tobytes()).hexdigest(),
    }


def step(env, wrapper, action, before):
    tick = time.perf_counter()
    obs, reward, terminated, truncated, info = env.step(action)
    after = audit_state(wrapper)
    low_steps = after["low_steps"] - before["low_steps"]
    return obs, {
        "action": action.tolist(),
        "before": before,
        "after": after,
        "reward": reward,
        "success": bool(info["success"]),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "grasp_reward_proxy": bool(info["grasp_success"]),
        "grasp_reward": float(info["grasp_reward"]),
        "position_error_linf": float(np.max(np.abs(action[:3] - after["hand"]))),
        "hand_movement": float(np.linalg.norm(np.subtract(after["hand"], before["hand"]))),
        "wrench_movement": float(np.linalg.norm(np.subtract(after["wrench"], before["wrench"]))),
        "low_steps": low_steps,
        "physics_frames": low_steps * after["physics_frame_skip"],
        "physics_ms": (time.perf_counter() - tick) * 1000,
        "original_feedback": obs["feedback"],
    }


def fault_action(kind, index, state):
    """Prespecified legal interventions, computed once and replayed per seed.

    This manual policy is evaluator-owned. Its actions are not expert labels.
    """
    hand = np.array(state["hand"])
    wrench = np.array(state["wrench"])
    handle = wrench + [-0.02, 0.0, 0.03]
    if kind == "open_at_handle":
        return np.r_[handle, 0.0] if index < 2 else None
    if kind == "empty_close":
        return np.r_[hand, 1.0] if index < 3 else None
    if kind == "underreach":
        return np.array([0.45, 0.95, 0.42, 0.0]) if index == 0 else None
    if kind == "drop":
        actions = (
            np.r_[wrench + [-0.02, 0.0, 0.1], 0.0],
            np.r_[handle, 0.6],
            np.r_[handle + [0.0, 0.0, 0.12], 0.6],
            np.r_[hand + [0.0, 0.0, 0.015], -1.0],
            np.r_[hand + [0.0, 0.0, 0.015], -1.0],
        )
        return actions[index] if index < len(actions) else None
    if kind != "nominal":
        raise ValueError(kind)
    return None


def fault_outcome(fault, prefix):
    if fault == "nominal":
        return None
    last = prefix[-1]
    final = last["after"]
    if fault == "underreach":
        return last["position_error_linf"] > 0.04 and last["low_steps"] == 20
    if fault == "empty_close":
        return (
            final["aperture"] < 0.36
            and not final["both_pads_touch_handle"]
            and np.linalg.norm(np.subtract(final["hand"], final["wrench"])) > 0.08
        )
    if fault == "open_at_handle":
        return (
            final["aperture"] > 0.60
            and not final["both_pads_touch_handle"]
            and np.linalg.norm(np.subtract(final["hand"], final["wrench"])) < 0.065
        )
    if fault == "drop":
        lifted = prefix[2]["after"]
        lift = lifted["wrench"][2] - prefix[0]["before"]["wrench"][2]
        fall = lifted["wrench"][2] - final["wrench"][2]
        return (lift > 0.025 and fall > 0.025 and final["aperture"] > 0.60
                and np.linalg.norm(np.subtract(lifted["hand"], lifted["wrench"])) < 0.065
                and final["hand"][2] > lifted["hand"][2] - 0.015)
    raise ValueError(fault)


def recovery_now(fault, transition, prefix):
    if fault == "underreach":
        missed_target = prefix[-1]["action"][:3]
        return np.max(np.abs(np.subtract(missed_target, transition["after"]["hand"]))) <= 0.02
    after = transition["after"]
    return (after["aperture"] < 0.65
            and after["wrench"][2] - prefix[0]["before"]["wrench"][2] > 0.025
            and np.linalg.norm(np.subtract(after["hand"], after["wrench"])) < 0.065)


def load_manifest():
    return json.loads((CONFIG_DIR / "manifest.json").read_text(encoding="utf-8"))


def emit(file, row):
    file.write(json.dumps(row, ensure_ascii=True, allow_nan=False) + "\n")
    file.flush()
