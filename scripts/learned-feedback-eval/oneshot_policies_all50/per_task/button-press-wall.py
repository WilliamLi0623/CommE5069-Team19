import math
import re
import numpy as np

# Policy for llf-metaworld-button-press-wall-v2.
# Plan: align x with the button, set the approach height, then drive forward in +y
# to press the button. If the hand stalls in front of the button (blocked by the
# wall), raise the approach height and try again.

_NUM_RE = re.compile(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+(?:[eE][-+]?\d+)?")

_X_TOL = 0.02          # x alignment tolerance
_Z_TOL = 0.02          # z alignment tolerance
_PUSH_DEPTH = 0.20     # target this far past the button face along +y
_STALL_DY = 0.002      # min y progress per step while pushing
_WALL_GAP = 0.08       # hand this far short of the button counts as blocked
_Z_STEP = 0.03         # height increment after each stall
_Z_OFFSET_MAX = 0.15

_state = {"z_offset": 0.0, "stall": 0}


def _parse(val):
    if isinstance(val, (list, tuple, np.ndarray)):
        return np.asarray(val, dtype=float).ravel()
    nums = _NUM_RE.findall(str(val))
    return np.array([float(n) for n in nums], dtype=float)


def _vec3(obs, key, default):
    try:
        v = _parse(obs.get(key, default))
        if v.size >= 3 and np.all(np.isfinite(v[:3])):
            return v[:3]
    except Exception:
        pass
    return np.asarray(default, dtype=float)


def _clip_target(t):
    t = np.asarray(t, dtype=float)
    t[0] = np.clip(t[0], -0.5, 0.5)
    t[1] = np.clip(t[1], 0.35, 1.0)
    t[2] = np.clip(t[2], 0.05, 0.30)
    return np.clip(t, -1.0, 1.0)


def act(obs: dict, step: int, history: list) -> list:
    if step == 0 or not history:
        _state["z_offset"] = 0.0
        _state["stall"] = 0

    hand = _vec3(obs, "hand_pos", [0.0, 0.4, 0.2])
    button = _vec3(obs, "button_pos", [0.0, 0.7, 0.115])

    target_z = button[2] + _state["z_offset"]
    gripper = 1.0  # keep fingers closed so they act as a rigid pusher

    # Phase 1: align x (and move toward the approach height at the same time).
    if abs(hand[0] - button[0]) > _X_TOL:
        target = [button[0], hand[1], target_z]
        _state["stall"] = 0
        return [float(v) for v in _clip_target(target)] + [gripper]

    # Phase 2: settle the approach height before moving forward.
    if abs(hand[2] - target_z) > _Z_TOL:
        target = [button[0], hand[1], target_z]
        _state["stall"] = 0
        return [float(v) for v in _clip_target(target)] + [gripper]

    # Phase 3: push forward through the button. Detect stalls caused by the wall.
    if history:
        prev_hand = _vec3(history[-1][0], "hand_pos", hand)
        dy = hand[1] - prev_hand[1]
        blocked = hand[1] < button[1] - _WALL_GAP
        if dy < _STALL_DY and blocked:
            _state["stall"] += 1
        else:
            _state["stall"] = 0
        if _state["stall"] >= 2 and _state["z_offset"] < _Z_OFFSET_MAX:
            _state["z_offset"] = min(_state["z_offset"] + _Z_STEP, _Z_OFFSET_MAX)
            _state["stall"] = 0
            target_z = button[2] + _state["z_offset"]
            # Back off slightly while rising so the hand clears the wall edge.
            target = [button[0], hand[1] - 0.02, target_z]
            return [float(v) for v in _clip_target(target)] + [gripper]

    target = [button[0], button[1] + _PUSH_DEPTH, target_z]
    return [float(v) for v in _clip_target(target)] + [gripper]
