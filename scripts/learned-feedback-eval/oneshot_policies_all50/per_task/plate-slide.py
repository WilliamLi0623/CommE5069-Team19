import math
import re
import numpy as np


def _parse(val):
    """Convert a stringified scalar/array like '[0.006 0.6 0.194]' to np.ndarray."""
    if isinstance(val, (int, float)):
        return np.array([float(val)])
    if isinstance(val, (list, tuple, np.ndarray)):
        return np.asarray(val, dtype=float).ravel()
    nums = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", str(val))
    return np.array([float(n) for n in nums], dtype=float)


def _get(obs, key, default):
    if key in obs:
        arr = _parse(obs[key])
        if arr.size > 0:
            return arr
    return np.asarray(default, dtype=float)


# Offsets relative to the puck/plate: approach from behind (smaller y) and push +y.
_BEHIND = np.array([0.0, -0.055, 0.03])
_HOVER = np.array([0.0, 0.0, 0.10])
_GOAL_Y = 0.9


def _pushing_started(history, puck_now):
    """Latch push phase once the puck has clearly moved, or the hand was already low behind it."""
    if not history:
        return False
    try:
        first_obs = history[0][0]
        puck0 = _get(first_obs, "puck_pos", puck_now)
        if puck_now[1] - puck0[1] > 0.02:
            return True
    except Exception:
        pass
    return False


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos", [0.0, 0.6, 0.2])[:3]
    puck = _get(obs, "puck_pos", [0.0, 0.6, 0.015])[:3]
    shelf_x = float(_get(obs, "shelf_x", [0.0])[0])

    behind = puck + _BEHIND
    aligned_xy = np.linalg.norm(hand[:2] - behind[:2]) <= 0.03
    low_enough = abs(hand[2] - behind[2]) <= 0.04

    if _pushing_started(history, puck) or (aligned_xy and low_enough):
        # Push the plate toward the goal along +y, steering x toward the shelf.
        target = np.array([shelf_x, _GOAL_Y, behind[2]])
    elif aligned_xy:
        # Descend behind the plate.
        target = behind.copy()
    else:
        # Move above the spot behind the plate first to avoid hitting it.
        target = behind + _HOVER
        # If already near the right height, skip extra lift to save steps.
        if hand[2] < behind[2] + 0.05 and np.linalg.norm(hand[:2] - behind[:2]) < 0.06:
            target = behind.copy()

    target = np.clip(target, -1.0, 1.0)
    gripper = -1.0  # keep gripper open; the task only needs pushing
    return [float(target[0]), float(target[1]), float(target[2]), gripper]
