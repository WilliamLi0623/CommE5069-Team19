import math
import re
import numpy as np

_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")

# Approximate safe workspace for the Sawyer hand in Meta-World.
_LOW = np.array([-0.5, 0.35, 0.05])
_HIGH = np.array([0.5, 1.0, 0.35])


def _parse_vec(value, size=3):
    """Parse a stringified numpy array (e.g. "[0.006 0.6   0.194]") into a float vector."""
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value, dtype=float).ravel()
    else:
        nums = _FLOAT_RE.findall(str(value))
        if not nums:
            return None
        arr = np.array([float(n) for n in nums], dtype=float)
    if arr.size < size:
        return None
    return arr[:size]


def _get(obs, *keys):
    for k in keys:
        if k in obs:
            v = _parse_vec(obs[k])
            if v is not None:
                return v
    return None


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos", "hand", "ee_pos")
    goal = _get(obs, "goal_pos", "goal", "target_pos")

    if hand is None:
        hand = np.array([0.0, 0.6, 0.2])
    if goal is None:
        # Fall back to the last known goal in this episode, else hold position.
        for past_obs, _, _ in reversed(history or []):
            goal = _get(past_obs, "goal_pos", "goal", "target_pos")
            if goal is not None:
                break
    if goal is None:
        goal = hand.copy()

    err = goal - hand
    dist = float(np.linalg.norm(err))

    # The P-controller converges asymptotically, so aim slightly past the goal
    # while far away to speed up the approach, then target the goal exactly
    # once close to avoid overshoot and oscillation.
    if dist > 0.03:
        overshoot = 0.5 * err
        mag = float(np.linalg.norm(overshoot))
        max_over = 0.08
        if mag > max_over:
            overshoot *= max_over / mag
        target = goal + overshoot
    else:
        target = goal.copy()

    target = np.clip(target, _LOW, _HIGH)
    target = np.clip(target, -1.0, 1.0)

    gripper = -1.0  # keep gripper open; irrelevant for reaching
    return [float(target[0]), float(target[1]), float(target[2]), gripper]
