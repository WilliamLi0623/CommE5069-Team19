import math
import re
import numpy as np

# Offset from the reported button position to the point the hand should hit.
# This matches the Meta-World scripted policy for coffee-button-v2.
BUTTON_OFFSET = np.array([0.0, 0.0, -0.07])
# How far past the button (in +y) to aim while pressing, so the P-controller
# keeps pushing through the button travel.
PUSH_DEPTH = 0.2
# Alignment tolerance in the x-z plane before starting the push.
ALIGN_TOL = 0.02
# Looser tolerance used once pushing has started, to avoid flip-flopping.
KEEP_PUSH_TOL = 0.04


def _parse_vec(value, size=None):
    """Parse a stringified float array/scalar (or a numeric value) into np.ndarray."""
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value, dtype=float).ravel()
    elif isinstance(value, (int, float)):
        arr = np.array([float(value)])
    else:
        nums = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", str(value))
        arr = np.array([float(n) for n in nums], dtype=float)
    if size is not None:
        if arr.size < size:
            arr = np.concatenate([arr, np.zeros(size - arr.size)])
        arr = arr[:size]
    return arr


def _get(obs, key, size):
    if obs is None or key not in obs:
        return None
    vec = _parse_vec(obs[key], size)
    if not np.all(np.isfinite(vec)):
        return None
    return vec


def _was_pushing(history):
    """True if the previous action was a push (target y well ahead of the hand)."""
    if not history:
        return False
    try:
        prev_obs, prev_action, _ = history[-1]
    except (TypeError, ValueError):
        return False
    hand = _get(prev_obs, "hand_pos", 3)
    if hand is None or prev_action is None or len(prev_action) < 3:
        return False
    return float(prev_action[1]) - hand[1] > 0.5 * PUSH_DEPTH


def _clip(action):
    return [float(np.clip(a, -1.0, 1.0)) for a in action]


def act(obs: dict, step: int, history: list) -> list[float]:
    hand = _get(obs, "hand_pos", 3)
    button = _get(obs, "button_pos", 3)
    gripper_cmd = 1.0  # keep the gripper closed; a closed fist presses the button

    if hand is None:
        return [0.0, 0.6, 0.2, gripper_cmd]
    if button is None:
        # No button info: hold position.
        return _clip([hand[0], hand[1], hand[2], gripper_cmd])

    target = button + BUTTON_OFFSET
    xz_err = math.hypot(hand[0] - target[0], hand[2] - target[2])

    tol = KEEP_PUSH_TOL if _was_pushing(history) else ALIGN_TOL

    if xz_err > tol:
        # Phase 1: line up in x and z, holding the current y so the hand
        # does not hit the coffee machine from the side.
        goal = [target[0], hand[1], target[2]]
    else:
        # Phase 2: push straight along +y into the button, while still
        # correcting x and z.
        goal = [target[0], target[1] + PUSH_DEPTH, target[2]]

    return _clip(goal + [gripper_cmd])
