import math
import re
import numpy as np


def _parse_vec(val, n=None):
    """Parse a stringified float array/scalar like '[0.006 0.4   0.195]'."""
    if isinstance(val, (list, tuple, np.ndarray)):
        arr = np.asarray(val, dtype=float).ravel()
    else:
        nums = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", str(val))
        arr = np.array([float(x) for x in nums], dtype=float)
    if n is not None:
        if arr.size < n:
            arr = np.concatenate([arr, np.zeros(n - arr.size)])
        arr = arr[:n]
    return arr


def _get(obs, key, n, history):
    """Read a vector from obs, falling back to the most recent valid history entry."""
    if key in obs:
        v = _parse_vec(obs[key], n)
        if v.size == n and np.all(np.isfinite(v)):
            return v
    for past_obs, _, _ in reversed(history or []):
        if key in past_obs:
            v = _parse_vec(past_obs[key], n)
            if v.size == n and np.all(np.isfinite(v)):
                return v
    return None


# Tunable parameters
HOVER_HEIGHT = 0.10   # height above button top used while aligning in xy
PRESS_DEPTH = 0.06    # how far below the button top to aim when pressing
XY_TOL = 0.02         # xy alignment tolerance before descending
SAFE_Y_GAP = 0.12     # keep this far in y from the button while still low
LOW_MARGIN = 0.03     # "low" means hand z below button z + this margin


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos", 3, history)
    button = _get(obs, "button_pos", 3, history)

    if hand is None:
        hand = np.array([0.0, 0.6, 0.2])
    if button is None:
        # No button information: hold position with the gripper closed.
        return [float(np.clip(c, -1.0, 1.0)) for c in hand] + [1.0]

    xy_err = math.hypot(hand[0] - button[0], hand[1] - button[1])
    hover = button + np.array([0.0, 0.0, HOVER_HEIGHT])

    if xy_err > XY_TOL:
        # Phase 1: rise above the button and align in xy.
        target = hover.copy()
        if hand[2] < button[2] + LOW_MARGIN:
            # Still below the button top: rise first and hold back in y
            # so the hand cannot sweep into the button housing.
            if abs(button[1] - hand[1]) > SAFE_Y_GAP:
                target[1] = button[1] - math.copysign(SAFE_Y_GAP, button[1] - hand[1])
            else:
                target[1] = hand[1]
                target[0] = hand[0]
    else:
        # Phase 2: aligned, so press straight down on the button.
        target = button - np.array([0.0, 0.0, PRESS_DEPTH])

    # A closed gripper gives a compact fingertip for pressing.
    gripper = 1.0

    out = [float(np.clip(c, -1.0, 1.0)) for c in target]
    out.append(float(np.clip(gripper, -1.0, 1.0)))
    return out
