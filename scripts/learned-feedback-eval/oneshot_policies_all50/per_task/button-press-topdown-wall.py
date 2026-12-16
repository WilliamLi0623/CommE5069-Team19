import math
import re
import numpy as np


def _parse_vec(s):
    """Parse a stringified numpy array or scalar into a float numpy array."""
    if isinstance(s, (list, tuple, np.ndarray)):
        return np.asarray(s, dtype=float).ravel()
    if isinstance(s, (int, float)):
        return np.array([float(s)])
    nums = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", str(s))
    return np.array([float(n) for n in nums], dtype=float)


def _get(obs, key, default):
    try:
        v = _parse_vec(obs[key])
        if v.size >= len(default):
            return v[: len(default)]
    except Exception:
        pass
    return np.asarray(default, dtype=float)


# Offsets follow the reference scripted policy for this task:
# the effective press point sits slightly in front (-y) of the reported button position.
Y_OFFSET = -0.06
HOVER_DZ = 0.10        # hover height above the button before descending
XY_TOL = 0.04          # xy alignment tolerance before descending
PRESS_DEPTH = 0.04     # push target below the button surface to depress it

# Workspace safety clamps (approximate Sawyer reach in Meta-World).
LOW = np.array([-0.5, 0.35, 0.05])
HIGH = np.array([0.5, 1.0, 0.45])


def _remember_button(obs, history):
    """Use the initial button position to avoid chasing it as it gets depressed."""
    if history:
        first_obs = history[0][0]
        b0 = _get(first_obs, "button_pos", [0.0, 0.85, 0.3])
    else:
        b0 = _get(obs, "button_pos", [0.0, 0.85, 0.3])
    b_now = _get(obs, "button_pos", b0)
    # xy from the current reading (fixed object), z from the initial reading.
    return np.array([b_now[0], b_now[1], b0[2]])


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos", [0.0, 0.4, 0.2])
    button = _remember_button(obs, history)

    target_btn = button + np.array([0.0, Y_OFFSET, 0.0])
    hover = target_btn + np.array([0.0, 0.0, HOVER_DZ])

    xy_err = np.linalg.norm(hand[:2] - target_btn[:2])

    if xy_err > XY_TOL:
        # Phase 1: climb to hover height first if we are below it, then move over the button.
        if hand[2] < hover[2] - 0.03 and xy_err > 0.15:
            # Rise while making partial lateral progress to clear the wall.
            frac = 0.3
            xy = hand[:2] + frac * (hover[:2] - hand[:2])
            target = np.array([xy[0], xy[1], hover[2]])
        else:
            target = hover
    else:
        # Phase 2: aligned, so press straight down through the button surface.
        target = target_btn - np.array([0.0, 0.0, PRESS_DEPTH])

    target = np.clip(target, LOW, HIGH)
    gripper = 1.0  # keep the gripper closed so the fingers form a solid pusher

    out = [float(target[0]), float(target[1]), float(target[2]), gripper]
    return [float(max(-1.0, min(1.0, v))) if i == 3 else v for i, v in enumerate(out)]
