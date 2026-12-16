import math
import re
import numpy as np

# Offset from the reported lock position to the point where the closed
# gripper should press down on the lock lever (slightly toward the robot and -x).
PRESS_OFFSET = np.array([-0.02, -0.02, 0.0])
HOVER_HEIGHT = 0.08     # clearance above the lock while aligning in xy
PRESS_DEPTH = 0.10      # how far below the lock to aim while pressing
XY_TOL = 0.02           # xy alignment tolerance before descending
XY_KEEP_TOL = 0.04      # looser tolerance once pressing has begun

_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _parse(value):
    """Parse a stringified float array/scalar into a numpy array."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return np.asarray(value, dtype=float).ravel()
    if isinstance(value, (int, float)):
        return np.array([float(value)])
    nums = _NUM_RE.findall(str(value))
    return np.array([float(n) for n in nums], dtype=float)


def _get_vec(obs, key, default):
    try:
        v = _parse(obs[key])
        if v.size >= 3:
            return v[:3]
    except (KeyError, ValueError, TypeError):
        pass
    return np.asarray(default, dtype=float)


def _clip(vals):
    return [float(min(1.0, max(-1.0, v))) for v in vals]


def _was_pressing(history, lock_target_xy):
    """Return True if the hand was already xy-aligned and low in the last step."""
    if not history:
        return False
    prev_obs = history[-1][0]
    hand = _get_vec(prev_obs, "hand_pos", [0.0, 0.6, 0.2])
    lock = _get_vec(prev_obs, "lock_pos", [0.0, 0.7, 0.2]) + PRESS_OFFSET
    close_xy = np.linalg.norm(hand[:2] - lock[:2]) < XY_KEEP_TOL
    low = hand[2] < lock[2] + HOVER_HEIGHT * 0.6
    return bool(close_xy and low)


def act(obs: dict, step: int, history: list) -> list:
    hand = _get_vec(obs, "hand_pos", [0.0, 0.6, 0.2])
    lock = _get_vec(obs, "lock_pos", [0.0, 0.7, 0.2])

    # Use the initial lock height as a stable reference for the hover height,
    # because the lock moves downward as it rotates when pressed.
    if history:
        lock0 = _get_vec(history[0][0], "lock_pos", lock)
    else:
        lock0 = lock

    target = lock + PRESS_OFFSET
    xy_err = np.linalg.norm(hand[:2] - target[:2])
    hover_z = lock0[2] + HOVER_HEIGHT

    pressing = _was_pressing(history, target)
    gripper = 1.0  # keep the gripper closed so the fingers act as a pusher

    if xy_err > XY_TOL and not (pressing and xy_err < XY_KEEP_TOL):
        if hand[2] < hover_z - 0.03 and xy_err > 0.05:
            # Hand is below the lock and far away in xy: rise first, while
            # moving partway toward the lock to avoid hitting it from the side.
            mid_xy = hand[:2] + 0.3 * (target[:2] - hand[:2])
            goal = np.array([mid_xy[0], mid_xy[1], hover_z + 0.02])
        else:
            # Align above the lock lever.
            goal = np.array([target[0], target[1], hover_z])
    else:
        # Aligned: push the lever down. Aim below the current lock position so
        # the P-controller keeps pressing as the lever rotates.
        goal = np.array([target[0], target[1], lock[2] - PRESS_DEPTH])

    return _clip([goal[0], goal[1], goal[2], gripper])
