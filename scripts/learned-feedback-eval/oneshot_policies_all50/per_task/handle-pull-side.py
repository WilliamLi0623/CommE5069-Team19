import math
import re
import numpy as np

# Policy for llf-metaworld-handle-pull-side-v2.
# Approach the handle from above, descend with the gripper open,
# close on the handle, then pull it upward.

APPROACH_HEIGHT = 0.10   # hover height above the handle during approach
XY_TOL = 0.03            # xy alignment tolerance before descending
XY_DESCEND_TOL = 0.06    # allow partial descent once roughly aligned
Z_TOL = 0.025            # z tolerance before closing the gripper
GRIP_SETTLE_STEPS = 2    # closed-gripper steps before lifting
LIFT_OFFSET = 0.25       # pull target above the current handle position
LOST_TOL = 0.07          # distance at which the grasp is treated as lost


def _parse_vec(s):
    if isinstance(s, (list, tuple, np.ndarray)):
        return np.asarray(s, dtype=float).ravel()
    nums = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", str(s))
    return np.array([float(n) for n in nums], dtype=float)


def _get(obs, key, default):
    if key in obs:
        v = _parse_vec(obs[key])
        if v.size >= 3:
            return v[:3]
    return np.array(default, dtype=float)


def _closed_streak(history):
    """Count consecutive most-recent steps where the gripper was commanded closed."""
    n = 0
    for entry in reversed(history):
        try:
            action = entry[1]
            if float(action[3]) > 0.5:
                n += 1
            else:
                break
        except Exception:
            break
    return n


def _clip(v):
    return [float(max(-1.0, min(1.0, x))) for x in v]


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos", [0.0, 0.6, 0.2])
    handle = _get(obs, "handle_pos", [0.0, 0.7, 0.05])

    xy_err = float(np.linalg.norm(hand[:2] - handle[:2]))
    z_err = abs(float(hand[2] - handle[2]))
    dist = float(np.linalg.norm(hand - handle))

    streak = _closed_streak(history)
    gripping = streak > 0 and dist < LOST_TOL

    # Already holding the handle: settle the grip, then pull up.
    if gripping:
        if streak < GRIP_SETTLE_STEPS:
            target = handle.copy()
        else:
            target = handle + np.array([0.0, 0.0, LIFT_OFFSET])
        return _clip([target[0], target[1], target[2], 1.0])

    # Phase 1: move above the handle, keeping clearance.
    if xy_err > XY_TOL:
        hover_z = handle[2] + APPROACH_HEIGHT
        if xy_err < XY_DESCEND_TOL:
            # Roughly aligned: start descending while finishing alignment.
            hover_z = handle[2] + 0.5 * APPROACH_HEIGHT
        else:
            # Avoid dipping toward the table while travelling.
            hover_z = max(hover_z, min(hand[2], handle[2] + 0.2))
        return _clip([handle[0], handle[1], hover_z, -1.0])

    # Phase 2: descend onto the handle with the gripper open.
    if z_err > Z_TOL:
        return _clip([handle[0], handle[1], handle[2], -1.0])

    # Phase 3: aligned at the handle, so close the gripper.
    return _clip([handle[0], handle[1], handle[2], 1.0])
