import math
import re
import numpy as np

# Grasp offset relative to the reported hammer position (handle grasp point).
GRASP_OFFSET = np.array([-0.04, 0.0, -0.01])
# Hand target that places the hammer head against the nail.
GOAL_POS = np.array([0.24, 0.71, 0.11]) + np.array([-0.19, 0.0, 0.05])

XY_TOL = 0.04         # xy alignment needed before descending
Z_TOL = 0.05          # z alignment needed before grasping
LIFT_Z_TOL = 0.025    # z alignment needed before swinging to the goal
LIFTED_Z = 0.03       # hammer z above this means it is off the table
CLOSE_STEPS = 2       # steps to hold the gripper closed before lifting


def _parse_vec(s, n=None):
    if isinstance(s, (list, tuple, np.ndarray)):
        arr = np.array(s, dtype=float).flatten()
    else:
        nums = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", str(s))
        arr = np.array([float(v) for v in nums], dtype=float)
    if n is not None:
        if arr.size < n:
            arr = np.concatenate([arr, np.zeros(n - arr.size)])
        arr = arr[:n]
    return arr


def _get(obs, key, n):
    if key in obs:
        return _parse_vec(obs[key], n)
    return np.zeros(n)


def _trailing_close_steps(history):
    count = 0
    for entry in reversed(history):
        try:
            action = entry[1]
            if float(action[3]) > 0.0:
                count += 1
            else:
                break
        except (IndexError, TypeError, ValueError):
            break
    return count


def _clip(target, grip):
    out = [float(np.clip(v, -1.0, 1.0)) for v in target[:3]]
    out.append(float(np.clip(grip, -1.0, 1.0)))
    for i, v in enumerate(out):
        if not math.isfinite(v):
            out[i] = 0.0
    return out


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos", 3)
    hammer = _get(obs, "hammer_pos", 3)
    grasp = hammer + GRASP_OFFSET

    xy_err = np.linalg.norm(hand[:2] - grasp[:2])
    z_err = abs(hand[2] - grasp[2])
    lifted = hammer[2] > LIFTED_Z
    closed_steps = _trailing_close_steps(history)

    # Phase A: hammer still on the table -> approach and grasp.
    if not lifted:
        if xy_err > XY_TOL:
            # Hover above the grasp point with the gripper open.
            target = grasp + np.array([0.0, 0.0, 0.1])
            # If the hand is low and far away, rise first to avoid knocking the hammer.
            if hand[2] < grasp[2] + 0.06 and xy_err > 2 * XY_TOL:
                target = np.array([hand[0], hand[1], grasp[2] + 0.1])
            return _clip(target, -1.0)
        if z_err > Z_TOL:
            # Descend onto the handle with the gripper open.
            target = grasp + np.array([0.0, 0.0, 0.03])
            return _clip(target, -1.0)
        # Close on the handle and hold briefly before lifting.
        if closed_steps < CLOSE_STEPS:
            target = grasp + np.array([0.0, 0.0, 0.03])
            return _clip(target, 1.0)
        target = np.array([hand[0], hand[1], GOAL_POS[2]])
        return _clip(target, 1.0)

    # Phase B: hammer in hand -> rise to the goal height, then swing into the nail.
    if abs(hand[2] - GOAL_POS[2]) > LIFT_Z_TOL:
        target = np.array([hand[0], hand[1], GOAL_POS[2]])
    else:
        target = GOAL_POS.copy()
    return _clip(target, 1.0)
