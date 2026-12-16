import math
import re
import numpy as np

CRUISE_Z = 0.22      # carry height, clears the wall (top ~0.12 m)
APPROACH_Z = 0.12    # hover height above object before descending
XY_TOL = 0.015
Z_TOL = 0.012
CLOSE_STEPS = 2      # steps to hold the gripper closed before lifting


def _parse(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return np.array(v, dtype=float).ravel()
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(v))
    return np.array([float(n) for n in nums], dtype=float)


def _get(obs, key, default):
    if key in obs:
        arr = _parse(obs[key])
        if arr.size >= 3:
            return arr[:3]
    return np.array(default, dtype=float)


def _trailing_closed(history):
    n = 0
    for item in reversed(history):
        try:
            g = float(item[1][3])
        except Exception:
            break
        if g > 0.0:
            n += 1
        else:
            break
    return n


def _clip(target, grip):
    t = [float(np.clip(v, -1.0, 1.0)) for v in target]
    return t + [float(np.clip(grip, -1.0, 1.0))]


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos", [0.0, 0.6, 0.2])
    obj = _get(obs, "obj_pos", [0.0, 0.6, 0.02])
    goal = _get(obs, "goal_pos", [0.0, 0.9, 0.02])

    hand_obj_xy = np.linalg.norm(hand[:2] - obj[:2])
    obj_goal_xy = np.linalg.norm(obj[:2] - goal[:2])
    closed_n = _trailing_closed(history)
    lifted = obj[2] > 0.045
    in_hand = hand_obj_xy < 0.03 and abs(hand[2] - obj[2]) < 0.04

    # Object already at goal: hold position.
    if obj_goal_xy < 0.02 and abs(obj[2] - goal[2]) < 0.03:
        return _clip([goal[0], goal[1], goal[2]], 1.0)

    # Carrying phase: object grasped (or lifted) and in hand.
    if in_hand and (lifted or closed_n >= CLOSE_STEPS):
        if obj_goal_xy > 0.02:
            # Climb first so the object clears the wall, then travel.
            if obj[2] < CRUISE_Z - 0.05 and hand_obj_xy < 0.03 and \
                    np.linalg.norm(hand[:2] - goal[:2]) > 0.05:
                return _clip([hand[0], hand[1], CRUISE_Z], 1.0)
            return _clip([goal[0], goal[1], CRUISE_Z], 1.0)
        # Above the goal: descend.
        return _clip([goal[0], goal[1], goal[2]], 1.0)

    # Grasp phase: hand aligned and at object height, close the gripper.
    if hand_obj_xy < XY_TOL and abs(hand[2] - obj[2]) < Z_TOL:
        return _clip([obj[0], obj[1], obj[2]], 1.0)

    # Descend phase: aligned in xy, go down with gripper open.
    if hand_obj_xy < XY_TOL:
        return _clip([obj[0], obj[1], obj[2]], -1.0)

    # Approach phase: move above the object with gripper open.
    if hand[2] < obj[2] + 0.05 and hand_obj_xy > 0.04:
        # Too low and misaligned: rise before moving sideways.
        return _clip([hand[0], hand[1], APPROACH_Z], -1.0)
    return _clip([obj[0], obj[1], APPROACH_Z if hand_obj_xy > 0.04
                  else obj[2] + 0.03], -1.0)
