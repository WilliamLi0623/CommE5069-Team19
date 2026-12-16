import math
import re
import numpy as np

LIFT_Z = 0.10        # carry height for the hand
HOVER_DZ = 0.08      # hover height above the object before descending
GRASP_DZ = 0.0       # hand z offset relative to object when grasping
XY_TOL = 0.02        # xy alignment tolerance for grasp
GOAL_XY_TOL = 0.03   # xy tolerance before descending into the hole
CLOSE_STEPS = 2      # steps to hold the gripper closed before lifting
OPEN, CLOSE = -1.0, 0.8


def _vec(s):
    vals = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(s))
    return np.array([float(v) for v in vals], dtype=float)


def _parse(obs):
    hand = _vec(obs.get("hand_pos", "[0 0.6 0.2]"))[:3]
    obj = _vec(obs.get("obj_pos", "[0 0.6 0.05]"))[:3]
    goal = _vec(obs.get("goal_pos", "[0 0.8 -0.02]"))[:3]
    return hand, obj, goal


def _near_obj(hand, obj):
    return (np.linalg.norm(hand[:2] - obj[:2]) < 0.03
            and abs(hand[2] - (obj[2] + GRASP_DZ)) < 0.04)


def _closed_count(history):
    """Consecutive most-recent steps with gripper closed while near the object."""
    n = 0
    for past_obs, past_act, _ in reversed(history):
        try:
            h, o, _ = _parse(past_obs)
        except Exception:
            break
        if past_act is not None and len(past_act) >= 4 and past_act[3] > 0 \
                and _near_obj(h, o):
            n += 1
        else:
            break
    return n


def _clip(target, grip):
    x, y, z = (float(np.clip(v, -1.0, 1.0)) for v in target)
    return [x, y, z, float(np.clip(grip, -1.0, 1.0))]


def act(obs: dict, step: int, history: list) -> list:
    hand, obj, goal = _parse(obs)
    xy_obj = np.linalg.norm(hand[:2] - obj[:2])
    xy_goal_obj = np.linalg.norm(obj[:2] - goal[:2])

    init_obj_z = obj[2]
    if history:
        try:
            init_obj_z = _parse(history[0][0])[1][2]
        except Exception:
            pass

    closed = _closed_count(history)
    near = _near_obj(hand, obj)
    lifted = obj[2] > init_obj_z + 0.015 and xy_obj < 0.04
    holding = (closed >= CLOSE_STEPS and near) or lifted

    if holding:
        # Carry the object to the hole, then push it down into the goal.
        if xy_goal_obj > GOAL_XY_TOL:
            # Offset hand target so the object (not the hand) lands on goal xy.
            off = hand[:2] - obj[:2]
            tgt_xy = goal[:2] + off
            z = max(LIFT_Z, hand[2]) if hand[2] < LIFT_Z - 0.02 and \
                np.linalg.norm(hand[:2] - tgt_xy) > 0.08 else LIFT_Z
            return _clip([tgt_xy[0], tgt_xy[1], z], CLOSE)
        off = hand - obj
        tgt = goal + np.array([off[0], off[1], off[2]])
        return _clip(tgt, CLOSE)

    if near:
        # Aligned at grasp height: close and hold position.
        return _clip([obj[0], obj[1], obj[2] + GRASP_DZ], CLOSE)

    if xy_obj > XY_TOL:
        # Move above the object; descend early when roughly aligned.
        z = obj[2] + (HOVER_DZ if xy_obj > 0.05 else 0.03)
        if hand[2] < obj[2] + 0.03 and xy_obj > 0.04:
            z = obj[2] + HOVER_DZ  # avoid knocking the object
        return _clip([obj[0], obj[1], z], OPEN)

    # Aligned in xy: descend to grasp height with gripper open.
    return _clip([obj[0], obj[1], obj[2] + GRASP_DZ], OPEN)
