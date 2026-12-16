import math
import re
import numpy as np


def _vec(s):
    """Parse a stringified float array or scalar into a numpy array."""
    vals = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(s))
    return np.array([float(v) for v in vals], dtype=float)


def _parse(obs):
    hand = _vec(obs["hand_pos"])[:3]
    grip = float(_vec(obs["gripper"])[0])
    puck = _vec(obs["puck_pos"])[:3]
    goal = _vec(obs["goal_pos"])[:3]
    return hand, grip, puck, goal


def _trailing_close_steps(history):
    """Count consecutive most-recent steps where the gripper was commanded closed."""
    n = 0
    for entry in reversed(history):
        action = entry[1]
        if action is not None and len(action) >= 4 and action[3] > 0.0:
            n += 1
        else:
            break
    return n


def _clip(a):
    return [float(np.clip(v, -1.0, 1.0)) for v in a]


def act(obs: dict, step: int, history: list) -> list:
    hand, grip, puck, goal = _parse(obs)

    xy_err = float(np.linalg.norm(hand[:2] - puck[:2]))
    z_err = float(hand[2] - puck[2])
    closed_for = _trailing_close_steps(history)

    # Height of the puck at rest (estimated from the first observation).
    if history:
        rest_z = _parse(history[0][0])[2][2]
    else:
        rest_z = puck[2]
    lifted = puck[2] > rest_z + 0.02
    near_hand = xy_err < 0.03 and z_err < 0.05

    # Phase 4: puck is out of the hole and held, so carry it to the goal.
    if lifted and near_hand:
        offset = hand - puck
        target = goal + offset
        target[2] = max(target[2], hand[2] - 0.05)  # avoid dipping back down
        return _clip([*target, 1.0])

    # Phase 3: grasp established, so lift straight up out of the hole.
    if closed_for >= 2 and near_hand:
        target = np.array([puck[0], puck[1], max(goal[2], puck[2] + 0.15)])
        return _clip([*target, 1.0])

    # Recovery: gripper closed but puck not following, so reopen and retry.
    if closed_for > 0 and not near_hand:
        target = np.array([puck[0], puck[1], max(hand[2], puck[2] + 0.08)])
        return _clip([*target, -1.0])

    # Phase 2b: hand down at the puck, so close the gripper.
    if xy_err < 0.015 and z_err < 0.025:
        target = np.array([puck[0], puck[1], puck[2] - 0.005])
        return _clip([*target, 1.0])

    # Phase 2a: aligned above the puck, so descend into the hole with the gripper open.
    if xy_err < 0.02:
        target = np.array([puck[0], puck[1], puck[2] - 0.01])
        return _clip([*target, -1.0])

    # Phase 1: move above the puck at a safe height with the gripper open.
    safe_z = max(puck[2] + 0.10, 0.12)
    target = np.array([puck[0], puck[1], safe_z])
    if xy_err < 0.05:
        target[2] = puck[2] + 0.06  # start descending once nearly aligned
    return _clip([*target, -1.0])
