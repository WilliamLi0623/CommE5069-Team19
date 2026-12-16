import math
import re
import numpy as np

SAFE_Z = 0.30          # height that clears the wall
WALL_Y_MIN = 0.58      # y-range where the wall can obstruct the arm
WALL_Y_MAX = 0.82
XY_TOL = 0.015
Z_TOL = 0.015
CLOSE_STEPS = 2        # steps to hold the gripper closed before lifting


def _vec(s):
    if isinstance(s, (list, tuple, np.ndarray)):
        return np.asarray(s, dtype=float)
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(s))
    return np.array([float(n) for n in nums], dtype=float)


def _parse(obs):
    hand = _vec(obs.get("hand_pos", "[0 0.6 0.2]"))[:3]
    puck = _vec(obs.get("puck_pos", "[0 0.6 0.02]"))[:3]
    goal = _vec(obs.get("goal_pos", "[0 0.85 0.08]"))[:3]
    return hand, puck, goal


def _trailing_closes(history):
    n = 0
    for entry in reversed(history):
        try:
            g = float(entry[1][3])
        except Exception:
            break
        if g > 0.0:
            n += 1
        else:
            break
    return n


def _out(target, grip):
    t = np.clip(np.asarray(target, dtype=float), -1.0, 1.0)
    return [float(t[0]), float(t[1]), float(t[2]), float(np.clip(grip, -1.0, 1.0))]


def act(obs: dict, step: int, history: list) -> list:
    hand, puck, goal = _parse(obs)
    d_xy = float(np.linalg.norm(hand[:2] - puck[:2]))
    d_3d = float(np.linalg.norm(hand - puck))
    closes = _trailing_closes(history)

    carrying = puck[2] > 0.04 and d_3d < 0.06 and closes > 0

    if carrying:
        offset = hand - puck  # keep the puck, not the hand, on the goal
        in_wall_zone = WALL_Y_MIN <= hand[1] <= WALL_Y_MAX
        goal_xy_err = float(np.linalg.norm(puck[:2] - goal[:2]))

        # 1) Rise vertically until above the wall.
        if in_wall_zone and hand[2] < SAFE_Z - 0.04 and goal_xy_err > 0.03:
            return _out([hand[0], hand[1], SAFE_Z + 0.02], 1.0)
        # 2) Translate over the wall at safe height.
        if goal_xy_err > 0.02:
            z = max(hand[2], SAFE_Z) if in_wall_zone else max(hand[2], goal[2] + offset[2])
            return _out([goal[0] + offset[0], goal[1] + offset[1], z], 1.0)
        # 3) Settle onto the goal.
        return _out(goal + offset, 1.0)

    # Approach: move above the puck with the gripper open.
    if d_xy > XY_TOL:
        z = max(puck[2] + 0.10, min(hand[2], SAFE_Z))
        if d_xy < 0.04:
            z = puck[2] + 0.05
        return _out([puck[0], puck[1], z], -1.0)

    # Descend onto the puck with the gripper open.
    if hand[2] - puck[2] > Z_TOL and closes == 0:
        return _out([puck[0], puck[1], max(puck[2] - 0.005, 0.0)], -1.0)

    # Close the gripper, then lift once the grasp has had time to set.
    if closes < CLOSE_STEPS:
        return _out([puck[0], puck[1], max(puck[2] - 0.005, 0.0)], 1.0)

    lift_z = SAFE_Z + 0.02 if WALL_Y_MIN <= hand[1] <= WALL_Y_MAX else goal[2] + 0.05
    return _out([hand[0], hand[1], lift_z], 1.0)
