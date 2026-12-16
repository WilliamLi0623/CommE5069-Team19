import math
import re
import numpy as np

_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")

GRASP_DZ = 0.01        # hand height above cube center when grasping
HOVER_DZ = 0.08        # hover height above cube during approach
XY_TOL = 0.02          # xy alignment tolerance before descending
Z_TOL = 0.015          # z tolerance before closing gripper
CLOSE_STEPS = 2        # steps to hold still while the gripper closes
CARRY_TOL = 0.06       # max hand-cube distance while carrying


def _parse(val):
    if isinstance(val, (list, tuple, np.ndarray)):
        return np.asarray(val, dtype=float).ravel()
    nums = _FLOAT_RE.findall(str(val))
    return np.array([float(n) for n in nums], dtype=float)


def _get(obs, key, default):
    if key in obs:
        arr = _parse(obs[key])
        if arr.size >= 3:
            return arr[:3]
    return np.array(default, dtype=float)


def _trailing_close_count(history):
    """Number of most recent consecutive actions that commanded a closed gripper."""
    count = 0
    for entry in reversed(history):
        try:
            action = entry[1]
            g = float(action[3])
        except Exception:
            break
        if g > 0.0:
            count += 1
        else:
            break
    return count


def _clip(target, gripper):
    out = [float(np.clip(v, -1.0, 1.0)) for v in target[:3]]
    out.append(float(np.clip(gripper, -1.0, 1.0)))
    return out


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos", [0.0, 0.6, 0.2])
    cube = _get(obs, "cube_pos", [0.0, 0.65, 0.02])
    goal = _get(obs, "goal_pos", [0.5, cube[1], 0.01])

    grasp_pt = cube + np.array([0.0, 0.0, GRASP_DZ])
    xy_err = float(np.linalg.norm(hand[:2] - grasp_pt[:2]))
    z_err = float(abs(hand[2] - grasp_pt[2]))
    hand_cube_dist = float(np.linalg.norm(hand - grasp_pt))
    closed_for = _trailing_close_count(history)

    # Phase: carrying / sweeping toward the goal.
    if closed_for >= CLOSE_STEPS and hand_cube_dist < CARRY_TOL:
        to_goal = goal[:2] - cube[:2]
        dist = float(np.linalg.norm(to_goal))
        # Small overshoot along the push direction to counter P-controller lag.
        overshoot = 0.0 if dist < 1e-6 else min(0.03, dist) / dist
        target_xy = goal[:2] + to_goal * overshoot
        target_z = cube[2] + GRASP_DZ + 0.005
        return _clip([target_xy[0], target_xy[1], target_z], 1.0)

    # Phase: closing the gripper at the cube.
    if xy_err < XY_TOL and z_err < Z_TOL:
        if closed_for < CLOSE_STEPS:
            return _clip(grasp_pt, 1.0)
        # Closed long enough but cube slipped away slightly: re-grasp in place.
        return _clip(grasp_pt, 1.0)

    # If we were closed but lost the cube, reopen before re-approaching.
    gripper = -1.0

    # Phase: descending onto the cube once aligned in xy.
    if xy_err < XY_TOL:
        return _clip(grasp_pt, gripper)

    # Phase: approach. Travel above the cube; descend directly if already close.
    hover_z = cube[2] + HOVER_DZ
    if xy_err < 2.0 * XY_TOL + 0.02:
        target_z = max(grasp_pt[2], min(hand[2], hover_z))
    else:
        target_z = max(hover_z, min(hand[2], cube[2] + 0.15))
    return _clip([grasp_pt[0], grasp_pt[1], target_z], gripper)
