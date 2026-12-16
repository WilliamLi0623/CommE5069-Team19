import math
import re
import numpy as np

# Phase thresholds (meters)
XY_ALIGN = 0.02      # xy alignment needed before descending
Z_ALIGN = 0.02       # z alignment needed before closing gripper
HOLD_DIST = 0.05     # hand-cube distance considered "cube in hand"
HOVER = 0.08         # approach height above the cube
GRASP_STEPS = 2      # steps of closing before carrying
GRIP_CLOSE = 0.8
GRIP_OPEN = -1.0

_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _vec(s):
    """Parse a stringified array like '[0.006 0.6   0.194]' into a numpy array."""
    if isinstance(s, (list, tuple, np.ndarray)):
        return np.asarray(s, dtype=float)
    vals = [float(v) for v in _NUM.findall(str(s))]
    return np.asarray(vals, dtype=float)


def _get(obs, key, default):
    try:
        v = _vec(obs[key])
        if v.size >= 3:
            return v[:3]
    except Exception:
        pass
    return np.asarray(default, dtype=float)


def _closed_streak(history):
    """Count consecutive most-recent actions that closed the gripper."""
    n = 0
    for item in reversed(history or []):
        try:
            g = float(item[1][3])
        except Exception:
            break
        if g > 0.3:
            n += 1
        else:
            break
    return n


def _clip(target, grip):
    out = [float(np.clip(v, -1.0, 1.0)) for v in target[:3]]
    out.append(float(np.clip(grip, -1.0, 1.0)))
    return out


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos", [0.0, 0.6, 0.2])
    cube = _get(obs, "cube_pos", [0.0, 0.6, 0.02])
    goal = _get(obs, "goal_pos", [0.0, 0.84, 0.02])

    grasp_pt = cube + np.array([-0.005, 0.0, 0.0])
    xy_err = np.linalg.norm(hand[:2] - grasp_pt[:2])
    z_err = abs(hand[2] - grasp_pt[2])
    dist = np.linalg.norm(hand - cube)
    streak = _closed_streak(history)

    # Phase 3: cube held after enough closing steps -> carry it to the goal.
    if streak >= GRASP_STEPS and dist < HOLD_DIST:
        carry_xy_err = np.linalg.norm(cube[:2] - goal[:2])
        target = goal.copy()
        # Stay slightly above the goal height while still far, then drop in.
        if carry_xy_err > 0.05:
            target[2] = max(goal[2], cube[2]) + 0.01
        return _clip(target, GRIP_CLOSE)

    # Phase 2b: aligned at the cube -> close the gripper in place.
    if xy_err <= XY_ALIGN and z_err <= Z_ALIGN:
        return _clip(grasp_pt, GRIP_CLOSE)

    # Phase 2a: xy aligned -> descend onto the cube with gripper open.
    if xy_err <= XY_ALIGN:
        return _clip(grasp_pt, GRIP_OPEN)

    # Phase 1: move above the cube. If already low and close, slide in at
    # the hover height to avoid knocking the cube away.
    target = grasp_pt.copy()
    target[2] = max(grasp_pt[2] + HOVER, min(hand[2], grasp_pt[2] + 0.15))
    if xy_err < 0.04:
        # Nearly aligned: begin descending while finishing alignment.
        target[2] = grasp_pt[2] + 0.5 * HOVER
    return _clip(target, GRIP_OPEN)
