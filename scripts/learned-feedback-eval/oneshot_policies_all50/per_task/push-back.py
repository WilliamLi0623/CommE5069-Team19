import math
import re
import numpy as np

# Tunable constants
XY_ALIGN_TOL = 0.02      # xy distance at which the hand counts as aligned over the puck
Z_LOW_TOL = 0.025        # z distance at which the hand counts as low enough to grasp
HOVER_HEIGHT = 0.10      # approach height above the puck
GRASP_STEPS = 3          # number of steps to close the gripper before dragging
CARRY_LIFT = 0.01        # small lift while dragging to reduce friction
GOAL_TOL = 0.015         # puck-to-goal xy distance at which we hold position
OPEN, CLOSE = -1.0, 1.0

_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _parse(val):
    """Convert a stringified array/scalar (or list) into a numpy float array."""
    if isinstance(val, (list, tuple, np.ndarray)):
        return np.asarray(val, dtype=float)
    nums = _FLOAT_RE.findall(str(val))
    return np.array([float(n) for n in nums], dtype=float)


def _get(obs, key, default):
    try:
        arr = _parse(obs[key])
        if arr.size >= 3 and np.all(np.isfinite(arr[:3])):
            return arr[:3]
    except Exception:
        pass
    return np.asarray(default, dtype=float)


def _clip(action):
    return [float(np.clip(a, -1.0, 1.0)) for a in action]


def _grasp_count(history):
    """Count consecutive most-recent steps where the hand was low over the puck
    and the gripper was commanded closed."""
    count = 0
    for past_obs, past_act, _ in reversed(history):
        try:
            h = _get(past_obs, "hand_pos", [0, 0.6, 0.2])
            p = _get(past_obs, "puck_pos", [0, 0.8, 0.02])
            closed = float(past_act[3]) > 0.0
        except Exception:
            break
        aligned = np.linalg.norm(h[:2] - p[:2]) < XY_ALIGN_TOL * 1.5
        low = abs(h[2] - p[2]) < Z_LOW_TOL * 1.5
        if closed and aligned and low:
            count += 1
        else:
            break
    return count


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos", [0.0, 0.6, 0.2])
    puck = _get(obs, "puck_pos", [0.0, 0.8, 0.02])
    goal = _get(obs, "goal_pos", [0.0, 0.6, 0.02])

    xy_err = np.linalg.norm(hand[:2] - puck[:2])
    z_err = hand[2] - puck[2]
    puck_goal_dist = np.linalg.norm(puck[:2] - goal[:2])
    grasped_steps = _grasp_count(history)

    # Puck already at goal: hold still, keep the grip if we had it.
    if puck_goal_dist < GOAL_TOL:
        grip = CLOSE if grasped_steps > 0 else OPEN
        return _clip([hand[0], hand[1], hand[2], grip])

    # Holding the puck after a few closing steps: drag it to the goal.
    if grasped_steps >= GRASP_STEPS and xy_err < XY_ALIGN_TOL * 2.0:
        delta = goal[:2] - puck[:2]
        # Aim slightly past the goal to counter P-controller lag; cap overshoot.
        overshoot = min(0.02, np.linalg.norm(delta)) * (
            delta / (np.linalg.norm(delta) + 1e-8))
        target_xy = goal[:2] + 0.5 * overshoot
        target = [target_xy[0], target_xy[1], puck[2] + CARRY_LIFT, CLOSE]
        return _clip(target)

    # Aligned and low: close the gripper and stay at the puck.
    if xy_err < XY_ALIGN_TOL and abs(z_err) < Z_LOW_TOL:
        return _clip([puck[0], puck[1], puck[2], CLOSE])

    # Aligned in xy but still high: descend onto the puck with the gripper open.
    if xy_err < XY_ALIGN_TOL:
        return _clip([puck[0], puck[1], puck[2], OPEN])

    # Not aligned: move over the puck at hover height. When the hand is still
    # low near the puck, rise first so it does not knock the puck.
    hover_z = puck[2] + HOVER_HEIGHT
    if hand[2] < puck[2] + 0.05 and xy_err < 0.08:
        return _clip([hand[0], hand[1], hover_z, OPEN])
    return _clip([puck[0], puck[1], hover_z, OPEN])
