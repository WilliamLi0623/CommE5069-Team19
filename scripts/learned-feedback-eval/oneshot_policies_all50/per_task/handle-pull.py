import math
import re
import numpy as np

# Strategy (handle-pull-v2): the handle starts low and must be pulled upward.
#   1. Move above the handle with the gripper open.
#   2. Descend to the handle height.
#   3. Close the gripper and hold for a few steps to get a firm grip.
#   4. Lift straight up while keeping the gripper closed.

Y_OFFSET = -0.01        # grasp slightly in front of the handle centre
HOVER_DZ = 0.08         # hover height above the handle before descending
XY_TOL = 0.015
Z_TOL = 0.012
CLOSE_STEPS = 3         # steps spent closing before lifting
LIFT_DZ = 0.20          # how far above the grasp height to pull


def _parse(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return np.asarray(v, dtype=float).ravel()
    if isinstance(v, (int, float)):
        return np.array([float(v)])
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(v))
    return np.array([float(n) for n in nums], dtype=float)


def _get(obs, key, default):
    try:
        arr = _parse(obs[key])
        if arr.size >= 3:
            return arr[:3]
    except Exception:
        pass
    return np.asarray(default, dtype=float)


def _clip(a):
    return [float(np.clip(x, -1.0, 1.0)) for x in a]


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos", [0.0, 0.6, 0.2])
    handle = _get(obs, "handle_pos", hand)

    # Use the initial handle position as the fixed grasp reference.
    # The handle only moves in z when pulled, so x and y stay constant.
    if history:
        h0 = _get(history[0][0], "handle_pos", handle)
    else:
        h0 = handle
    grasp = np.array([h0[0], h0[1] + Y_OFFSET, h0[2]])

    # Count the consecutive closed-gripper steps at the end of the history.
    closed = 0
    for entry in reversed(history):
        try:
            g = float(entry[1][3])
        except Exception:
            break
        if g > 0.0:
            closed += 1
        else:
            break

    xy_err = np.linalg.norm(hand[:2] - grasp[:2])
    z_err = abs(hand[2] - grasp[2])

    # Phase 4: grip is established, so pull the handle upward.
    if closed >= CLOSE_STEPS:
        target = np.array([grasp[0], grasp[1], grasp[2] + LIFT_DZ])
        return _clip([target[0], target[1], target[2], 1.0])

    # Phase 3: at the handle, close the gripper and hold position.
    if closed > 0 or (xy_err < XY_TOL and z_err < Z_TOL):
        return _clip([grasp[0], grasp[1], grasp[2], 1.0])

    # Phase 1: line up above the handle if not aligned in xy.
    if xy_err > XY_TOL:
        hover_z = max(grasp[2] + HOVER_DZ, min(hand[2], grasp[2] + 0.15))
        # If already close in xy, descend at the same time to save steps.
        if xy_err < 3 * XY_TOL:
            hover_z = grasp[2] + 0.5 * HOVER_DZ
        return _clip([grasp[0], grasp[1], hover_z, -1.0])

    # Phase 2: aligned in xy, so descend to the grasp height with the gripper open.
    return _clip([grasp[0], grasp[1], grasp[2], -1.0])
