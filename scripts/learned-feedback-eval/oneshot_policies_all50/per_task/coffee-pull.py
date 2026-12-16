import math
import re
import numpy as np


def _vec(s):
    """Parse a stringified float array or scalar into a numpy array."""
    vals = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", str(s))
    return np.array([float(v) for v in vals], dtype=float)


def _parse(obs):
    return {k: _vec(v) for k, v in obs.items()}


def _trailing_closes(history):
    """Number of consecutive most-recent steps where the gripper was commanded closed."""
    n = 0
    for entry in reversed(history):
        try:
            a = entry[1]
            if float(a[3]) > 0.0:
                n += 1
            else:
                break
        except Exception:
            break
    return n


def _clip(v):
    return [float(np.clip(x, -1.0, 1.0)) for x in v]


GRASP_OFFSET = np.array([-0.005, 0.0, 0.05])  # hand pose relative to mug for a grasp
HOVER_DZ = 0.10                               # approach height above grasp pose
XY_TOL_DESCEND = 0.03                         # xy error allowed before descending
XY_TOL_GRASP = 0.02
Z_TOL_GRASP = 0.015
CLOSE_STEPS = 2                               # steps to hold closed before carrying
CARRY_HAND_Z = 0.07                           # hand height while dragging mug to target
GRIP_CLOSED = 0.8
GRIP_OPEN = -1.0


def act(obs: dict, step: int, history: list) -> list[float]:
    o = _parse(obs)
    hand = o.get("hand_pos", np.zeros(3))[:3]
    mug = o.get("mug_pos", np.zeros(3))[:3]
    target = o.get("target_pos", mug)[:3]

    grasp = mug + GRASP_OFFSET
    xy_err = float(np.linalg.norm(hand[:2] - grasp[:2]))
    z_err = abs(float(hand[2] - grasp[2]))
    closes = _trailing_closes(history)

    # Carry phase: gripper has been closed for a few steps and mug is still with the hand.
    if closes >= CLOSE_STEPS and xy_err < 0.05 and z_err < 0.06:
        to_target = float(np.linalg.norm(mug[:2] - target[:2]))
        goal = np.array([target[0] + GRASP_OFFSET[0], target[1], CARRY_HAND_Z])
        # Overshoot slightly in the pull direction to counter P-controller lag.
        if to_target > 0.02:
            d = (target[:2] - mug[:2]) / max(to_target, 1e-6)
            goal[:2] += d * min(0.03, to_target)
        return _clip([goal[0], goal[1], goal[2], GRIP_CLOSED])

    # Grasping: in position (or already started closing while close enough).
    if (xy_err < XY_TOL_GRASP and z_err < Z_TOL_GRASP) or (
        closes > 0 and xy_err < 0.04 and z_err < 0.04
    ):
        return _clip([grasp[0], grasp[1], grasp[2], GRIP_CLOSED])

    # Descend onto mug once roughly aligned in xy.
    if xy_err < XY_TOL_DESCEND:
        return _clip([grasp[0], grasp[1], grasp[2], GRIP_OPEN])

    # Approach from above: move over the mug at hover height.
    hover_z = grasp[2] + HOVER_DZ
    # If hand is already low and far off in xy, stay at hover height to avoid knocking the mug.
    return _clip([grasp[0], grasp[1], hover_z, GRIP_OPEN])
