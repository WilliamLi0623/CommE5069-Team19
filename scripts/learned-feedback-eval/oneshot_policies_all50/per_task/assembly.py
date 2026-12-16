import math
import re
import numpy as np

# Offsets taken from the Meta-World scripted assembly policy.
WRENCH_OFF = np.array([-0.02, 0.0, 0.0])   # grasp point on the wrench handle
PEG_OFF = np.array([0.12, 0.0, 0.14])      # hand pose that puts the ring above the peg
XY_TOL = 0.02
GRIP_CLOSE = 0.8
GRIP_OPEN = -1.0
CLOSE_STEPS = 2                            # steps to hold closed before lifting


def _vec(s, n=3):
    vals = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(s))]
    vals = (vals + [0.0] * n)[:n]
    return np.array(vals, dtype=float)


def _parse(obs):
    hand = _vec(obs.get("hand_pos", "[0 0.6 0.2]"))
    wrench = _vec(obs.get("wrench_pos", "[0 0.6 0.02]"))
    peg = _vec(obs.get("peg_pos", "[0 0.85 0.1]"))
    return hand, wrench, peg


def _recent_closed(history):
    """Count consecutive most-recent steps where the gripper was commanded closed."""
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


def _clip(v, lo=-1.0, hi=1.0):
    return float(min(hi, max(lo, v)))


def act(obs: dict, step: int, history: list) -> list:
    hand, wrench, peg = _parse(obs)
    grasp = wrench + WRENCH_OFF
    above_peg = peg + PEG_OFF

    xy_err_wrench = np.linalg.norm(hand[:2] - grasp[:2])
    xy_err_peg = np.linalg.norm(hand[:2] - above_peg[:2])
    near_wrench = xy_err_wrench <= XY_TOL and abs(hand[2] - grasp[2]) <= 0.1
    # The wrench has been lifted off the table, so it is held.
    lifted = wrench[2] > 0.05

    if not lifted and xy_err_wrench > XY_TOL:
        # 1) Hover above the wrench handle with the gripper open.
        target = grasp + np.array([0.0, 0.0, 0.1])
        grip = GRIP_OPEN
    elif not lifted and abs(hand[2] - grasp[2]) > 0.05:
        # 2) Descend onto the handle.
        target = grasp + np.array([0.0, 0.0, 0.03])
        grip = GRIP_OPEN
    elif not lifted and _recent_closed(history) < CLOSE_STEPS:
        # 3) Close the gripper in place before lifting.
        target = grasp + np.array([0.0, 0.0, 0.03])
        grip = GRIP_CLOSE
    elif xy_err_peg <= XY_TOL:
        # 6) Aligned over the peg: drop the ring down onto it.
        target = above_peg + np.array([0.0, 0.0, -0.07])
        grip = GRIP_CLOSE
    elif abs(hand[2] - above_peg[2]) > 0.04:
        # 4) Lift straight up to the transport height.
        target = np.array([hand[0], hand[1], above_peg[2]])
        grip = GRIP_CLOSE
    else:
        # 5) Carry the wrench over the peg at constant height.
        target = above_peg.copy()
        grip = GRIP_CLOSE

    # If the wrench slipped out of the hand after lifting, go back for it.
    if lifted and not near_wrench and np.linalg.norm(hand - grasp) > 0.08:
        target = grasp + np.array([0.0, 0.0, 0.1])
        grip = GRIP_OPEN

    return [_clip(target[0]), _clip(target[1]), _clip(target[2]), _clip(grip)]
