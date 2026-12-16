import math
import re
import numpy as np

LID_Z_OFFSET = 0.02     # grasp point slightly above the reported lid position
HOVER_DZ = 0.10         # approach height above the lid
CARRY_Z = 0.15          # hand height while carrying / placing the lid
XY_TOL = 0.012
Z_TOL = 0.02
CLOSE_DWELL = 2         # steps to keep the gripper closed before lifting


def _vec(s):
    if isinstance(s, (list, tuple, np.ndarray)):
        return np.array(s, dtype=float)
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(s))
    return np.array([float(n) for n in nums], dtype=float)


def _parse(obs):
    hand = _vec(obs["hand_pos"])[:3]
    lid = _vec(obs["lid_pos"])[:3]
    box = _vec(obs["box_pos"])[:2]
    return hand, lid, box


def _closed_streak(history):
    n = 0
    for _, a, _ in reversed(history):
        if len(a) >= 4 and a[3] > 0.0:
            n += 1
        else:
            break
    return n


def _clip(v):
    return [float(np.clip(x, -1.0, 1.0)) for x in v]


def act(obs: dict, step: int, history: list) -> list:
    hand, lid, box = _parse(obs)
    grasp = lid + np.array([0.0, 0.0, LID_Z_OFFSET])
    goal = np.array([box[0], box[1], CARRY_Z])

    # Initial lid height (to detect that the lid has been lifted / is held).
    if history:
        _, lid0, _ = _parse(history[0][0])
    else:
        lid0 = lid
    lifted = lid[2] > lid0[2] + 0.02

    xy_err_lid = np.linalg.norm(hand[:2] - grasp[:2])
    z_err_lid = abs(hand[2] - grasp[2])
    closed_steps = _closed_streak(history)

    # Phase A: lid is held (lifted) -> carry to box and place.
    if lifted:
        xy_err_goal = np.linalg.norm(hand[:2] - goal[:2])
        if abs(hand[2] - CARRY_Z) > 0.04 and xy_err_goal > 0.03:
            target = np.array([hand[0], hand[1], CARRY_Z])
        else:
            target = goal
        return _clip([target[0], target[1], target[2], 1.0])

    # Phase B: hand aligned and down at the lid -> close, then lift.
    if xy_err_lid <= XY_TOL * 1.5 and z_err_lid <= Z_TOL * 1.5:
        if closed_steps >= CLOSE_DWELL:
            target = np.array([hand[0], hand[1], CARRY_Z])
        else:
            target = grasp
        return _clip([target[0], target[1], target[2], 1.0])

    # Phase C: aligned in XY -> descend onto lid with gripper open.
    if xy_err_lid <= XY_TOL:
        return _clip([grasp[0], grasp[1], grasp[2], -1.0])

    # Phase D: move above the lid (stay high to avoid knocking it).
    if hand[2] < grasp[2] + HOVER_DZ * 0.5 and xy_err_lid > 0.04:
        target = np.array([hand[0], hand[1], grasp[2] + HOVER_DZ])
    else:
        target = grasp + np.array([0.0, 0.0, HOVER_DZ])
        # Once nearly over the lid, start descending concurrently to save steps.
        if xy_err_lid < 0.03:
            target[2] = grasp[2] + 0.03
    return _clip([target[0], target[1], target[2], -1.0])
