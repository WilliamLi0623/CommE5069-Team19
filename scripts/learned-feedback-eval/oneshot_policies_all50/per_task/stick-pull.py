import math
import re
import numpy as np

GRASP_OFFSET = np.array([-0.015, 0.0, 0.01])  # hand target relative to stick_pos when grasping
HOVER_DZ = 0.08          # clearance above the stick while approaching
XY_TOL = 0.015           # xy alignment tolerance before descending
Z_TOL = 0.012            # z tolerance before closing the gripper
CLOSE_STEPS = 2          # steps to hold position while the gripper closes
ALIGN_TOL = 0.02         # stick/handle alignment tolerance (y and z)
MAX_STEP = 0.12          # max per-step target offset while pulling
LO = np.array([-0.5, 0.35, 0.02])
HI = np.array([0.5, 0.95, 0.30])


def _vec(s):
    if isinstance(s, (list, tuple, np.ndarray)):
        return np.asarray(s, dtype=float)
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(s))
    return np.array([float(v) for v in nums], dtype=float)


def _closed_streak(history):
    n = 0
    for _, a, _ in reversed(history):
        if a is not None and len(a) >= 4 and a[3] > 0.0:
            n += 1
        else:
            break
    return n


def _out(target, grip):
    t = np.clip(np.asarray(target, dtype=float), LO, HI)
    t = np.clip(t, -1.0, 1.0)
    return [float(t[0]), float(t[1]), float(t[2]), float(np.clip(grip, -1.0, 1.0))]


def act(obs: dict, step: int, history: list) -> list[float]:
    hand = _vec(obs["hand_pos"])[:3]
    stick = _vec(obs["stick_pos"])[:3]
    handle = _vec(obs["obj_pos"])[:3]
    goal = _vec(obs["goal_pos"])[:3]

    grasp = stick + GRASP_OFFSET
    closed = _closed_streak(history)
    lifted = stick[2] > 0.04
    xy_err = np.linalg.norm(hand[:2] - grasp[:2])

    # Phase A: stick still on the table -> approach, descend, close, lift.
    if not lifted:
        # Failed grasp recovery: closed for a while but stick never rose.
        if closed >= CLOSE_STEPS + 4:
            return _out([grasp[0], grasp[1], grasp[2] + HOVER_DZ], -1.0)

        if closed == 0:
            if xy_err > XY_TOL:
                # Stay high while traveling in xy, descend once nearly above.
                z = grasp[2] + HOVER_DZ if xy_err > 0.04 else grasp[2] + 0.03
                return _out([grasp[0], grasp[1], z], -1.0)
            if hand[2] - grasp[2] > Z_TOL:
                return _out(grasp, -1.0)
            return _out(grasp, 1.0)  # start closing

        if closed < CLOSE_STEPS:
            return _out(grasp, 1.0)  # hold still while fingers close

        # Gripper closed: lift toward the handle height.
        lift_z = hand[2] + (handle[2] - stick[2])
        return _out([hand[0], hand[1], max(lift_z, grasp[2] + 0.05)], 1.0)

    # Phase B: stick held -> align stick with the handle in y and z (keep x).
    dy = handle[1] - stick[1]
    dz = handle[2] - stick[2]
    if abs(dy) > ALIGN_TOL or abs(dz) > ALIGN_TOL:
        target = np.array([hand[0], hand[1] + dy, hand[2] + dz])
        return _out(target, 1.0)

    # Phase C: drive the handle toward the goal through the stick.
    delta = goal - handle
    delta[2] = 0.0
    n = np.linalg.norm(delta)
    if n > MAX_STEP:
        delta = delta * (MAX_STEP / n)
    target = hand + delta
    target[2] = hand[2] + dz  # keep stick at handle height
    return _out(target, 1.0)
