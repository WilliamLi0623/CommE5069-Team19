import math
import re
import numpy as np

# Meta-World drawer-open-v2 policy.
# Phases:
#   1. Move above the drawer handle (align in x/y at a safe height).
#   2. Descend so the gripper fingers sit at handle height.
#   3. Pull toward -y (drawer opens toward the robot), tracking the handle.
# Once phase 3 is reached it is latched using the episode history, so the arm
# does not climb back up as the drawer slides.

XY_TOL = 0.06        # xy alignment tolerance before descending
Z_TOL = 0.04         # z tolerance before pulling
HOVER_DZ = 0.15      # clearance above the handle during approach
HANDLE_DZ = -0.02    # grasp slightly below the reported handle position
PULL_DY = -0.12      # pull target offset behind the handle (toward robot)
GRIPPER = -1.0       # keep gripper open; fingers hook the handle


def _vec(s):
    if isinstance(s, (list, tuple, np.ndarray)):
        return np.asarray(s, dtype=float).ravel()
    nums = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", str(s))
    return np.array([float(n) for n in nums], dtype=float)


def _parse(obs):
    hand = _vec(obs.get("hand_pos", "[0 0.6 0.2]"))[:3]
    drwr = _vec(obs.get("drwr_pos", "[0 0.7 0.09]"))[:3]
    if hand.size < 3:
        hand = np.array([0.0, 0.6, 0.2])
    if drwr.size < 3:
        drwr = np.array([0.0, 0.7, 0.09])
    return hand, drwr


def _at_handle(hand, drwr):
    target = drwr + np.array([0.0, 0.0, HANDLE_DZ])
    xy_ok = np.linalg.norm(hand[:2] - target[:2]) <= XY_TOL
    z_ok = abs(hand[2] - target[2]) <= Z_TOL
    return xy_ok and z_ok


def _pull_latched(history, hand, drwr):
    if _at_handle(hand, drwr):
        return True
    for item in history or []:
        try:
            past_obs = item[0]
            h, d = _parse(past_obs)
        except Exception:
            continue
        if _at_handle(h, d):
            return True
    return False


def act(obs: dict, step: int, history: list) -> list:
    hand, drwr = _parse(obs)
    handle = drwr + np.array([0.0, 0.0, HANDLE_DZ])

    if _pull_latched(history, hand, drwr):
        # Pull: hold x and z on the handle, drive y toward the robot.
        target = handle + np.array([0.0, PULL_DY, 0.0])
    elif np.linalg.norm(hand[:2] - handle[:2]) > XY_TOL:
        # Approach from above. Rise first if currently below hover height.
        hover_z = handle[2] + HOVER_DZ
        if hand[2] < hover_z - 0.03:
            target = np.array([hand[0], hand[1], hover_z])
            # Allow simultaneous xy motion when already reasonably high.
            if hand[2] > handle[2] + 0.08:
                target[:2] = handle[:2]
        else:
            target = np.array([handle[0], handle[1], hover_z])
    else:
        # Descend onto the handle.
        target = handle.copy()

    target = np.clip(target, -1.0, 1.0)
    out = [float(target[0]), float(target[1]), float(target[2]), float(GRIPPER)]
    return [max(-1.0, min(1.0, v)) if math.isfinite(v) else 0.0 for v in out]
