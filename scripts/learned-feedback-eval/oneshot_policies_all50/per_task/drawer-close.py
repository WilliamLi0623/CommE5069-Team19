import math
import re
import numpy as np

# Geometry offsets (meters), relative to the drawer handle position.
SAFE_DZ = 0.15      # hover height above the handle when travelling around it
CLEAR_DZ = 0.08     # minimum clearance above the handle before moving in y
FRONT_DY = 0.09     # approach point in front (robot side, -y) of the handle
FRONT_TOL = 0.04    # how far in front the hand must be to count as "in front"
Z_TOL = 0.035       # z alignment tolerance before pushing
X_TOL = 0.025       # x alignment tolerance before pushing
PUSH_DY = 0.25      # push target beyond the handle (+y closes the drawer)


def _parse(val):
    """Parse a stringified float array/scalar such as '[0.006 0.6   0.194]'."""
    if isinstance(val, (list, tuple, np.ndarray)):
        return np.asarray(val, dtype=float).ravel()
    nums = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", str(val))
    return np.array([float(n) for n in nums], dtype=float)


def _get(obs, key, default):
    if key in obs:
        arr = _parse(obs[key])
        if arr.size >= 3 and np.all(np.isfinite(arr[:3])):
            return arr[:3]
    return np.asarray(default, dtype=float)


def _was_pushing(history, drwr):
    """True if the previous action was a push (target well beyond the handle)."""
    if not history:
        return False
    try:
        prev_obs, prev_act, _ = history[-1]
        prev_drwr = _get(prev_obs, "drwr_pos", drwr)
        return float(prev_act[1]) > prev_drwr[1] + 0.1
    except Exception:
        return False


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos", [0.0, 0.6, 0.2])
    drwr = _get(obs, "drwr_pos", [0.0, 0.7, 0.14])
    hx, hy, hz = hand
    dx, dy, dz = drwr

    gripper = -1.0  # open fingers give a wider pushing surface

    in_front = hy < dy - FRONT_TOL
    z_aligned = abs(hz - dz) < Z_TOL
    x_aligned = abs(hx - dx) < X_TOL

    # Hysteresis: keep pushing once started, as long as we stay roughly aligned.
    if _was_pushing(history, drwr) and hy < dy + 0.02 and abs(hz - dz) < 0.06:
        target = np.array([dx, dy + PUSH_DY, dz])
    elif not in_front:
        # Hand is beside/behind the handle: go up, then around to the front.
        if hz < dz + CLEAR_DZ:
            target = np.array([hx, hy, dz + SAFE_DZ])
        else:
            target = np.array([dx, dy - FRONT_DY, dz + SAFE_DZ])
    elif not (z_aligned and x_aligned):
        # In front of the handle: descend and align with it.
        target = np.array([dx, dy - FRONT_DY, dz])
    else:
        # Aligned in front: push the drawer closed along +y.
        target = np.array([dx, dy + PUSH_DY, dz])

    target = np.clip(target, -1.0, 1.0)
    out = [float(target[0]), float(target[1]), float(target[2]), float(gripper)]
    return [0.0 if not math.isfinite(v) else max(-1.0, min(1.0, v)) for v in out]
