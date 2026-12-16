import math
import re
import numpy as np

# Hand target sits slightly in front of the lever end (-y), then pushes it upward.
Y_OFFSET = -0.055
BELOW_DZ = -0.10        # approach height below the lever end
XY_TOL = 0.03
Z_TOL = 0.025
PUSH_DZ = 0.35          # how far above the lever to aim while lifting it
WS_LOW = np.array([-0.5, 0.35, 0.05])
WS_HIGH = np.array([0.5, 1.0, 0.6])
GRIP = 0.0              # neutral gripper, as in the scripted expert


_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _parse(val):
    if isinstance(val, (list, tuple, np.ndarray)):
        return np.asarray(val, dtype=float).ravel()
    if isinstance(val, (int, float)):
        return np.array([float(val)])
    nums = _FLOAT_RE.findall(str(val))
    return np.array([float(n) for n in nums], dtype=float)


def _vec(obs, key, n=3, default=None):
    try:
        v = _parse(obs[key])
        if v.size >= n and np.all(np.isfinite(v[:n])):
            return v[:n]
    except Exception:
        pass
    return np.zeros(n) if default is None else np.asarray(default, dtype=float)


def _grasp_point(lever):
    return lever + np.array([0.0, Y_OFFSET, 0.0])


def _is_engaged(hand, lever):
    """Hand is under/at the lever end at the right height."""
    g = _grasp_point(lever)
    return (np.linalg.norm(hand[:2] - g[:2]) <= XY_TOL
            and abs(hand[2] - g[2]) <= Z_TOL)


def _engaged_before(history, lever0):
    """Latch: once engaged (or lever visibly lifted), keep pushing."""
    for item in history:
        try:
            o = item[0]
        except Exception:
            continue
        h = _vec(o, "hand_pos")
        l = _vec(o, "lever_pos")
        if _is_engaged(h, l):
            return True
        if lever0 is not None and l[2] - lever0[2] > 0.02:
            return True
    return False


def act(obs: dict, step: int, history: list) -> list:
    hand = _vec(obs, "hand_pos", default=[0.0, 0.6, 0.2])
    lever = _vec(obs, "lever_pos", default=[0.0, 0.6, 0.25])

    lever0 = None
    if history:
        try:
            lever0 = _vec(history[0][0], "lever_pos")
        except Exception:
            lever0 = None
    if lever0 is None:
        lever0 = lever

    g = _grasp_point(lever)
    engaged = _engaged_before(history, lever0) or _is_engaged(hand, lever)

    if engaged:
        # Track the lever end in x/y as it rotates, drive upward hard.
        target = np.array([g[0], g[1], g[2] + PUSH_DZ])
        # If we lost contact badly in xy, re-center but keep lifting slightly.
        if np.linalg.norm(hand[:2] - g[:2]) > 0.06 and hand[2] > lever[2] + 0.02:
            target = np.array([g[0], g[1], lever[2] - 0.02])
    elif np.linalg.norm(hand[:2] - g[:2]) > XY_TOL:
        # Move over in xy at a height below the lever end.
        target = np.array([g[0], g[1], g[2] + BELOW_DZ])
    else:
        # Rise to lever height.
        target = g.copy()

    target = np.clip(target, WS_LOW, WS_HIGH)
    out = [float(target[0]), float(target[1]), float(target[2]), float(GRIP)]
    return [max(-1.0, min(1.0, v)) if math.isfinite(v) else 0.0 for v in out]
