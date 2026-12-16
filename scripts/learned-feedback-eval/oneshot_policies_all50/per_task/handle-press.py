import math
import re
import numpy as np


def _parse_vec(s):
    """Parse a stringified array like '[0.006 0.6   0.194]' into a numpy array."""
    if isinstance(s, (list, tuple, np.ndarray)):
        return np.asarray(s, dtype=float).ravel()
    nums = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", str(s))
    return np.array([float(n) for n in nums], dtype=float)


def _get(obs, key, n=3):
    if key not in obs:
        return None
    v = _parse_vec(obs[key])
    if v.size < n:
        return None
    return v[:n]


# Tunable constants
XY_TOL = 0.02          # xy alignment tolerance before pressing down
XY_RELEASE_TOL = 0.04  # hysteresis: only abort pressing if drift exceeds this
HOVER_DZ = 0.08        # hover height above the handle top while aligning
PRESS_DZ = -0.5        # push target well below the handle to press firmly
GRIP = -1.0            # keep gripper open; we press with the fingers/palm


def _clip(v, lo=-1.0, hi=1.0):
    return float(min(hi, max(lo, v)))


def _xy_dist(a, b):
    return float(np.linalg.norm(a[:2] - b[:2]))


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos")
    handle = _get(obs, "handle_pos")

    if hand is None:
        hand = np.array([0.0, 0.6, 0.2])
    if handle is None:
        # No handle info: try the last known handle position from history.
        for past in reversed(history or []):
            try:
                h = _get(past[0], "handle_pos")
            except Exception:
                h = None
            if h is not None:
                handle = h
                break
    if handle is None:
        return [_clip(hand[0]), _clip(hand[1]), _clip(hand[2]), GRIP]

    # Determine whether we've already started pressing (hysteresis via history).
    pressing = False
    for past in history or []:
        try:
            ph = _get(past[0], "hand_pos")
            pk = _get(past[0], "handle_pos")
        except Exception:
            continue
        if ph is not None and pk is not None and _xy_dist(ph, pk) <= XY_TOL:
            pressing = True
            break

    d_xy = _xy_dist(hand, handle)
    if d_xy <= XY_TOL:
        pressing = True
    elif d_xy > XY_RELEASE_TOL:
        pressing = False

    if pressing:
        # Stay centered over the handle and drive straight down.
        target = np.array([handle[0], handle[1], handle[2] + PRESS_DZ])
    else:
        # Align in xy at a safe height above the handle top.
        hover_z = max(hand[2], handle[2] + HOVER_DZ)
        # If already near alignment, drop toward the hover height to save steps.
        if d_xy < 3 * XY_TOL:
            hover_z = handle[2] + HOVER_DZ * 0.5
        target = np.array([handle[0], handle[1], hover_z])

    return [_clip(target[0]), _clip(target[1]), _clip(target[2]), GRIP]
