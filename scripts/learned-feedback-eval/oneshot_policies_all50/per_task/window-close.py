import math
import re
import numpy as np


def _parse(val):
    """Parse a stringified float array/scalar like '[0.006 0.4   0.195]'."""
    if isinstance(val, (list, tuple, np.ndarray)):
        return np.asarray(val, dtype=float).ravel()
    if isinstance(val, (int, float)):
        return np.array([float(val)])
    nums = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", str(val))
    return np.array([float(n) for n in nums], dtype=float)


def _get(obs, keys, default):
    for k in keys:
        if k in obs:
            arr = _parse(obs[k])
            if arr.size >= 3:
                return arr[:3]
    return np.array(default, dtype=float)


# Contact point on the +x side of the handle so the hand can push it toward -x.
HANDLE_OFFSET = np.array([0.03, -0.03, -0.08])
HOVER_DZ = 0.12        # height above contact point while aligning in xy
XY_TOL = 0.035         # xy alignment tolerance before descending
Z_TOL = 0.025          # z tolerance before pushing
PUSH_DIST = 0.20       # how far past the current handle to aim in -x
LO = np.array([-0.5, 0.35, 0.05])
HI = np.array([0.5, 0.95, 0.35])


def _was_pushing(history):
    """Latch: once the hand has reached the push phase, keep pushing."""
    for item in history:
        try:
            o = item[0]
        except Exception:
            continue
        if not isinstance(o, dict):
            continue
        hand = _get(o, ["hand_pos"], [0, 0.4, 0.2])
        wndw = _get(o, ["wndw_pos", "window_pos"], [0.2, 0.75, 0.2])
        tgt = wndw + HANDLE_OFFSET
        if (np.linalg.norm(hand[:2] - tgt[:2]) < XY_TOL + 0.02
                and abs(hand[2] - tgt[2]) < Z_TOL):
            return True
    return False


def act(obs: dict, step: int, history: list) -> list[float]:
    hand = _get(obs, ["hand_pos"], [0.0, 0.4, 0.2])
    wndw = _get(obs, ["wndw_pos", "window_pos"], [0.21, 0.751, 0.2])
    contact = wndw + HANDLE_OFFSET

    xy_err = np.linalg.norm(hand[:2] - contact[:2])
    z_err = abs(hand[2] - contact[2])
    pushing = _was_pushing(history) or (xy_err < XY_TOL and z_err < Z_TOL)

    if pushing:
        # Stay at handle height and y, drive toward -x past the handle.
        target = np.array([contact[0] - PUSH_DIST, contact[1], contact[2]])
    elif xy_err > XY_TOL:
        # Align above the contact point (stay high to avoid hitting the handle).
        hover_z = max(contact[2] + HOVER_DZ, hand[2]) if hand[2] < contact[2] + 0.05 \
            else contact[2] + HOVER_DZ
        target = np.array([contact[0], contact[1], hover_z])
        # Mild overshoot in xy to speed convergence under a P-controller.
        d = target[:2] - hand[:2]
        target[:2] = target[:2] + 0.3 * d
    else:
        # Descend to handle height with slight overshoot.
        target = contact.copy()
        target[2] = contact[2] - 0.3 * max(hand[2] - contact[2], 0.0)
        target[2] = max(target[2], contact[2] - 0.03)

    target = np.clip(target, LO, HI)
    target = np.clip(target, -1.0, 1.0)
    gripper = 1.0  # closed fist pushes the handle firmly
    return [float(target[0]), float(target[1]), float(target[2]), float(gripper)]
