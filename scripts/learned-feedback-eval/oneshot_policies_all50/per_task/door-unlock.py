import math
import re
import numpy as np

# Offset from the reported lock position to the point where the closed
# gripper should make contact with the lever (slightly to -x, -y and below).
CONTACT_OFFSET = np.array([-0.04, -0.02, -0.03])
HOVER_HEIGHT = 0.10   # clearance above the contact point while aligning in xy
PUSH_DIST = 0.12      # how far past the lever (+x) to target while pushing
XY_TOL = 0.03
Z_TOL = 0.02
GRIP = 1.0            # keep gripper closed: a fist pushes the lever


def _parse_vec(s):
    """Parse a stringified numpy array or scalar into a float numpy array."""
    if isinstance(s, (list, tuple, np.ndarray)):
        return np.asarray(s, dtype=float).ravel()
    if isinstance(s, (int, float)):
        return np.array([float(s)])
    nums = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", str(s))
    return np.array([float(n) for n in nums], dtype=float)


def _get(obs, key, n):
    v = _parse_vec(obs.get(key, "[0 0 0]"))
    if v.size < n:
        v = np.concatenate([v, np.zeros(n - v.size)])
    return v[:n]


def _clip(a):
    return [float(np.clip(x, -1.0, 1.0)) for x in a]


def _phase_from_history(history):
    """Return True once a previous step has reached the pushing phase."""
    for entry in history:
        try:
            o, a, _ = entry
        except (TypeError, ValueError):
            continue
        hand = _get(o, "hand_pos", 3)
        lock = _get(o, "lock_pos", 3) + CONTACT_OFFSET
        if (np.linalg.norm(hand[:2] - lock[:2]) <= XY_TOL
                and abs(hand[2] - lock[2]) <= Z_TOL):
            return True
    return False


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos", 3)
    lock = _get(obs, "lock_pos", 3)
    contact = lock + CONTACT_OFFSET

    xy_err = np.linalg.norm(hand[:2] - contact[:2])
    z_err = abs(hand[2] - contact[2])

    pushing = _phase_from_history(history) or (xy_err <= XY_TOL and z_err <= Z_TOL)

    if pushing:
        # Sweep the lever toward +x at contact height. Stay slightly low
        # so the hand keeps contact as the lever rotates.
        target = np.array([contact[0] + PUSH_DIST, contact[1], contact[2]])
        # If the hand has drifted far off in y/z, re-center on those axes.
        if abs(hand[1] - contact[1]) > 0.05:
            target[1] = contact[1]
    elif xy_err > XY_TOL:
        # Align in xy above the contact point. Rise first if we are low
        # and far away, to avoid hitting the lock housing.
        target = contact + np.array([0.0, 0.0, HOVER_HEIGHT])
        if hand[2] < contact[2] + 0.5 * HOVER_HEIGHT and xy_err > 0.06:
            target = np.array([hand[0], hand[1], contact[2] + HOVER_HEIGHT])
    else:
        # Descend straight down onto the contact point.
        target = contact.copy()

    # Keep targets within a reasonable workspace.
    target[0] = np.clip(target[0], -0.5, 0.5)
    target[1] = np.clip(target[1], 0.35, 0.95)
    target[2] = np.clip(target[2], 0.05, 0.30)

    return _clip([target[0], target[1], target[2], GRIP])
