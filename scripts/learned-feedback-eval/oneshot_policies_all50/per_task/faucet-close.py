import math
import re
import numpy as np

# Offsets (meters) relative to the reported faucet handle position.
# Approach from the +x side of the handle, slightly above its center,
# then sweep toward -x (and slightly +y) to rotate the faucet closed.
GRASP_OFFSET = np.array([0.04, 0.0, 0.03])
HOVER_LIFT = np.array([0.0, 0.0, 0.10])
PUSH_OFFSET = np.array([-0.10, 0.05, 0.0])

XY_TOL = 0.04
Z_TOL = 0.04
Z_LATCH_TOL = 0.06

_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _parse_vec(value, n=3):
    """Parse a stringified float array like '[0.006 0.4   0.195]'."""
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value, dtype=float).ravel()
    else:
        nums = _FLOAT_RE.findall(str(value))
        arr = np.array([float(x) for x in nums], dtype=float)
    if arr.size < n:
        arr = np.concatenate([arr, np.zeros(n - arr.size)])
    return arr[:n]


def _get(obs, key):
    if key in obs:
        return _parse_vec(obs[key])
    # Fallback: tolerate minor key variations.
    for k in obs:
        if key.split("_")[0] in k:
            return _parse_vec(obs[k])
    return np.zeros(3)


def _phase(hand, handle_target):
    """0 = move above handle, 1 = descend to handle, 2 = push to close."""
    if np.linalg.norm(hand[:2] - handle_target[:2]) > XY_TOL:
        return 0
    if abs(hand[2] - handle_target[2]) > Z_TOL:
        return 1
    return 2


def _was_pushing(history):
    """Check whether the previous step was already in the push phase."""
    if not history:
        return False
    prev_obs = history[-1][0]
    try:
        hand = _get(prev_obs, "hand_pos")
        faucet = _get(prev_obs, "faucet_pos")
    except Exception:
        return False
    return _phase(hand, faucet + GRASP_OFFSET) == 2


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos")
    faucet = _get(obs, "faucet_pos")
    handle_target = faucet + GRASP_OFFSET

    phase = _phase(hand, handle_target)

    # Latch the push phase: as the handle rotates, its reported position
    # moves away from the hand in xy. Keep pushing as long as the hand
    # stays at handle height instead of lifting back up to re-approach.
    if phase != 2 and _was_pushing(history):
        if abs(hand[2] - handle_target[2]) < Z_LATCH_TOL:
            phase = 2

    if phase == 0:
        target = handle_target + HOVER_LIFT
    elif phase == 1:
        target = handle_target
    else:
        target = handle_target + PUSH_OFFSET

    gripper = 1.0  # keep fingers closed so the hand acts as a rigid pusher

    out = [float(target[0]), float(target[1]), float(target[2]), gripper]
    return [float(np.clip(v, -1.0, 1.0)) for v in out]
