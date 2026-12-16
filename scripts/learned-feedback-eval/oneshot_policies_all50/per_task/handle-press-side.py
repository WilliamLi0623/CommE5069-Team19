import math
import re
import numpy as np

# Phase thresholds and offsets (meters)
XY_ALIGN_TOL = 0.02     # hand must be this close to the handle in x/y before pressing
HOVER_Z_OFFSET = 0.10   # hover height above the handle during approach
PRESS_Z_OFFSET = -0.20  # target below the handle so the P-controller keeps pushing down
GRIPPER_CMD = 1.0       # closed fist gives a firm pressing surface

_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _parse_vec(value, dim=None):
    """Parse a stringified float array/scalar like '[0.006 0.6   0.194]'."""
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value, dtype=float).ravel()
    else:
        nums = _FLOAT_RE.findall(str(value))
        arr = np.array([float(n) for n in nums], dtype=float)
    if dim is not None:
        if arr.size < dim:
            arr = np.concatenate([arr, np.zeros(dim - arr.size)])
        arr = arr[:dim]
    return arr


def _get_positions(obs):
    hand = _parse_vec(obs.get("hand_pos", "[0 0.6 0.2]"), 3)
    handle = _parse_vec(obs.get("handle_pos", "[0 0.7 0.17]"), 3)
    return hand, handle


def _xy_aligned(hand, handle):
    return float(np.linalg.norm(hand[:2] - handle[:2])) <= XY_ALIGN_TOL


def _was_aligned_before(history):
    """Latch the press phase once alignment has been reached.

    The handle end moves as the lever rotates, so without this latch the
    policy could fall back to hovering mid-press.
    """
    for entry in history:
        try:
            prev_obs = entry[0]
            hand, handle = _get_positions(prev_obs)
            if _xy_aligned(hand, handle):
                return True
        except Exception:
            continue
    return False


def _clip(v):
    return float(np.clip(v, -1.0, 1.0))


def act(obs: dict, step: int, history: list) -> list:
    hand, handle = _get_positions(obs)

    pressing = _xy_aligned(hand, handle) or _was_aligned_before(history)

    if not pressing:
        # Approach: move over the handle end while staying above it.
        target = handle + np.array([0.0, 0.0, HOVER_Z_OFFSET])
        # Never command a descent during approach; avoid sweeping into the handle.
        target[2] = max(target[2], hand[2])
    else:
        # Press: stay on the handle's x/y and drive down through it.
        target = handle + np.array([0.0, 0.0, PRESS_Z_OFFSET])

    if not np.all(np.isfinite(target)):
        target = hand.copy()

    return [_clip(target[0]), _clip(target[1]), _clip(target[2]), _clip(GRIPPER_CMD)]
