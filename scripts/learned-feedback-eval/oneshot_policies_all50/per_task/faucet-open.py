import math
import re
import numpy as np

# Strategy for faucet-open (same phases as the Meta-World scripted policy):
#   1. Move above a point just on the -x side of the faucet handle.
#   2. Descend to the handle's height.
#   3. Push the handle toward +x (slight +y) so the faucet rotates open.
# Each target is recomputed from the current handle position every step,
# so the push target follows the handle as it rotates.

_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

# Offset from handle to the contact point (left side, slightly above).
_CONTACT_OFFSET = np.array([-0.04, 0.0, 0.03])
_HOVER_OFFSET = np.array([0.0, 0.0, 0.10])
_PUSH_OFFSET = np.array([0.10, 0.05, 0.0])

_XY_TOL = 0.04
_Z_TOL = 0.04

_DEFAULT_HAND = np.array([0.006, 0.4, 0.195])
_DEFAULT_FAUCET = np.array([-0.053, 0.657, 0.114])


def _parse_vec(value, n=3, default=None):
    """Parse a stringified array like '[0.006 0.4   0.195]' into a numpy array."""
    if value is None:
        return None if default is None else default.copy()
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value, dtype=float).flatten()
    else:
        nums = _NUM_RE.findall(str(value))
        arr = np.array([float(v) for v in nums], dtype=float)
    if arr.size < n:
        return None if default is None else default.copy()
    arr = arr[:n]
    if not np.all(np.isfinite(arr)):
        return None if default is None else default.copy()
    return arr


def _get(obs, key, default):
    if not isinstance(obs, dict):
        return default.copy()
    return _parse_vec(obs.get(key), 3, default)


def _desired_pos(hand, faucet):
    contact = faucet + _CONTACT_OFFSET
    # Phase 1: align in xy while staying above the handle.
    if np.linalg.norm(hand[:2] - contact[:2]) > _XY_TOL:
        return contact + _HOVER_OFFSET
    # Phase 2: descend to handle height.
    if abs(hand[2] - contact[2]) > _Z_TOL:
        return contact
    # Phase 3: push the handle to open the faucet.
    return contact + _PUSH_OFFSET


def act(obs: dict, step: int, history: list) -> list[float]:
    hand = _get(obs, "hand_pos", _DEFAULT_HAND)
    faucet = _get(obs, "faucet_pos", _DEFAULT_FAUCET)

    target = _desired_pos(hand, faucet)

    # Guard against a low hover: if the hand is below the handle-top level
    # while still far in xy, lift first to avoid sweeping into the faucet.
    contact = faucet + _CONTACT_OFFSET
    if (np.linalg.norm(hand[:2] - contact[:2]) > 2 * _XY_TOL
            and hand[2] < contact[2] + 0.05):
        target = np.array([hand[0], hand[1], contact[2] + _HOVER_OFFSET[2]])

    # Keep a closed gripper: a fist pushes the handle more reliably.
    gripper = 1.0

    out = [float(np.clip(v, -1.0, 1.0)) for v in target]
    out.append(float(gripper))
    return out
