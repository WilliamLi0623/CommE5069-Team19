import math
import re
import numpy as np

_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _parse(value):
    """Parse a stringified float array or scalar into a numpy array."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return np.asarray(value, dtype=float).ravel()
    if isinstance(value, (int, float)):
        return np.array([float(value)])
    nums = _FLOAT_RE.findall(str(value))
    return np.array([float(n) for n in nums], dtype=float)


def _vec3(obs, key, default):
    try:
        v = _parse(obs.get(key, default))
        if v.size >= 3 and np.all(np.isfinite(v[:3])):
            return v[:3].copy()
    except Exception:
        pass
    return np.asarray(default, dtype=float)


def _door_moved(history, door_now):
    """True if the handle has moved noticeably since the episode start."""
    if not history:
        return False
    first = _vec3(history[0][0], "door_pos", door_now)
    return float(np.linalg.norm(door_now[:2] - first[:2])) > 0.02


def act(obs: dict, step: int, history: list) -> list:
    hand = _vec3(obs, "hand_pos", [0.0, 0.6, 0.2])
    door = _vec3(obs, "door_pos", [0.2, 0.7, 0.15])

    # Reference point just behind the handle (robot side), as in the
    # scripted Meta-World policy: shift handle x by -0.05.
    ref = door.copy()
    ref[0] -= 0.05

    xy_err = float(np.linalg.norm(hand[:2] - ref[:2]))
    z_err = abs(hand[2] - ref[2])
    engaged = _door_moved(history, door)

    if not engaged and xy_err > 0.12:
        # Phase 1: travel above the handle so the hand clears it,
        # landing slightly on the far (+x) side of the grip bar.
        target = ref + np.array([0.06, 0.02, 0.12])
        # If already high enough, go straight over; otherwise climb first.
        if hand[2] < ref[2] + 0.08 and xy_err > 0.18:
            target[0] = hand[0] + 0.5 * (target[0] - hand[0])
            target[1] = hand[1] + 0.5 * (target[1] - hand[1])
    elif not engaged and z_err > 0.04:
        # Phase 2: drop down beside the handle, staying on its +x side.
        target = ref + np.array([0.06, 0.02, 0.0])
        # Only descend once roughly aligned in xy.
        if float(np.linalg.norm(hand[:2] - target[:2])) > 0.04:
            target[2] = max(hand[2], ref[2] + 0.06)
    else:
        # Phase 3: pull the handle toward -x. The door swings about its
        # hinge, so the handle also drifts toward -y; follow it with a
        # target that leads the handle.
        target = ref.copy()
        target[0] = door[0] - 0.12
        target[1] = door[1] - 0.03
        target[2] = door[2]

        # If the hand slipped well above/away from the handle, re-seat it.
        if z_err > 0.08:
            target = np.array([door[0] + 0.01, door[1] + 0.02, door[2]])

    # Keep targets inside a safe workspace.
    target[0] = float(np.clip(target[0], -0.5, 0.5))
    target[1] = float(np.clip(target[1], 0.35, 0.95))
    target[2] = float(np.clip(target[2], 0.05, 0.35))

    gripper = 1.0  # keep fingers closed; a closed fist hooks the handle well

    out = [float(target[0]), float(target[1]), float(target[2]), gripper]
    return [float(np.clip(v, -1.0, 1.0)) if math.isfinite(v) else 0.0 for v in out]
