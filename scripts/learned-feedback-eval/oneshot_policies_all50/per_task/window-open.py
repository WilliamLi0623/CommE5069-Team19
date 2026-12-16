import math
import re
import numpy as np

# Offsets relative to the reported window handle position (wndw_pos).
# The hand approaches slightly on the -x / -y side of the handle and below it,
# then pushes along +x to slide the window open.
GRASP_OFFSET = np.array([-0.03, -0.03, -0.08])
HOVER_LIFT = 0.12        # height above the grasp point while aligning in xy
XY_TOL = 0.04            # xy alignment tolerance before descending
Z_TOL = 0.025            # z alignment tolerance before pushing
PUSH_DX = 0.15           # how far ahead (in +x) of the handle to set the target
LOW = np.array([-1.0, -1.0, -1.0])
HIGH = np.array([1.0, 1.0, 1.0])

_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _parse(val):
    """Convert a stringified array/scalar (or a list) into a numpy float array."""
    if isinstance(val, (list, tuple, np.ndarray)):
        return np.asarray(val, dtype=float).ravel()
    if isinstance(val, (int, float)):
        return np.array([float(val)])
    nums = _FLOAT_RE.findall(str(val))
    return np.array([float(n) for n in nums], dtype=float)


def _get(obs, key, default):
    try:
        arr = _parse(obs[key])
        if arr.size >= 3 and np.all(np.isfinite(arr[:3])):
            return arr[:3]
    except Exception:
        pass
    return np.asarray(default, dtype=float)


def _phase(hand, grasp):
    """Return 'align', 'descend' or 'push' from the current geometry."""
    xy_err = np.linalg.norm(hand[:2] - grasp[:2])
    z_err = abs(hand[2] - grasp[2])
    if xy_err > XY_TOL:
        return "align"
    if z_err > Z_TOL:
        return "descend"
    return "push"


def _was_pushing(history):
    """True if the previous step was in the push phase (latch to avoid dithering)."""
    if not history:
        return False
    try:
        prev_obs = history[-1][0]
        hand = _get(prev_obs, "hand_pos", [0.0, 0.4, 0.2])
        wndw = _get(prev_obs, "wndw_pos", [0.0, 0.7, 0.16])
        return _phase(hand, wndw + GRASP_OFFSET) == "push"
    except Exception:
        return False


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos", [0.0, 0.4, 0.2])
    wndw = _get(obs, "wndw_pos", [-0.1, 0.73, 0.16])
    grasp = wndw + GRASP_OFFSET

    phase = _phase(hand, grasp)

    # Once pushing has started, keep pushing as long as the hand stays
    # reasonably close to the handle, so small tracking errors don't make
    # the arm lift off and restart.
    if phase != "push" and _was_pushing(history):
        xy_err = np.linalg.norm(hand[1:2] - grasp[1:2])  # y alignment only
        z_err = abs(hand[2] - grasp[2])
        if xy_err < 0.06 and z_err < 0.05:
            phase = "push"

    if phase == "align":
        # Move over the grasp point, staying above it to avoid hitting the window.
        target = grasp + np.array([0.0, 0.0, HOVER_LIFT])
        # If already low near the window frame, still lift; else keep height modest.
        target[2] = max(target[2], min(hand[2], grasp[2] + HOVER_LIFT))
    elif phase == "descend":
        target = grasp.copy()
    else:
        # Slide the window open along +x; target moves with the handle.
        target = grasp + np.array([PUSH_DX, 0.0, 0.0])

    target = np.clip(target, LOW, HIGH)
    gripper = 1.0  # keep the gripper closed; the fingers push the handle

    return [float(target[0]), float(target[1]), float(target[2]), float(gripper)]
