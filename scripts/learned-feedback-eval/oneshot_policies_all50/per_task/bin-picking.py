import math
import re
import numpy as np

# Target bin center (right bin) in bin-picking-v2.
BIN = np.array([0.12, 0.70, 0.0])
SAFE_Z = 0.20          # height that clears the bin walls
RELEASE_Z = 0.07       # height above bin floor at which to let go
GRASP_STEPS = 3        # closing steps before lifting


def _vec(s):
    """Parse a stringified float array or scalar into a numpy array."""
    if isinstance(s, (list, tuple, np.ndarray)):
        return np.asarray(s, dtype=float).ravel()
    nums = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", str(s))
    return np.array([float(n) for n in nums], dtype=float)


def _closing_streak(history):
    """Number of consecutive most-recent actions that commanded a closed gripper."""
    n = 0
    for entry in reversed(history or []):
        try:
            a = entry[1]
            if float(a[3]) > 0.0:
                n += 1
            else:
                break
        except Exception:
            break
    return n


def _out(target, grip):
    t = np.clip(np.asarray(target, dtype=float), -1.0, 1.0)
    g = float(np.clip(grip, -1.0, 1.0))
    return [float(t[0]), float(t[1]), float(t[2]), g]


def act(obs: dict, step: int, history: list) -> list:
    hand = _vec(obs.get("hand_pos", "[0 0.6 0.2]"))[:3]
    cube = _vec(obs.get("cube_pos", "[0 0.6 0.03]"))[:3]
    # Small x offset as in the reference scripted policy for better finger alignment.
    grasp_pt = cube + np.array([-0.005, 0.0, 0.0])

    d_xy = float(np.linalg.norm(hand[:2] - grasp_pt[:2]))
    d3 = float(np.linalg.norm(hand - grasp_pt))
    cube_to_bin_xy = float(np.linalg.norm(cube[:2] - BIN[:2]))
    hand_to_bin_xy = float(np.linalg.norm(hand[:2] - BIN[:2]))
    streak = _closing_streak(history)

    near_hand = d3 < 0.045
    held = streak >= GRASP_STEPS and near_hand

    # Phase A: carrying the cube to the goal bin.
    if held:
        if hand_to_bin_xy > 0.03:
            # Lift first so the cube clears the source bin wall, then translate.
            if cube[2] < 0.12:
                return _out([hand[0], hand[1], SAFE_Z], 1.0)
            return _out([BIN[0], BIN[1], SAFE_Z], 1.0)
        # Above the bin: lower, then release.
        if hand[2] > RELEASE_Z + 0.02:
            return _out([BIN[0], BIN[1], RELEASE_Z], 1.0)
        return _out([BIN[0], BIN[1], RELEASE_Z], -1.0)

    # Phase B: cube is already in the goal bin -> open and back off upward.
    if cube_to_bin_xy < 0.06 and cube[2] < 0.08:
        return _out([hand[0], hand[1], max(hand[2], 0.15)], -1.0)

    # Phase C: currently closing on the cube; keep squeezing in place.
    if 0 < streak < GRASP_STEPS and near_hand:
        return _out(grasp_pt, 1.0)

    # Phase D: grasp failed (closed but cube not with the hand) -> reopen above cube.
    if streak > 0 and not near_hand:
        return _out([grasp_pt[0], grasp_pt[1], grasp_pt[2] + 0.12], -1.0)

    # Phase E: approach the cube.
    if d_xy > 0.02:
        # Travel high when far, start descending once roughly aligned.
        z = grasp_pt[2] + (0.12 if d_xy > 0.05 else 0.06)
        z = max(z, min(hand[2], SAFE_Z)) if d_xy > 0.08 else z
        return _out([grasp_pt[0], grasp_pt[1], z], -1.0)

    if hand[2] - grasp_pt[2] > 0.015:
        # Aligned in xy: descend onto the cube with the gripper open.
        return _out([grasp_pt[0], grasp_pt[1], grasp_pt[2] - 0.005], -1.0)

    # At the cube: start closing.
    return _out(grasp_pt, 1.0)
