import math
import re
import numpy as np

# Offset from the mug origin to the hand's grasp point, as in the Meta-World scripted policy.
GRASP_OFF = np.array([0.01, 0.0, 0.05])
XY_TOL = 0.02          # xy alignment needed before closing
Z_TOL = 0.02           # z alignment needed before closing
HOLD_TOL = 0.04        # mug still considered "in hand" within this xy distance
OPEN, CLOSE = -1.0, 0.6


def _vec(s):
    vals = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", str(s))
    return np.array([float(v) for v in vals], dtype=float)


def _parse(obs):
    hand = _vec(obs.get("hand_pos", "[0 0.6 0.2]"))[:3]
    mug = _vec(obs.get("mug_pos", "[0 0.6 0]"))[:3]
    goal = _vec(obs.get("goal_xy", "[0 0.75]"))[:2]
    return hand, mug, goal


def _aligned(hand, mug):
    g = mug + GRASP_OFF
    return (np.linalg.norm(hand[:2] - g[:2]) < XY_TOL
            and abs(hand[2] - g[2]) < Z_TOL)


def _in_hand(hand, mug):
    g = mug + GRASP_OFF
    return (np.linalg.norm(hand[:2] - g[:2]) < HOLD_TOL
            and abs(hand[2] - g[2]) < 0.04)


def _grasp_started(history):
    """Index of the first past step where the hand was aligned for grasping, else None."""
    for i, item in enumerate(history):
        try:
            h, m, _ = _parse(item[0])
        except Exception:
            continue
        if _aligned(h, m):
            return i
    return None


def _clip(a):
    return [float(np.clip(v, -1.0, 1.0)) for v in a]


def act(obs: dict, step: int, history: list) -> list[float]:
    hand, mug, goal = _parse(obs)
    grasp = mug + GRASP_OFF
    dxy = float(np.linalg.norm(hand[:2] - grasp[:2]))

    start = _grasp_started(history)
    holding = _in_hand(hand, mug)

    # Phase 3: mug is grasped. Slide it to the goal at constant height.
    if start is not None and holding:
        if len(history) - start < 2:
            # Give the fingers a step to close before moving.
            return _clip([grasp[0], grasp[1], grasp[2], CLOSE])
        tgt_xy = goal + GRASP_OFF[:2]
        # Overshoot slightly along the push direction to counter P-controller lag.
        d = tgt_xy - hand[:2]
        n = np.linalg.norm(d)
        if n > 1e-6:
            tgt_xy = tgt_xy + 0.02 * d / n
        return _clip([tgt_xy[0], tgt_xy[1], grasp[2], CLOSE])

    # Phase 2: aligned this step. Start closing in place.
    if _aligned(hand, mug):
        return _clip([grasp[0], grasp[1], grasp[2], CLOSE])

    # Phase 1: approach. Descend while travelling, staying high when far
    # from the mug so the fingers clear its rim.
    z_extra = float(np.clip((dxy - 0.03) * 1.0, 0.0, 0.1))
    tgt_z = grasp[2] + z_extra
    return _clip([grasp[0], grasp[1], tgt_z, OPEN])
