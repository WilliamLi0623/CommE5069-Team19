import math
import re
import numpy as np

# Grasp point relative to the reported peg position (handle of the peg).
GRASP_OFFSET = np.array([-0.02, 0.0, 0.035])
HOVER_DZ = 0.05        # approach height above the grasp point
XY_TOL = 0.02          # xy alignment tolerance before descending
Z_TOL = 0.012          # z tolerance before closing the gripper
HOLD_STEPS = 3         # steps to squeeze before pulling
PULL_DX = 0.15         # lead distance in +x while pulling
KEEP_GRASP_TOL = 0.06  # max hand-to-grasp distance to consider grasp held

_NUM_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _vec(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return np.asarray(value, dtype=float).ravel()
    return np.array([float(t) for t in _NUM_RE.findall(str(value))], dtype=float)


def _parse(obs):
    hand = _vec(obs.get("hand_pos", "[0 0.6 0.2]"))[:3]
    peg = _vec(obs.get("peg_pos", "[0 0.6 0.13]"))[:3]
    return hand, peg


def _trailing_closed(history):
    """Count consecutive most-recent steps where the gripper was commanded closed."""
    n = 0
    for entry in reversed(history):
        try:
            action = entry[1]
            g = float(action[3])
        except Exception:
            break
        if g > 0.0:
            n += 1
        else:
            break
    return n


def _clip_action(target, grip):
    out = [float(np.clip(v, -1.0, 1.0)) for v in target[:3]]
    out.append(float(np.clip(grip, -1.0, 1.0)))
    return out


def act(obs: dict, step: int, history: list) -> list:
    hand, peg = _parse(obs)
    grasp = peg + GRASP_OFFSET

    d_xy = float(np.linalg.norm(hand[:2] - grasp[:2]))
    d_z = float(abs(hand[2] - grasp[2]))
    d_3d = float(np.linalg.norm(hand - grasp))

    closed = _trailing_closed(history)

    # Phase 3/4: gripper already closed and the peg is still in hand.
    if closed > 0 and d_3d < KEEP_GRASP_TOL:
        if closed < HOLD_STEPS:
            # Squeeze in place so the fingers settle on the peg.
            return _clip_action(grasp, 1.0)
        # Pull the peg out along +x, keeping y and z at the grasp line.
        target = np.array([hand[0] + PULL_DX, grasp[1], grasp[2]])
        return _clip_action(target, 1.0)

    # Phase 1: align in xy above the grasp point with the gripper open.
    if d_xy > XY_TOL:
        hover_z = grasp[2] + HOVER_DZ
        # If still low and far away, rise first to avoid hitting the box.
        if hand[2] < grasp[2] + 0.5 * HOVER_DZ and d_xy > 2.0 * XY_TOL:
            target = np.array([hand[0], hand[1], hover_z])
        else:
            target = np.array([grasp[0], grasp[1], hover_z])
        return _clip_action(target, -1.0)

    # Phase 2: descend to the grasp height with the gripper open.
    if d_z > Z_TOL:
        return _clip_action(grasp, -1.0)

    # At the grasp point: close the gripper.
    return _clip_action(grasp, 1.0)
