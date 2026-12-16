import math
import re
import numpy as np

# Grasp point offset relative to the reported wrench (handle) position.
GRASP_OFFSET = np.array([0.01, -0.01, 0.01])
HOVER_HEIGHT = 0.10      # height above grasp point used for approach
XY_TOL = 0.02            # xy alignment tolerance before descending
Z_TOL = 0.03             # z tolerance before closing gripper
CLOSE_STEPS = 2          # steps to hold closed before lifting
LIFT_Z = 0.40            # absolute lift target height


def _parse(val):
    nums = re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+(?:[eE][-+]?\d+)?", str(val))
    arr = np.array([float(n) for n in nums], dtype=float)
    return arr


def _get(obs):
    hand = _parse(obs.get("hand_pos", "[0 0.4 0.2]"))[:3]
    wrench = _parse(obs.get("wrench_pos", "[0 0.6 0.02]"))[:3]
    peg = _parse(obs.get("peg_pos", "[0 0.6 0.17]"))[:3]
    g = _parse(obs.get("gripper", "1.0"))
    grip = float(g[0]) if g.size else 1.0
    return hand, wrench, peg, grip


def _clip(a):
    return [float(np.clip(v, -1.0, 1.0)) for v in a]


def _count_recent_closed(history):
    """Count consecutive most-recent steps where the gripper was commanded closed
    while the hand was near the grasp point."""
    n = 0
    for past_obs, past_act, _ in reversed(history):
        if past_act is None or len(past_act) < 4 or past_act[3] <= 0.0:
            break
        try:
            hand, wrench, _, _ = _get(past_obs)
        except Exception:
            break
        target = wrench + GRASP_OFFSET
        if np.linalg.norm(hand[:2] - target[:2]) > 0.04:
            break
        n += 1
    return n


def act(obs: dict, step: int, history: list) -> list:
    hand, wrench, peg, grip = _get(obs)
    target = wrench + GRASP_OFFSET
    xy_err = float(np.linalg.norm(hand[:2] - target[:2]))
    z_err = abs(float(hand[2] - target[2]))

    closed_count = _count_recent_closed(history)
    lifted = wrench[2] > 0.06  # wrench has left its resting height

    # Phase 3: wrench grasped (held closed long enough or already rising): lift.
    if closed_count >= CLOSE_STEPS or (closed_count >= 1 and lifted):
        if xy_err < 0.05:
            goal = np.array([target[0], target[1], LIFT_Z])
            return _clip([goal[0], goal[1], goal[2], 1.0])

    # Phase 2: aligned in xy and at grasp height: close gripper and hold.
    if xy_err <= XY_TOL and z_err <= Z_TOL:
        return _clip([target[0], target[1], target[2], 1.0])

    # Phase 1b: aligned in xy, descend onto handle with gripper open.
    if xy_err <= XY_TOL:
        return _clip([target[0], target[1], target[2], -1.0])

    # Phase 1a: move above the handle with gripper open.
    # If hand is low (e.g. after a failed grasp), rise before moving laterally.
    hover_z = target[2] + HOVER_HEIGHT
    if hand[2] < target[2] + 0.04 and xy_err > 0.05:
        return _clip([hand[0], hand[1], hover_z, -1.0])
    return _clip([target[0], target[1], hover_z, -1.0])
