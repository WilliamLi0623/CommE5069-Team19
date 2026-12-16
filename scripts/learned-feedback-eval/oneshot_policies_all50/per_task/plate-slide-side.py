import math
import re
import numpy as np

# Plate-slide-side: push the plate in -x into a goal zone (about x in [-0.30, -0.25], y ~ 0.6).
# Strategy: move to the +x side of the plate, lower the closed gripper to table height,
# then sweep toward -x until the plate reaches the goal region.

PUSH_OFFSET_X = 0.07     # hand sits this far on +x side of plate center while pushing
SAFE_Z = 0.10            # clearance height when moving around the plate
PUSH_Z = 0.025           # hand height while pushing
PLATE_GOAL_X = -0.285    # desired final plate x
LEAD = 0.10              # how far ahead of the contact point to aim (speeds up the P-controller)
GRIP = 1.0               # keep fingers closed for a rigid pusher


def _parse(val):
    if isinstance(val, (list, tuple, np.ndarray)):
        return np.asarray(val, dtype=float).ravel()
    nums = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", str(val))
    return np.array([float(n) for n in nums], dtype=float)


def _get(obs, key, default):
    if key in obs:
        arr = _parse(obs[key])
        if arr.size >= 3:
            return arr[:3]
    return np.array(default, dtype=float)


def _clip(a):
    return [float(np.clip(v, -1.0, 1.0)) for v in a]


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos", [0.0, 0.6, 0.2])
    puck = _get(obs, "puck_pos", [0.0, 0.6, 0.015])

    behind = np.array([puck[0] + PUSH_OFFSET_X, puck[1], PUSH_Z])

    # Plate is already in the goal region: hold position just behind it.
    if puck[0] <= PLATE_GOAL_X + 0.005:
        return _clip([hand[0], hand[1], max(hand[2], PUSH_Z), GRIP])

    xy_err = math.hypot(hand[0] - behind[0], hand[1] - behind[1])
    low = hand[2] < PUSH_Z + 0.03

    # Phase 1: get to the +x side of the plate at a safe height.
    if xy_err > 0.02 and not low:
        # Only descend once we are clearly beside the plate (not above it).
        if hand[0] > puck[0] + PUSH_OFFSET_X - 0.015:
            z = PUSH_Z
        else:
            z = max(SAFE_Z, PUSH_Z)
        # Aim slightly past the target in x to move faster, without overshooting much.
        x = behind[0] + 0.01
        return _clip([x, behind[1], z, GRIP])

    # Phase 2: lower down beside the plate.
    if not low:
        return _clip([behind[0], behind[1], PUSH_Z - 0.01, GRIP])

    # Phase 3: push toward -x. If we drifted off the plate in y, correct.
    if abs(hand[1] - puck[1]) > 0.04 or hand[0] < puck[0] + 0.02:
        # Lost contact geometry: back off, go up and re-approach.
        return _clip([behind[0] + 0.02, puck[1], SAFE_Z, GRIP])

    final_hand_x = PLATE_GOAL_X + PUSH_OFFSET_X
    remaining = puck[0] - PLATE_GOAL_X
    lead = min(LEAD, max(0.02, remaining))
    x = max(hand[0] - lead, final_hand_x - 0.01)
    y = puck[1] + 0.5 * (0.6 - puck[1])  # nudge plate back toward the zone centerline
    return _clip([x, y, PUSH_Z - 0.005, GRIP])
