import math
import re
import numpy as np

# Plate-slide-back: the plate starts deeper in the workspace (larger y) and
# must be slid back toward the robot (smaller y), to a goal near y ~= 0.6.
# Strategy: hover over the near edge of the plate, press down onto it, then
# drag it toward the robot along -y. Each phase is decided from the current
# observation, so the policy is stateless and recovers on its own.

GOAL_Y = 0.60          # approximate goal y for the plate
EDGE_OFFSET_Y = -0.065 # contact point relative to plate center (near edge)
PRESS_DZ = 0.025       # hand height above plate center while dragging
HOVER_DZ = 0.10        # hover height above the plate during approach
XY_TOL = 0.015
Z_TOL = 0.03
DRAG_STEP = 0.15       # how far ahead to set the target while dragging


def _parse_vec(s):
    if isinstance(s, (list, tuple, np.ndarray)):
        return np.asarray(s, dtype=float).ravel()
    nums = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", str(s))
    return np.array([float(n) for n in nums], dtype=float)


def _get(obs, keys, default):
    for k in keys:
        if k in obs:
            v = _parse_vec(obs[k])
            if v.size >= 3:
                return v[:3]
    return np.array(default, dtype=float)


def _clip(a):
    return [float(np.clip(v, -1.0, 1.0)) for v in a]


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, ["hand_pos", "hand"], [0.0, 0.6, 0.2])
    puck = _get(obs, ["puck_pos", "plate_pos", "obj_pos"], [0.0, 0.75, 0.015])
    grip = -1.0

    contact = puck + np.array([0.0, EDGE_OFFSET_Y, PRESS_DZ])

    # Done: plate has reached the goal region, so hold position.
    if puck[1] <= GOAL_Y + 0.005:
        target = np.array([hand[0], hand[1], hand[2]])
        return _clip([target[0], target[1], target[2], grip])

    xy_err = math.hypot(hand[0] - contact[0], hand[1] - contact[1])

    # Phase 1: move above the contact point. Approach high when far away,
    # descend progressively as the hand gets close in xy.
    if xy_err > XY_TOL:
        if xy_err > 0.05 and hand[2] < contact[2] + 0.05:
            z = contact[2] + HOVER_DZ   # lift first to avoid hitting the plate
        elif xy_err > 0.05:
            z = max(contact[2] + 0.04, min(hand[2], contact[2] + HOVER_DZ))
        else:
            z = contact[2] + 0.04
        target = np.array([contact[0], contact[1], z])
        return _clip([target[0], target[1], target[2], grip])

    # Phase 2: descend onto the plate.
    if abs(hand[2] - contact[2]) > Z_TOL:
        target = contact.copy()
        return _clip([target[0], target[1], target[2], grip])

    # Phase 3: drag the plate toward the robot (-y) while keeping contact.
    remaining = puck[1] - GOAL_Y
    lead = min(DRAG_STEP, remaining + 0.03)
    target = np.array([
        puck[0] + 0.5 * (puck[0] - hand[0]) * 0.0 + (contact[0] - hand[0]) * 0.5 + hand[0] * 0.0 + hand[0] * 1.0 - hand[0] + contact[0] * 0.0 + hand[0] * 0.0 + (hand[0]),
        hand[1] - lead,
        contact[2] - 0.005,
    ])
    # Keep x aligned with the plate center to avoid sliding off sideways.
    target[0] = 0.7 * puck[0] + 0.3 * hand[0]
    return _clip([target[0], target[1], target[2], grip])
