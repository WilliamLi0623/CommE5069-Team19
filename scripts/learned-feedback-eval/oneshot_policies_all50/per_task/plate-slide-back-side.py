import math
import re
import numpy as np

# Plate starts near the side cabinet (negative x) and must be slid
# toward the centre goal region (x roughly in [-0.05, 0.15], y = 0.6).
BEHIND_DX = -0.055       # hand sits this far on the -x side of the plate centre
PUSH_Z = 0.035           # hand height while pushing
HOVER_Z = 0.12           # safe height while repositioning
GOAL_X = 0.05            # assumed goal x (middle of goal range)
PUSH_LEAD = 0.08         # how far ahead of current position to command
XY_TOL = 0.015
Z_TOL = 0.02


def _vec(s):
    if isinstance(s, (list, tuple, np.ndarray)):
        return np.array(s, dtype=float)
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(s))
    return np.array([float(n) for n in nums], dtype=float)


def _clip(a):
    return [float(np.clip(v, -1.0, 1.0)) for v in a]


def _goal_x(obs):
    for k in ("goal_pos", "goal"):
        if k in obs:
            g = _vec(obs[k])
            if g.size >= 1:
                return float(g[0])
    return GOAL_X


def _reward_says_stop(history, puck_x):
    # Stop pushing if reward has clearly started falling after progress.
    if len(history) < 3 or puck_x < -0.06:
        return False
    rewards = [float(h[2]) for h in history]
    best = max(rewards)
    return best > 0 and rewards[-1] < best - 0.05 * abs(best) - 1e-6


def act(obs: dict, step: int, history: list) -> list:
    hand = _vec(obs.get("hand_pos", "[0 0.6 0.2]"))[:3]
    puck = _vec(obs.get("puck_pos", "[-0.15 0.6 0.015]"))[:3]
    gx = _goal_x(obs)
    grip = 1.0  # closed fist gives a compact pushing surface

    behind = np.array([puck[0] + BEHIND_DX, puck[1], PUSH_Z])
    target_puck_x = gx

    # Done (or overshooting): hold position just behind the plate.
    if puck[0] >= target_puck_x - 0.005 or _reward_says_stop(history, puck[0]):
        hold = np.array([hand[0], hand[1], max(hand[2], PUSH_Z)])
        if hand[0] > puck[0] + BEHIND_DX + 0.01:
            hold[0] = puck[0] + BEHIND_DX
        return _clip([hold[0], hold[1], hold[2], grip])

    xy_err = np.linalg.norm(hand[:2] - behind[:2])
    in_push_pose = (
        abs(hand[1] - puck[1]) < 0.025
        and hand[0] < puck[0] - 0.02
        and hand[2] < PUSH_Z + 0.03
    )

    if in_push_pose:
        # Push the plate along +x toward the goal, keeping y aligned.
        tx = min(hand[0] + PUSH_LEAD, target_puck_x + BEHIND_DX + 0.01)
        ty = puck[1] + 0.5 * (puck[1] - hand[1])
        return _clip([tx, ty, PUSH_Z, grip])

    if xy_err > XY_TOL:
        # Move to a point above and behind the plate.
        z = HOVER_Z if hand[2] < HOVER_Z - 0.03 and xy_err > 0.05 else max(
            PUSH_Z + 0.04, min(hand[2], HOVER_Z))
        if xy_err > 0.05:
            z = HOVER_Z
        return _clip([behind[0], behind[1], z, grip])

    if abs(hand[2] - PUSH_Z) > Z_TOL:
        # Descend behind the plate.
        return _clip([behind[0], behind[1], PUSH_Z, grip])

    # Aligned and low: begin pushing.
    return _clip([hand[0] + PUSH_LEAD, puck[1], PUSH_Z, grip])
