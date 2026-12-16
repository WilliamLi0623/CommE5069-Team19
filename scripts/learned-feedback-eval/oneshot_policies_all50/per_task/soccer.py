import math
import re
import numpy as np

# Geometry / tuning constants (meters)
SAFE_Z = 0.15        # travel height, clear of the ball (ball radius ~0.026)
PUSH_Z = 0.04        # hand height while pushing the ball
BEHIND = 0.08        # stand-off distance behind the ball before pushing
PUSH_LEAD = 0.12     # how far ahead of the ball to aim while pushing
ALIGN_TOL = 0.02     # xy tolerance for reaching the approach point
LAT_TOL = 0.04       # max lateral offset allowed while pushing
LOW_Z_TOL = 0.07     # hand counts as "low" below this height

X_LIM = (-0.5, 0.5)
Y_LIM = (0.35, 0.95)
Z_LIM = (0.03, 0.30)


def _parse(val):
    """Parse a stringified float array/scalar like '[0.006 0.6   0.194]'."""
    if isinstance(val, (list, tuple, np.ndarray)):
        return np.asarray(val, dtype=float)
    nums = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", str(val))
    return np.array([float(n) for n in nums], dtype=float)


def _clip_target(p):
    return [
        float(np.clip(p[0], *X_LIM)),
        float(np.clip(p[1], *Y_LIM)),
        float(np.clip(p[2], *Z_LIM)),
    ]


def act(obs: dict, step: int, history: list) -> list:
    hand = _parse(obs.get("hand_pos", "[0 0.6 0.2]"))[:3]
    ball = _parse(obs.get("ball_pos", "[0 0.6 0.03]"))[:3]
    goal = _parse(obs.get("goal_pos", "[0 0.8 0]"))[:3]

    # Push direction in the xy-plane: from ball toward goal.
    d = goal[:2] - ball[:2]
    dist_goal = float(np.linalg.norm(d))
    direction = d / dist_goal if dist_goal > 1e-6 else np.array([0.0, 1.0])
    perp = np.array([-direction[1], direction[0]])

    # Hand position relative to the ball, in the push frame.
    rel = hand[:2] - ball[:2]
    along = float(np.dot(rel, direction))  # negative = behind the ball
    lat = float(np.dot(rel, perp))         # sideways offset from the push line

    gripper = 1.0  # closed fingers form a compact pushing surface

    behind_ok = along < -0.015 and abs(lat) < LAT_TOL
    hand_low = hand[2] < LOW_Z_TOL

    if behind_ok and hand_low:
        # Push phase: aim ahead of the ball along the line to the goal,
        # cancelling any lateral drift so the ball stays on line.
        lead = min(PUSH_LEAD, dist_goal + 0.05)
        tgt_xy = ball[:2] + direction * lead - perp * lat
        return _clip_target([tgt_xy[0], tgt_xy[1], PUSH_Z]) + [gripper]

    # Reposition phase: go to a point behind the ball.
    approach_xy = ball[:2] - direction * BEHIND
    xy_err = float(np.linalg.norm(hand[:2] - approach_xy))

    if xy_err > ALIGN_TOL:
        # If the hand is low and near or in front of the ball, lift first
        # so it doesn't knock the ball while moving around it.
        near_ball = float(np.linalg.norm(rel)) < 0.10
        if hand_low and near_ball and along > -0.015:
            return _clip_target([hand[0], hand[1], SAFE_Z]) + [gripper]
        # Travel at safe height when far away; stay low if already behind.
        z = SAFE_Z if (not hand_low or along > -0.015) else PUSH_Z
        return _clip_target([approach_xy[0], approach_xy[1], z]) + [gripper]

    # Aligned behind the ball: descend to pushing height.
    return _clip_target([approach_xy[0], approach_xy[1], PUSH_Z]) + [gripper]
