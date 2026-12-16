import math
import re
import numpy as np

_NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _arr(s):
    """Parse a stringified float array or scalar into a numpy array."""
    if isinstance(s, (list, tuple, np.ndarray)):
        return np.asarray(s, dtype=float).ravel()
    if isinstance(s, (int, float)):
        return np.array([float(s)])
    return np.array([float(v) for v in _NUM.findall(str(s))], dtype=float)


def _parse(obs):
    hand = _arr(obs.get("hand_pos", "[0 0.6 0.2]"))[:3]
    ball = _arr(obs.get("ball_pos", "[0 0.6 0.03]"))[:3]
    hx = _arr(obs.get("hoop_x", "0.0"))[0]
    hyz = _arr(obs.get("hoop_yz", "[0.85 0.25]"))
    hoop = np.array([hx, hyz[0], hyz[1]])
    return hand, ball, hoop


def _trailing_closed(history):
    """Count consecutive most-recent actions that commanded a closed gripper."""
    n = 0
    for item in reversed(history):
        try:
            a = item[1]
            if float(a[3]) > 0.0:
                n += 1
            else:
                break
        except Exception:
            break
    return n


def _out(pos, grip):
    p = [float(np.clip(v, -1.0, 1.0)) for v in pos]
    return p + [float(np.clip(grip, -1.0, 1.0))]


def act(obs: dict, step: int, history: list) -> list:
    hand, ball, hoop = _parse(obs)
    closed_n = _trailing_closed(history)

    carry_z = hoop[2] + 0.12      # travel height, clears the rim
    drop_z = hoop[2] + 0.04       # release height just above hoop center
    grasp_target = ball + np.array([0.0, 0.0, 0.005])

    hand_ball_xy = np.linalg.norm(hand[:2] - ball[:2])
    hand_ball_3d = np.linalg.norm(hand - ball)
    ball_hoop_xy = np.linalg.norm(ball[:2] - hoop[:2])
    ball_hoop_3d = np.linalg.norm(ball - hoop)

    # Success region: ball near hoop center -> release and hold still.
    if ball_hoop_3d < 0.06:
        return _out([hand[0], hand[1], hand[2]], -1.0)

    holding = closed_n >= 2 and hand_ball_3d < 0.06

    if holding:
        # Lift straight up first if still low.
        if ball[2] < carry_z - 0.04 and ball_hoop_xy > 0.03:
            return _out([hand[0], hand[1], carry_z], 1.0)
        # Travel above hoop at carry height.
        if ball_hoop_xy > 0.02:
            off = hand[:2] - ball[:2]  # compensate hand/ball offset
            tgt = hoop[:2] + off
            return _out([tgt[0], tgt[1], carry_z], 1.0)
        # Descend into hoop, then release once close.
        off = hand - ball
        tgt = np.array([hoop[0], hoop[1], drop_z]) + off
        if ball[2] - hoop[2] < 0.06:
            return _out(tgt, -1.0)
        return _out(tgt, 1.0)

    # Not holding: approach and grasp the ball.
    if hand_ball_xy > 0.02:
        # Move above the ball with gripper open; rise first if too low.
        z = max(ball[2] + 0.10, 0.12)
        if hand[2] < ball[2] + 0.05 and hand_ball_xy > 0.05:
            return _out([hand[0], hand[1], z], -1.0)
        return _out([ball[0], ball[1], z], -1.0)

    if hand[2] - grasp_target[2] > 0.02 and closed_n == 0:
        # Descend onto the ball, still open.
        return _out(grasp_target, -1.0)

    # At the ball: close and hold position until grip settles.
    return _out(grasp_target, 1.0)
