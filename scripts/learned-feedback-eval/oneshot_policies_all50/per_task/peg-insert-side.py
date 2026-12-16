import math
import re
import numpy as np


_NUM_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _vec(s):
    """Parse a stringified float array or scalar into a numpy array."""
    if isinstance(s, (list, tuple, np.ndarray)):
        return np.asarray(s, dtype=float)
    if isinstance(s, (int, float)):
        return np.array([float(s)])
    return np.array([float(v) for v in _NUM_RE.findall(str(s))], dtype=float)


def _parse(obs):
    return {
        "hand": _vec(obs.get("hand_pos", "[0 0.6 0.2]"))[:3],
        "grip": float(_vec(obs.get("gripper_distance_apart", "1.0"))[0]),
        "peg": _vec(obs.get("peg_pos", "[0 0.6 0.03]"))[:3],
        "goal": _vec(obs.get("goal_pos", "[-0.3 0.7 0.13]"))[:3],
    }


def _count_recent_close(history, n=4):
    """Count consecutive most-recent steps where the gripper was commanded closed."""
    c = 0
    for _, a, _ in reversed(history[-n:]):
        try:
            if float(a[3]) > 0.3:
                c += 1
            else:
                break
        except Exception:
            break
    return c


def _lead(hand, target, gain=1.6, max_step=0.25):
    """Exaggerate the target along the error direction to speed up the P-controller."""
    err = target - hand
    d = err * gain
    n = np.linalg.norm(d)
    if n > max_step:
        d = d * (max_step / n)
    # Never lead past the target by more than a small margin on short moves.
    if np.linalg.norm(err) < 0.02:
        d = err
    return hand + d


def act(obs: dict, step: int, history: list) -> list:
    o = _parse(obs)
    hand, peg, goal, grip_dist = o["hand"], o["peg"], o["goal"], o["grip"]

    # Hand target at the hole: x beyond the hole opening, y from goal, z where the
    # grasped peg lines up with the hole.
    hole = np.array([-0.35, goal[1], 0.16])

    xy_err = np.linalg.norm(hand[:2] - peg[:2])
    z_err = abs(hand[2] - peg[2])
    grip = -1.0

    if xy_err > 0.04:
        # Phase 1: move above the peg (moderate hover height to save steps).
        hover = max(peg[2] + 0.12, 0.12)
        desired = np.array([peg[0], peg[1], hover])
        if xy_err < 0.08:
            desired[2] = min(hover, hand[2])
        grip = -1.0
        target = _lead(hand, desired)
    elif z_err > 0.025:
        # Phase 2: descend onto the peg with the gripper open.
        desired = peg.copy()
        grip = -1.0 if z_err > 0.05 else 1.0
        target = _lead(hand, desired, gain=1.3)
    else:
        closed_steps = _count_recent_close(history)
        if closed_steps < 2 and grip_dist > 0.35:
            # Phase 3: close the gripper in place before lifting.
            target = peg.copy()
            grip = 1.0
        elif np.linalg.norm(peg[1:] - hole[1:]) > 0.04:
            # Phase 4: lift and align with the hole axis (y, z) in front of it.
            desired = np.array([hole[0] + 0.5, hole[1], hole[2]])
            desired[0] = min(desired[0], hand[0])  # don't move away from the hole in x
            target = _lead(hand, desired, gain=1.5)
            grip = 1.0
        else:
            # Phase 5: push the peg sideways into the hole.
            desired = hole.copy()
            target = _lead(hand, desired, gain=1.5)
            target[1:] = hole[1:]  # hold alignment tightly while inserting
            grip = 1.0

    target = np.clip(target, -1.0, 1.0)
    return [float(target[0]), float(target[1]), float(target[2]), float(np.clip(grip, -1.0, 1.0))]
