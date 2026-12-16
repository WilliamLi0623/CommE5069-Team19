import math
import re
import numpy as np

# Offsets taken from the Meta-World scripted dial-turn policy.
# dial_pos is a point on the dial's rim that moves as the dial turns.
GRASP_OFFSET = np.array([0.05, 0.02, 0.09])   # hand position just beside the rim point
PUSH_OFFSET = np.array([-0.08, 0.005, 0.0])   # push direction (tangential, -x)
SAFE_Z = 0.13                                 # travel height above the dial
XY_TOL = 0.02
Z_TOL = 0.02


def _parse_vec(s, n=3):
    """Parse a stringified numpy array like '[0.006 0.6   0.194]'."""
    if isinstance(s, (list, tuple, np.ndarray)):
        v = np.asarray(s, dtype=float).ravel()
    else:
        nums = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", str(s))
        v = np.array([float(x) for x in nums], dtype=float)
    if v.size < n:
        v = np.concatenate([v, np.zeros(n - v.size)])
    return v[:n]


def _get(obs, *keys):
    for k in keys:
        if k in obs:
            return _parse_vec(obs[k])
    for k, val in obs.items():
        if any(key.split("_")[0] in k for key in keys):
            return _parse_vec(val)
    return np.zeros(3)


def _overshoot(hand, target, factor=1.6, near=0.03):
    """Push the target past the goal when far away, so the P-controller
    keeps moving at full speed. Use the exact goal when close."""
    err = target - hand
    dist = float(np.linalg.norm(err))
    if dist < near:
        return target
    return hand + err * factor


def _desired(hand, dial):
    goal = dial + GRASP_OFFSET
    xy_err = float(np.linalg.norm(hand[:2] - goal[:2]))

    # Phase 1: fly to above the rim point, descending to a safe travel height.
    if xy_err > XY_TOL:
        tgt = np.array([goal[0], goal[1], max(SAFE_Z, goal[2] + 0.03)])
        if xy_err < 0.05:
            # Nearly over the dial: start lowering toward the push height.
            tgt[2] = goal[2] + 0.02
        return _overshoot(hand, tgt)

    # Phase 2: descend beside the rim point.
    if abs(hand[2] - goal[2]) > Z_TOL:
        tgt = goal.copy()
        return _overshoot(hand, tgt, factor=1.3, near=0.02)

    # Phase 3: push tangentially. The rim point moves with the dial,
    # so the target follows it and keeps the dial turning.
    return goal + PUSH_OFFSET


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos")
    dial = _get(obs, "dial_pos")

    # Once pushing has started, keep pushing even if the hand drifts
    # slightly in z, to avoid wasting steps re-descending.
    pushing = False
    if history:
        prev_obs = history[-1][0]
        try:
            ph = _get(prev_obs, "hand_pos")
            pd = _get(prev_obs, "dial_pos")
            pg = pd + GRASP_OFFSET
            pushing = (np.linalg.norm(ph[:2] - pg[:2]) < 0.04
                       and abs(ph[2] - pg[2]) < 0.03)
        except Exception:
            pushing = False

    goal = dial + GRASP_OFFSET
    if pushing and abs(hand[2] - goal[2]) < 0.03 and \
            np.linalg.norm(hand[:2] - goal[:2]) < 0.05:
        target = goal + PUSH_OFFSET
    else:
        target = _desired(hand, dial)

    # Never command the hand into the table.
    target[2] = max(target[2], 0.05)

    out = [float(np.clip(target[0], -1.0, 1.0)),
           float(np.clip(target[1], -1.0, 1.0)),
           float(np.clip(target[2], -1.0, 1.0)),
           1.0]  # gripper closed, matching the reference policy
    if any(math.isnan(v) for v in out):
        out = [float(hand[0]), float(hand[1]), float(hand[2]), 1.0]
    return out
