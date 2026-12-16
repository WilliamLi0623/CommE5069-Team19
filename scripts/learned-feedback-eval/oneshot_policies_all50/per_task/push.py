import math
import re
import numpy as np

_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

def _parse(v):
    """Parse a stringified float array/scalar into a numpy array."""
    if isinstance(v, (list, tuple, np.ndarray)):
        return np.asarray(v, dtype=float)
    if isinstance(v, (int, float)):
        return np.array([float(v)])
    return np.array([float(x) for x in _FLOAT_RE.findall(str(v))], dtype=float)

def _get(obs, key, default):
    try:
        arr = _parse(obs[key])
        if arr.size >= 3:
            return arr[:3]
    except Exception:
        pass
    return np.asarray(default, dtype=float)

def _closed_streak(history):
    """Number of consecutive most-recent steps where the gripper was commanded closed."""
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

def _clip(target, grip):
    out = [float(np.clip(t, -1.0, 1.0)) for t in target]
    out.append(float(np.clip(grip, -1.0, 1.0)))
    return out

def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos", [0.0, 0.6, 0.2])
    puck = _get(obs, "puck_pos", [0.0, 0.6, 0.02])
    goal = _get(obs, "goal_pos", [0.0, 0.8, 0.02])

    # Small x offset so fingers center on the puck (as in the Meta-World scripted policy).
    grasp_pt = puck + np.array([-0.005, 0.0, 0.0])

    dxy = float(np.linalg.norm(hand[:2] - grasp_pt[:2]))
    dz = float(hand[2] - grasp_pt[2])
    d3 = float(np.linalg.norm(hand - puck))
    streak = _closed_streak(history)

    # Phase 3/4: gripper already closed and puck still in hand -> carry to goal.
    if streak > 0 and d3 < 0.06:
        if streak < 2:
            # Hold position briefly so the fingers close around the puck.
            target = np.array([grasp_pt[0], grasp_pt[1], grasp_pt[2] + 0.01])
            return _clip(target, 1.0)
        # Carry toward goal, keeping the puck on/near the table.
        to_goal = goal[:2] - puck[:2]
        dist_goal = float(np.linalg.norm(to_goal))
        target_xy = goal[:2]
        if dist_goal > 0.03:
            # Slight overshoot to counter P-controller lag.
            target_xy = goal[:2] + 0.15 * to_goal
        target = np.array([target_xy[0], target_xy[1], goal[2] + 0.01])
        return _clip(target, 1.0)

    # Phase 1: move above the puck (lower when close in xy to save time).
    if dxy > 0.02:
        z = grasp_pt[2] + (0.10 if dxy > 0.05 else 0.05)
        # Do not dip toward the table while far away in xy.
        z = max(z, min(hand[2], grasp_pt[2] + 0.10)) if dxy > 0.05 else z
        target = np.array([grasp_pt[0], grasp_pt[1], z])
        return _clip(target, -1.0)

    # Phase 2: descend onto the puck with the gripper open.
    if dz > 0.04:
        target = np.array([grasp_pt[0], grasp_pt[1], grasp_pt[2] + 0.01])
        return _clip(target, -1.0)

    # Aligned and low: close the gripper (start of grasp).
    target = np.array([grasp_pt[0], grasp_pt[1], grasp_pt[2] + 0.01])
    return _clip(target, 1.0)
