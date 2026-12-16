import math
import re
import numpy as np

# Meta-World reach-wall-v2: a thin wall stands between the start pose and the goal.
# Approximate wall geometry in world coordinates (from the standard XML layout).
WALL_X_MIN, WALL_X_MAX = -0.10, 0.30
WALL_Y_MIN, WALL_Y_MAX = 0.65, 0.80
WALL_TOP = 0.12            # top surface of the wall
SAFE_Z = 0.30              # cruise height that clears the wall with margin
CLEAR_MARGIN = 0.04        # extra y margin before descending past the wall


def _parse(val, n=3):
    """Parse a stringified float array/scalar into a numpy array."""
    if isinstance(val, (list, tuple, np.ndarray)):
        arr = np.asarray(val, dtype=float).flatten()
    else:
        nums = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", str(val))
        arr = np.array([float(x) for x in nums], dtype=float)
    if arr.size < n:
        arr = np.concatenate([arr, np.zeros(n - arr.size)])
    return arr[:n]


def _in_wall_xy(x, y, margin=0.0):
    return (WALL_X_MIN - margin <= x <= WALL_X_MAX + margin and
            WALL_Y_MIN - margin <= y <= WALL_Y_MAX + margin)


def _path_crosses_wall(hand, goal):
    """True if a straight xy path from hand to goal passes through the wall band."""
    lo, hi = sorted([hand[1], goal[1]])
    if hi < WALL_Y_MIN - CLEAR_MARGIN or lo > WALL_Y_MAX + CLEAR_MARGIN:
        return False
    # x at the wall's y-band along the straight line
    for yb in (WALL_Y_MIN, WALL_Y_MAX):
        if abs(goal[1] - hand[1]) < 1e-6:
            xb = hand[0]
        else:
            t = (yb - hand[1]) / (goal[1] - hand[1])
            t = min(max(t, 0.0), 1.0)
            xb = hand[0] + t * (goal[0] - hand[0])
        if WALL_X_MIN - CLEAR_MARGIN <= xb <= WALL_X_MAX + CLEAR_MARGIN:
            return True
    return False


def _clip(v):
    return [float(min(1.0, max(-1.0, x))) for x in v]


def act(obs: dict, step: int, history: list) -> list[float]:
    hand = _parse(obs.get("hand_pos", "[0 0.6 0.2]"))
    goal = _parse(obs.get("goal_pos", "[0 0.9 0.1]"))
    gripper = -1.0  # keep the gripper open; grasping is irrelevant for reaching

    # Already close: hold exactly at the goal.
    if np.linalg.norm(hand - goal) < 0.02:
        return _clip([goal[0], goal[1], goal[2], gripper])

    # If the direct route doesn't intersect the wall, go straight to the goal.
    if not _path_crosses_wall(hand, goal) and not _in_wall_xy(hand[0], hand[1], 0.02):
        return _clip([goal[0], goal[1], goal[2], gripper])

    beyond_wall = (hand[1] > WALL_Y_MAX + CLEAR_MARGIN) if goal[1] > WALL_Y_MAX \
        else (hand[1] < WALL_Y_MIN - CLEAR_MARGIN)

    # Phase 3: past the wall in y -> descend to the goal.
    if beyond_wall:
        return _clip([goal[0], goal[1], goal[2], gripper])

    # Phase 1: too low to clear the wall.
    if hand[2] < WALL_TOP + 0.08:
        if _in_wall_xy(hand[0], hand[1], 0.03):
            # Directly over/inside the wall footprint: rise straight up.
            return _clip([hand[0], hand[1], SAFE_Z, gripper])
        # Still in front of the wall: climb while sliding in x toward goal,
        # advancing in y only up to the near face of the wall.
        if goal[1] > hand[1]:
            y_t = min(goal[1], WALL_Y_MIN - CLEAR_MARGIN)
        else:
            y_t = max(goal[1], WALL_Y_MAX + CLEAR_MARGIN)
        return _clip([goal[0], y_t, SAFE_Z, gripper])

    # Phase 2: high enough -> traverse over the wall at cruise height.
    return _clip([goal[0], goal[1], SAFE_Z, gripper])
