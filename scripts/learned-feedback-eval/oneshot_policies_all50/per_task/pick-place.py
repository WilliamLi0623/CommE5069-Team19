import math
import re
import numpy as np

_NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _vec(s):
    """Parse a stringified float array/scalar into a numpy array."""
    if isinstance(s, (list, tuple, np.ndarray)):
        return np.asarray(s, dtype=float).ravel()
    return np.array([float(v) for v in _NUM.findall(str(s))], dtype=float)


def _state(obs):
    hand = _vec(obs["hand_pos"])[:3]
    puck = _vec(obs["puck_pos"])[:3]
    goal = _vec(obs["goal_pos"])[:3]
    grip = _vec(obs.get("gripper_distance_apart", "1.0"))
    grip = float(grip[0]) if grip.size else 1.0
    return hand, puck, goal, grip


def _trailing_close_steps(history):
    """Number of consecutive most-recent actions that commanded a closed gripper."""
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


def _out(target, grip):
    t = np.clip(np.asarray(target, dtype=float), -1.0, 1.0)
    return [float(t[0]), float(t[1]), float(t[2]), float(np.clip(grip, -1.0, 1.0))]


def act(obs: dict, step: int, history: list) -> list:
    hand, puck, goal, grip = _state(obs)

    # Grasp point: slight offset matching the Meta-World scripted pick-place policy.
    grasp = puck + np.array([-0.005, 0.0, 0.0])
    d_xy = float(np.linalg.norm(hand[:2] - grasp[:2]))
    d_z = float(hand[2] - grasp[2])
    d_3d = float(np.linalg.norm(hand - puck))

    closing = _trailing_close_steps(history)
    gripper_engaged = closing >= 2 and (grip < 0.85 or closing >= 4)
    puck_in_hand = d_xy < 0.04 and d_3d < 0.07

    # Phase 4: carry. Puck is held, so move the hand such that the puck reaches the goal.
    if gripper_engaged and puck_in_hand:
        offset = hand - puck
        # Keep offset sane in case of noisy readings.
        offset = np.clip(offset, [-0.03, -0.03, -0.01], [0.03, 0.03, 0.06])
        target = goal + offset
        # If puck is still on the table, bias upward first to avoid dragging.
        if puck[2] < 0.04:
            target = np.array([
                hand[0] + 0.5 * (target[0] - hand[0]),
                hand[1] + 0.5 * (target[1] - hand[1]),
                max(target[2], hand[2] + 0.08),
            ])
        return _out(target, 1.0)

    # Gripper closed but puck not held: grasp failed, reopen and re-approach.
    if closing >= 3 and not puck_in_hand:
        target = np.array([grasp[0], grasp[1], grasp[2] + 0.08])
        return _out(target, -1.0)

    # Phase 1: align above the puck in xy (descend partially when close).
    if d_xy > 0.02:
        z_hover = grasp[2] + (0.10 if d_xy > 0.05 else 0.04)
        target = np.array([grasp[0], grasp[1], z_hover])
        return _out(target, -1.0)

    # Phase 2: descend onto the puck with the gripper open.
    if d_z > 0.025 and closing == 0:
        target = np.array([grasp[0], grasp[1], grasp[2] - 0.01])
        return _out(target, -1.0)

    # Phase 3: close the gripper around the puck while holding position.
    target = np.array([grasp[0], grasp[1], grasp[2] - 0.005])
    return _out(target, 1.0)
