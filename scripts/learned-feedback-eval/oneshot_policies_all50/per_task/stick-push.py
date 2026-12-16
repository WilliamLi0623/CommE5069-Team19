import math
import re
import numpy as np


def _vec(v):
    """Parse a stringified float array/scalar such as '[0.006 0.6   0.194]'."""
    if isinstance(v, (list, tuple, np.ndarray)):
        return np.asarray(v, dtype=float).ravel()
    nums = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", str(v))
    return np.array([float(n) for n in nums], dtype=float)


def _parse(obs):
    hand = _vec(obs.get("hand_pos", [0.0, 0.6, 0.2]))[:3]
    stick = _vec(obs.get("stick_pos", [0.0, 0.6, 0.02]))[:3]
    thermos = _vec(obs.get("obj_pos", [0.2, 0.6, 0.13]))[:3]
    goal = _vec(obs.get("goal_pos", [0.4, 0.6, 0.13]))[:3]
    return hand, stick, thermos, goal


GRIP_OFFSET = np.array([0.015, 0.0, 0.03])  # grasp point relative to stick_pos
OPEN, CLOSE = -1.0, 1.0


def _closed_steps(history):
    """Count consecutive most-recent steps in which the gripper was commanded closed."""
    n = 0
    for _, action, _ in reversed(history):
        try:
            g = float(action[3])
        except Exception:
            break
        if g > 0.5:
            n += 1
        else:
            break
    return n


def act(obs: dict, step: int, history: list) -> list[float]:
    hand, stick, thermos, goal = _parse(obs)
    grip = stick + GRIP_OFFSET
    xy_err = float(np.linalg.norm(hand[:2] - grip[:2]))
    z_err = abs(hand[2] - grip[2])
    closed = _closed_steps(history)
    lifted = stick[2] > 0.035

    if not lifted:
        if xy_err > 0.04 and closed == 0:
            # Approach above the stick; stay a little high to avoid knocking it.
            target = np.array([grip[0], grip[1], grip[2] + 0.06])
            gripper = OPEN
        elif (xy_err > 0.015 or z_err > 0.012) and closed == 0:
            # Fine alignment and descent onto the grasp point.
            target = grip.copy()
            gripper = OPEN
        elif closed < 2:
            # Close and hold position while the fingers wrap the stick.
            target = grip.copy()
            gripper = CLOSE
        else:
            # Grasp should be secure: begin lifting toward thermos height.
            target = np.array([hand[0], hand[1], thermos[2]])
            gripper = CLOSE
            if closed > 6 and stick[2] < 0.025:
                # Grasp failed (stick did not rise); reopen to retry.
                target = np.array([grip[0], grip[1], grip[2] + 0.03])
                gripper = OPEN
    else:
        gripper = CLOSE
        # Keep the stick aligned with the thermos in y, at thermos height.
        y_t = hand[1] + (thermos[1] - stick[1])
        z_t = hand[2] + (thermos[2] - stick[2])
        if abs(thermos[2] - stick[2]) > 0.04:
            # Finish lifting before translating forward.
            target = np.array([hand[0], y_t, z_t])
        else:
            # Push: advance the hand by the remaining thermos-to-goal distance.
            dx = goal[0] - thermos[0]
            x_t = hand[0] + float(np.clip(dx + 0.03, -0.15, 0.25))
            target = np.array([x_t, y_t, z_t])

    target = np.clip(target, -1.0, 1.0)
    return [float(target[0]), float(target[1]), float(target[2]), float(gripper)]
