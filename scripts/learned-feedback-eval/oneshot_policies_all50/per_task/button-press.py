import math
import re
import numpy as np


def _parse(v):
    """Parse a stringified float array or scalar into a numpy array."""
    if isinstance(v, (list, tuple, np.ndarray)):
        return np.asarray(v, dtype=float).ravel()
    if isinstance(v, (int, float)):
        return np.array([float(v)])
    nums = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", str(v))
    return np.array([float(n) for n in nums], dtype=float)


def _get(obs, key, n=3):
    arr = _parse(obs.get(key, [0.0] * n))
    if arr.size < n:
        arr = np.concatenate([arr, np.zeros(n - arr.size)])
    return arr[:n]


ALIGN_TOL = 0.015     # x/z alignment tolerance before pushing (m)
PUSH_DEPTH = 0.20     # how far past the button face to aim along +y (m)
STALL_EPS = 0.002     # hand y movement considered "stalled" (m/step)


def _z_offset(history, button0):
    """Adaptive z offset: if the hand stalls in y short of the button while the
    button hasn't moved, assume we're hitting the housing and drop lower."""
    offset = 0.0
    stalls = 0
    prev_hand = None
    for o, _, _ in history:
        hand = _get(o, "hand_pos")
        btn = _get(o, "button_pos")
        if prev_hand is not None:
            dy = hand[1] - prev_hand[1]
            short = hand[1] < button0[1] - 0.12
            pushing = abs(hand[0] - btn[0]) < 0.03
            btn_still = abs(btn[1] - button0[1]) < 0.003
            if pushing and short and btn_still and dy < STALL_EPS:
                stalls += 1
                if stalls >= 3:
                    offset -= 0.02
                    stalls = 0
            else:
                stalls = 0
        prev_hand = hand
    return max(offset, -0.08)


def act(obs: dict, step: int, history: list) -> list:
    hand = _get(obs, "hand_pos")
    button = _get(obs, "button_pos")

    # Initial button position (button travels +y when pressed).
    button0 = _get(history[0][0], "button_pos") if history else button.copy()

    z_off = _z_offset(history, button0)
    target_x = button0[0]
    target_z = button0[2] + z_off

    xz_err = math.hypot(hand[0] - target_x, hand[2] - target_z)

    # Latch into push phase once aligned, so small drift during pushing
    # doesn't pull the hand back out.
    pushing = False
    for o, _, _ in history:
        h = _get(o, "hand_pos")
        if math.hypot(h[0] - target_x, h[2] - target_z) < ALIGN_TOL:
            pushing = True
            break
    if xz_err < ALIGN_TOL:
        pushing = True
    if xz_err > 0.05:
        pushing = False  # badly misaligned (e.g. after z adjustment): realign

    if not pushing:
        # Stay in front of the button (keep y well short of it) while aligning.
        safe_y = min(hand[1], button0[1] - 0.12)
        target = np.array([target_x, safe_y, target_z])
    else:
        target = np.array([target_x, button0[1] + PUSH_DEPTH, target_z])

    target = np.clip(target, -1.0, 1.0)
    gripper = 1.0  # keep fingers closed to present a compact pusher
    return [float(target[0]), float(target[1]), float(target[2]), gripper]
