import math
import re
import numpy as np


def _vec(s):
    return np.array([float(v) for v in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", str(s))])


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _circumcenter(p1, p2, p3):
    ax, ay = p1
    bx, by = p2
    cx, cy = p3
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-6:
        return None
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    return np.array([ux, uy])


def _hinge(door0, door, goal):
    # Geometric guess: on the perpendicular bisector of open->closed handle chord,
    # on the +y (wall) side.
    mid = 0.5 * (door0 + goal)
    chord = goal - door0
    L = np.linalg.norm(chord) + 1e-9
    perp = np.array([-chord[1], chord[0]]) / L
    if perp[1] < 0:
        perp = -perp
    guess = mid + perp * 0.42 * L
    # Refine with circumcenter once the door has actually rotated.
    if np.linalg.norm(door - door0) > 0.03:
        c = _circumcenter(door0, door, goal)
        if c is not None:
            r = np.linalg.norm(door - c)
            if 0.15 < r < 0.8 and np.linalg.norm(c - guess) < 0.3:
                return c
    return guess


def _targets(obs, door0):
    hand = _vec(obs["hand_pos"])
    door = _vec(obs["door_pos"])
    goal = _vec(obs["goal_pos"])
    h = _hinge(door0[:2], door[:2], goal[:2])
    rel = door[:2] - h
    r = max(np.linalg.norm(rel), 0.1)
    a_cur = math.atan2(rel[1], rel[0])
    a_goal = math.atan2(goal[1] - h[1], goal[0] - h[0])
    dang = _wrap(a_goal - a_cur)
    s = 1.0 if dang >= 0 else -1.0
    rc = r - 0.04  # contact on the door panel just inside the handle
    z = door[2]

    def pt(a, rad):
        return np.array([h[0] + rad * math.cos(a), h[1] + rad * math.sin(a), z])

    # Approach point: behind the door (opposite the closing direction).
    approach = pt(a_cur - s * 0.10 / rc, rc)
    # Push point: rotate ahead along the arc, overshoot the goal slightly.
    ahead = min(0.35, abs(dang) + 0.15)
    push = pt(a_cur + s * ahead, rc)
    return hand, approach, push


def act(obs: dict, step: int, history: list) -> list:
    door0 = _vec(history[0][0]["door_pos"]) if history else _vec(obs["door_pos"])

    # Engaged once the hand has ever reached the approach point.
    engaged = False
    for past_obs, _, _ in list(history) + [(obs, None, None)]:
        hand_p, appr_p, _ = _targets(past_obs, door0)
        if np.linalg.norm(hand_p - appr_p) < 0.05:
            engaged = True
            break

    hand, approach, push = _targets(obs, door0)
    if not engaged:
        # Move in the plane at a safe height first, then descend to handle level.
        if np.linalg.norm(hand[:2] - approach[:2]) > 0.05:
            target = np.array([approach[0], approach[1], max(hand[2], approach[2])])
        else:
            target = approach
    else:
        target = push

    target = np.clip(target, -1.0, 1.0)
    return [float(target[0]), float(target[1]), float(target[2]), 1.0]
