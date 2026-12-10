"""Routing around obstacles learned from play: walls, blocked rises, sideways stops while travelling.

Moved unchanged from feedback_mw.py (refactor 2026-12-10); feedback_mw.py re-exports every name."""


import numpy as np

from .knowledge import AXES, CLEAR
from .state import _xy


WALL_CLEAR = 0.04     # plan constant: how far above the highest stuck hand to cross a learned wall



def walls(spec):
    return (spec.K.get("obstacles") or {}).get("walls") or []



def route(spec, s, wp):
    """Learned walls (analyze_mw.learn_walls) on the way to the waypoint: while the hand is not yet past a wall and
    the straight path to the waypoint would cross its face below its top, first rise straight up to above the
    highest stuck hand, then cross at that height; the waypoint itself only once past. The wall's width is not known (jams were seen only where play went),
    so the hand always goes over, never around. Shared by every family; the effector is the hand."""
    for w in walls(spec):
        i, sg = AXES.index(w["axis"]), (1.0 if w["dir"][0] == "+" else -1.0)
        over = w["top"] + WALL_CLEAR
        at_face = 0.0 if w.get("kind") == "carry" else w["depth"]
        if sg * (s.hand[i] - w["face"]) > w["depth"] + 0.03 or sg * (wp[i] - w["face"]) <= at_face:
            continue                                         # past it already, or not crossing it (for a wall the
                                                             # empty hand met, a waypoint within its depth is at the
                                                             # face, not beyond: coffee-pull's mug stands at the
                                                             # machine, 0.003 past the learned face, and the hand
                                                             # hovered over it all episode; a carried object's wall is
                                                             # still crossed - shelf-place's place point is just past
                                                             # the shelf's front)
        f = float(np.clip((w["face"] - s.hand[i]) / (wp[i] - s.hand[i]), 0, 1)) if wp[i] != s.hand[i] else 0.0
        if s.hand[2] + f * (wp[2] - s.hand[2]) >= over:
            continue                                         # the straight path crosses the face above it
        if s.hand[2] < over - 0.01:
            return np.array([s.hand[0], s.hand[1], over + 0.01]), w     # rise in place
        return np.array([wp[0], wp[1], max(over + 0.01, s.hand[2])]), w   # cross above it
    return wp, None



def carry_floor(traj):
    """Seen in this episode (not learned): carry / place steps where the hand was sent sideways (more than 0.06, more sideways
    than up/down) and the held object advanced < 4 mm that way, two in a row - the object is caught on something
    (bin-picking: dragged into the bin's side). -> the lowest height to carry at from then on: CLEAR above the
    highest hand in such a stall; None if no stall."""
    zs, run = [], 0
    for a, b in zip(traj or [], (traj or [])[1:]):
        d = None if b.action is None else np.asarray(b.action[:3], dtype=float) - a.state.hand
        ok = (d is not None and a.stage in ("carry", "place") and _xy(d) > 0.06 and _xy(d) > abs(d[2])
              and np.dot((b.state.obj - a.state.obj)[:2], d[:2]) / _xy(d) < 0.004)
        run = run + 1 if ok else 0
        if run >= 2:
            zs.append(float(b.state.hand[2]))
    return max(zs) + CLEAR if zs else None



def position_floor(traj):
    """Seen in this episode (not learned): positioning steps where the empty hand was sent sideways (more than 0.06,
    more sideways than up/down) and itself advanced < 4 mm that way, two in a row - the hand is caught on something
    on its way (door-unlock: pressed against the lock while heading for the far side of it). -> the lowest height to
    travel at from then on: CLEAR above the highest hand in such a stall; None if no stall."""
    zs, run = [], 0
    for a, b in zip(traj or [], (traj or [])[1:]):
        d = None if b.action is None else np.asarray(b.action[:3], dtype=float) - a.state.hand
        ok = (d is not None and a.stage == "position" and _xy(d) > 0.06 and _xy(d) > abs(d[2])
              and np.dot((b.state.hand - a.state.hand)[:2], d[:2]) / _xy(d) < 0.004)
        run = run + 1 if ok else 0
        if run >= 2:
            zs.append(float(b.state.hand[2]))
    return max(zs) + CLEAR if zs else None



def last_rise_block(traj):
    """Seen in this episode: the most recent place where two steps in a row sent the hand straight up (more than 0.03,
    less than 0.02 sideways) and it rose < 3 mm each time -> (that hand position, the unit x, y direction it had come
    in from), or None."""
    if not traj or len(traj) < 3:
        return None
    for i in range(len(traj) - 1, 1, -1):
        ok = True
        for a, b in ((traj[i - 2], traj[i - 1]), (traj[i - 1], traj[i])):
            if b.action is None:
                ok = False
                break
            d = np.asarray(b.action[:3], dtype=float) - a.state.hand
            if not (d[2] > 0.03 and _xy(d) < 0.02 and b.state.hand[2] - a.state.hand[2] < 0.003):
                ok = False
                break
        if ok:
            h = traj[i].state.hand
            back = next((r.state.hand for r in reversed(traj[:i]) if _xy(r.state.hand - h) > 0.05), None)
            if back is None:
                return None
            return h, (back - h)[:2] / _xy(back - h)
    return None



UNDER_CLEAR = 0.06    # plan constant: how far (x, y) from where the hand was blocked rising it backs out before rising



def rise_blocked(traj):
    """Seen in this episode: the last two steps sent the hand straight up (more than 0.03, less than 0.02 sideways) and
    it rose < 3 mm each time - it is under something (plate-slide seeds 1, 69: pushed past the plate, under the
    overhang at the target). -> where to back out to: 0.06 toward where the hand last was at least 0.05 away in x, y
    (the way it came in), at its current height; None if not blocked."""
    if not traj or len(traj) < 3:
        return None
    for a, b in zip(traj[-3:-1], traj[-2:]):
        if b.action is None:
            return None
        d = np.asarray(b.action[:3], dtype=float) - a.state.hand
        if not (d[2] > 0.03 and _xy(d) < 0.02 and b.state.hand[2] - a.state.hand[2] < 0.003):
            return None
    h = traj[-1].state.hand
    back = next((r.state.hand for r in reversed(traj[:-1]) if _xy(r.state.hand - h) > 0.05), None)
    if back is None:
        return None
    v = (back - h)[:2] / _xy(back - h)
    return np.array([h[0] + 0.06 * v[0], h[1] + 0.06 * v[1], h[2]])
