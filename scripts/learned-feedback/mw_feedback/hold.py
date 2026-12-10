"""Gripper reading and the hold check (grasp families): is the object held, did it rise with the hand.

Moved unchanged from feedback_mw.py (refactor 2026-12-10); feedback_mw.py re-exports every name."""


import numpy as np

from .state import _n, _xy


def grip_reading(spec, s, traj):
    """Reading, or (no reading in this task) open/closed from the last gripper action."""
    if s.gripper is not None:
        return s.gripper
    last = next((r.action for r in reversed(traj or []) if r.action is not None), None)
    gk = spec.K["gripper"]
    return gk["open_level"] if last is None or last[3] <= 0.0 else gk["closed_level"]



def _bin(x, edges):
    for i in range(len(edges) - 1):
        if edges[i] <= x < edges[i + 1]:
            return i
    return None



def held_obj(spec, s):
    return s.tool if spec.family == "tool" else s.obj



def p_held_prior(spec, s, g):
    hm = spec.K["held_model"]
    o = held_obj(spec, s)
    i, j = _bin(s.hand[2] - o[2], hm["dz_edges"]), _bin(_xy(s.hand - o), hm["dxy_edges"])
    if i is None or j is None:
        return 0.0
    c = int(g < spec.K['gripper']['closed_below'])
    v = hm["table"].get(f"{c},{i},{j}")
    if v and v["n"] >= 5:
        return v["rate"]
    # a thin cell (< 5 moves): pool it with its neighbours one bin away in height and in x, y distance (push-back:
    # closed 0.02-0.03 above the puck and within 0.01 of it had 3 moves; 0.01-0.02 from it held 94% of 16)
    cells = [hm["table"].get(f"{c},{i + di},{j + dj}") for di in (-1, 0, 1) for dj in (-1, 0, 1)]
    cells = [x for x in cells if x]
    n = sum(x["n"] for x in cells)
    return sum(x["rate"] * x["n"] for x in cells) / n if n >= 5 else 0.0



def held_evidence(spec, traj):
    if len(traj) < 2:
        return None
    a, b = traj[-2].state, traj[-1].state
    dh, do = b.hand - a.hand, held_obj(spec, b) - held_obj(spec, a)
    if _n(dh) < 0.015:
        return None
    if not (np.dot(dh[:2], (held_obj(spec, a) - a.hand)[:2]) <= 0 or dh[2] > 0.01):
        return None                       # only a pull or lift tells
    if rose_with_hand(spec, traj):
        return True
    return _n(do - dh) < 0.35 * _n(dh)



def rose_with_hand(spec, traj):
    """The last step lifted the hand (more than 0.01) and the object rose at least half as much: held, even if it
    swings sideways and sits outside the learned grip offsets (box-close: the lid, held by its handle, lags the hand
    by 0.07 sideways as it lifts)."""
    if not traj or len(traj) < 2:
        return False
    a, b = traj[-2].state, traj[-1].state
    dh, do = b.hand - a.hand, held_obj(spec, b) - held_obj(spec, a)
    return bool(dh[2] > 0.01 and do[2] > 0.5 * dh[2])



def hold_status(spec, s, g, traj=None):
    if g >= spec.K["gripper"]["closed_below"]:
        return "no"
    prior = p_held_prior(spec, s, g)
    plausible = prior >= 0.15
    ev = held_evidence(spec, traj) if traj else None
    o = held_obj(spec, s)
    if ev is True:
        return "yes" if plausible or (_xy(s.hand - o) < 0.04 and 0 < s.hand[2] - o[2] < 0.08) \
            or rose_with_hand(spec, traj) else "no"
    if ev is False:
        return "no"
    if prior >= 0.5:
        return "yes"
    return "unconfirmed" if plausible else "no"



SHIFT_STEP, SHIFT_MAX = 0.02, 0.06   # plan constants: grasp-point shift per blocked descent, and its limit



def grasp_shift(spec, traj, T):
    """Seen in this episode: going down over the object (approach / grasp, hand within 0.04 of it in x, y), the hand
    was sent down and stopped (< 3 mm, two steps in a row) while still higher than the learned hover height above it -
    something above the object, not the object itself (plate-slide-back: knocked under the cabinet's overhang). Each
    such stop shifts the grasp point SHIFT_STEP toward the target in x, y (the open side: the object is to go
    there), up to SHIFT_MAX. Zero if none."""
    if not traj or len(traj) < 3 or T is None:
        return np.zeros(3)
    K = spec.K
    n, run, prev = 0, 0, False
    for a, b in zip(traj, traj[1:]):
        o = held_obj(spec, a.state)
        d = None if b.action is None else np.asarray(b.action[:3], dtype=float) - a.state.hand
        ok = (d is not None and a.stage in ("approach", "grasp") and _xy(a.state.hand - o) < 0.15
              and d[2] < -0.03 and _xy(d) < 0.5 * -d[2] and a.state.hand[2] - b.state.hand[2] < 0.003
              and a.state.hand[2] > o[2] + max(K["grasp"]["hover_dz"], 0.05) + 0.02)
        run = run + 1 if ok else 0
        if run and run % 2 == 0:       # every second blocked step (shifting every step lost plate-slide-back-side 3 episodes)
            n += 1
    if n == 0:
        return np.zeros(3)
    o = held_obj(spec, traj[-1].state)
    v = np.array([T[0] - o[0], T[1] - o[1], 0.0])
    return v / (_n(v) + 1e-9) * min(n * SHIFT_STEP, SHIFT_MAX)
