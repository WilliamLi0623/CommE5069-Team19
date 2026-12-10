"""Contact families (push / press / linear / rotate, tool): contact point, start pose, approach, pushing.

Moved unchanged from feedback_mw.py (refactor 2026-12-10); feedback_mw.py re-exports every name."""


import numpy as np

from .knowledge import AXES, CLEAR, STAGES
from .state import _n, _xy


def movable(spec, v):
    """v without the axes the object never moved along in play (analyze_mw.learn_fixed_axes): the direction to push
    it. stick-pull: the thermos point stays at z 0.13, the goal is at z 0.02."""
    v = np.array(v, dtype=float)
    for ax in spec.K["target"].get("fixed_axes") or []:
        v[AXES.index(ax)] = 0.0
    return v



def contact_point(spec, s, T, eff_pos):
    """Where the effector (hand or tool) should be to push the object toward T: the learned contact pose, 'along'
    the object->target direction u and 'vperp' up/down across it (re-aimed every step, so arcs are followed)."""
    c = spec.K["contact"]
    u = movable(spec, T - s.obj)
    u = u / (_n(u) + 1e-9)
    if c.get("lateral") is not None:                 # learned start pose (analyze_mw.learn_start_pose): full frame
        return floor_clamp(spec, s.obj + frame_offset(u, c["along"], c["vperp"], c["lateral"])), u
    v = np.array([0.0, 0.0, 1.0]) - u[2] * u
    v = v / _n(v) if _n(v) > 0.3 else np.zeros(3)
    return s.obj + c["along"] * u + c["vperp"] * v, u



def floor_clamp(spec, P):
    """A start pose may lie below the table (handle-pull: 'as low as it goes, beside the handle'): the hand stops at
    the learned floor, so aim there - a point below it is never 'reached' and the approach waited forever."""
    f = (spec.K.get("floor") or {}).get("hand_min_z")
    if f is not None and P[2] < f:
        P = P.copy()
        P[2] = f
    return P



def frame_offset(u, along, vperp, lateral):
    """analyze_mw.frame_offset: along u, 'up' across it (world x when u is vertical), sideways (u x that)."""
    e2 = np.array([0.0, 0.0, 1.0]) - u[2] * u
    if _n(e2) <= 0.3:
        e2 = np.array([1.0, 0.0, 0.0]) - u[0] * u
    e2 = e2 / _n(e2)
    return along * u + vperp * e2 + lateral * np.cross(u, e2)



def in_window(spec, s, eff, u):
    """The effector's height across the push line (offset along v, as the contact pose's 'vperp') is inside the learned
    window of offsets that pushed as well as the chosen one (analyze_mw: contact.vp_window): above it the hand rides
    over the object or tips it (push: 0.070-0.075 above the puck moved it usefully 33% of the time vs 98% at
    0.060-0.065)."""
    w = spec.K["contact"].get("vp_window")
    v = np.array([0.0, 0.0, 1.0]) - u[2] * u
    if not w or _n(v) <= 0.3:
        return True
    off = float(np.dot(eff - s.obj, v / _n(v)))
    return w[0] - 0.0025 <= off <= w[1] + 0.0025



def start_tol(spec, sg):
    """How far from the contact point a push may START: the outer edge of the learned offset bands (contact
    'by_offset') whose rate of moving the object is >= 90% of the closest band's; at most the strength tolerance.
    push: 0-0.02 89%, 0.02-0.04 76%, 0.04-0.08 48% -> 0.02 (a push from 3 cm aside tipped the puck, which rolled
    away)."""
    bands = spec.K["contact"].get("by_offset") or []
    if not bands:
        return sg["tol"]
    edge = bands[0]["band"][1]
    for b in bands[1:]:
        if b["rate"] < 0.8 * bands[0]["rate"]:
            break
        edge = b["band"][1]
    return min(edge, sg["tol"])



def contact_g(spec):
    gk = spec.K["gripper"]
    return gk["close_value"] if spec.K["contact"]["closed_rate"] >= 0.5 else gk["open_value"]



def pushing(spec, traj, T):
    """Evidence from the last step: the object moved >= 3 mm toward the target."""
    if not traj or len(traj) < 2:
        return False
    a, b = traj[-2].state, traj[-1].state
    u = movable(spec, T - a.obj)
    return _n(u) > 1e-6 and float(np.dot(b.obj - a.obj, u / _n(u))) > 0.003



def place_stalled(traj, T):
    """Grasp / insert: the last three steps were 'place' steps and the object moved < 3 mm in all and is still not at
    the target: it is stuck on something."""
    if not traj or len(traj) < 4 or any(r.stage != "place" for r in traj[-4:-1]):
        return False
    a, b = traj[-4].state, traj[-1].state
    return _n(b.obj - a.obj) < 0.003 and _n(b.obj - T) > 0.01



def stalled(spec, traj, push_name, T):
    """The last two steps were push / slide / press / turn steps and the object did not move toward the target
    (< 3 mm in all): the hand is not in contact (e.g. stopped against the front of a handle)."""
    if not traj or len(traj) < 3 or traj[-2].stage != push_name or traj[-3].stage != push_name:
        return False
    a, b = traj[-3].state, traj[-1].state
    u = movable(spec, T - a.obj)
    return _n(u) > 1e-6 and float(np.dot(b.obj - a.obj, u / _n(u))) < 0.003



def hinge_dir(hg, o, tg, o0):
    """Unit tangent of the learned hinge circle at o, pointing the way that turns the object toward tg."""
    c = np.array(o0) + np.array(hg["center_from_reset"])
    n = np.array(hg["normal"])
    r_, rt = o - c, tg - c
    r_, rt = r_ - np.dot(r_, n) * n, rt - np.dot(rt, n) * n
    tan = np.cross(n, r_)
    if _n(tan) < 1e-6:
        return None
    return (1.0 if np.dot(n, np.cross(r_, rt)) >= 0 else -1.0) * tan / _n(tan)



def _seg_dist_xy(a, b, p):
    """Distance in x, y from point p to the segment a-b."""
    a, b, p = a[:2], b[:2], p[:2]
    d = b - a
    t = 0.0 if d @ d < 1e-12 else float(np.clip((p - a) @ d / (d @ d), 0, 1))
    return float(np.linalg.norm(a + t * d - p))



DEAD_PUSHES = 3    # push steps without the object moving before a hinged object is pushed along its circle



def dead_point(spec, s, traj, o0, push_name):
    """Seen in this episode: the object moves on a learned circle (hinge), DEAD_PUSHES push steps were made and it has
    not moved 5 mm from where it started - the push toward the target runs through the hinge (dial-turn seeds 8, 59:
    the knob faced the hand, pushing at it pressed on the axle)."""
    hg = spec.K.get("hinge") or {}
    if not hg.get("circle") or _n(s.obj - o0) > 0.005:
        return False
    return sum(r.stage == push_name for r in (traj or [])) >= DEAD_PUSHES



def decide_moving(spec, s, traj, T, cg):
    K, fam = spec.K, spec.family
    c = K["contact"]
    coast = K["coast"]["rate"] or 0.0
    hg = None   # the hinge is stated as a fact; the push direction stays the learned object->target one
    o0 = traj[0].state.obj if traj else s.obj
    push_name = STAGES[fam][-1]
    if dead_point(spec, s, traj, o0, push_name):
        hg = K["hinge"]      # pushing toward the target goes through the hinge: push along the circle instead

    def pose(o):
        u = hinge_dir(hg, o, T, o0) if hg else None
        if u is None:
            u = movable(spec, T - o)
            u = u / (_n(u) + 1e-9)
        if c.get("lateral") is not None:
            return floor_clamp(spec, o + frame_offset(u, c["along"], c["vperp"], c["lateral"])), u
        v = np.array([0.0, 0.0, 1.0]) - u[2] * u
        v = v / _n(v) if _n(v) > 0.3 else np.zeros(3)
        return o + c["along"] * u + c["vperp"] * v, u

    P, u = pose(s.obj)
    near = _n(s.hand - P)
    if stalled(spec, traj, push_name, T):                       # not in contact: rise, then come down onto the point
        return "position", np.array([s.hand[0], s.hand[1], P[2] + CLEAR]), cg, dict(T=T, P=P)
    if near < 0.025 or (pushing(spec, traj, T) and near < 0.08):
        # push (same rule as the other contact families): aim at the contact point for where the object should be
        # after one learned push step
        return push_name, P + u * min(_n(T - s.obj) * (1 - coast), c["obj_step"]), cg, dict(T=T, P=P)
    # positioning: aim at the contact point for where the object will be after this step if untouched
    prev = traj[-2].state if traj and len(traj) >= 2 else None
    vel = (s.obj - prev.obj) if prev is not None else np.zeros(3)
    o = s.obj + (coast * vel if _n(vel) < 0.08 else 0)
    P, u = pose(o)
    side = side_approach(spec, s.hand, P, traj)                  # learned: reach the contact point sideways
    if side is not None:
        return "position", side, cg, dict(T=T, P=P)
    hit = _seg_dist_xy(s.hand, P, o) < 0.05                      # the path would sweep through the object ...
    if hg:                                                       # ... or through the slab from hinge to object
        hc = np.array(o0) + np.array(hg["center_from_reset"])
        hit = hit or any(_seg_dist_xy(s.hand, P, hc + k * (o - hc)) < 0.04 for k in np.linspace(0.2, 0.9, 8))
    if _xy(s.hand - P) > 0.02 and hit and min(s.hand[2], P[2]) < o[2] + 0.06:
        if s.hand[2] < P[2] + 0.5 * CLEAR:
            return "position", np.array([s.hand[0], s.hand[1], P[2] + CLEAR]), cg, dict(T=T, P=P)
        return "position", np.array([P[0], P[1], max(P[2] + CLEAR, s.hand[2])]), cg, dict(T=T, P=P)
    return "position", P, cg, dict(T=T, P=P)



APPROACH_DIRS = {"+x": [1, 0, 0], "-x": [-1, 0, 0], "+y": [0, 1, 0], "-y": [0, -1, 0]}



SIDE_OUT = 0.08       # plan constant: how far out from the contact point a sideways approach starts



def approach_stalled(traj):
    """Seen in this episode: the last two positioning steps each moved the hand < 3 mm - it is blocked."""
    if not traj or len(traj) < 3:
        return False
    return all(r.stage == "position" and _n(r.state.hand - q.state.hand) < 0.003 for q, r in zip(traj[-3:-1], traj[-2:]))



def side_approach(spec, eff, P, traj=None):
    """Learned approach path (analyze_mw.learn_approach_path): None = come down onto the contact point from above
    (the default); a direction (e.g. '+y') = reach it moving that way: rise, go over a start point SIDE_OUT before
    it, go down there (beside the object, not on it), then move in sideways. handle-pull: the point is under the
    handle, coming down onto it hits the handle."""
    k = ((spec.K.get("contact") or {}).get("approach") or {}).get("choice", "down")
    if k == "down":
        return None
    D = np.array(APPROACH_DIRS[k], dtype=float)
    S = P - D * SIDE_OUT
    rel = eff - S
    along = float(np.dot(rel, D))
    if _n(eff - P) < 0.02 or (-0.01 <= along <= SIDE_OUT + 0.01 and _n(rel - along * D) < 0.02):
        return P.copy()                                   # at the start point or on the way in: move in
    if _xy(eff - S) < 0.02:
        if (spec.K["contact"].get("lateral") is not None and approach_stalled(traj)):
            return P.copy()      # learned start pose, blocked going down at the start point: move in from here
            # (handle-pull-side: the start point is behind the handle housing; the start probes move on the same way)
        return S.copy()                                   # over the start point: go down beside the object
    if eff[2] < S[2] + 0.5 * CLEAR:
        return np.array([eff[0], eff[1], S[2] + CLEAR])  # rise first
    return np.array([S[0], S[1], max(S[2] + CLEAR, eff[2])])



def short_press_failed(spec, traj, push_name, T):
    """Press / slide families push by one learned object step at a time (precise: a press past the target cannot be
    undone - handle-press pressed with the learned strength went 0.06 past its target in 34 of 70 episodes). If a
    step like that in this episode did not move the object toward the target (< 3 mm), the hand stopped short of it
    (coffee-button: contact pose 0.10 back from the button): from then on push with the learned strength."""
    if not traj or not (spec.K.get("strength") or {}).get("best_cmd"):
        return False
    for a, b in zip(traj, traj[1:]):
        if a.stage == push_name:
            eff = a.state.tool if spec.family == "tool" else a.state.hand
            if _n(eff - contact_point(spec, a.state, T, eff)[0]) >= 0.025:
                continue                  # only a press started at the contact point (not one carried on from a knock)
            u = movable(spec, T - a.state.obj)
            if _n(u) > 1e-6 and float(np.dot(b.state.obj - a.state.obj, u / _n(u))) < 0.003:
                return True
    return False



def push_cmd(sg, dist):
    """How far past the contact point to send the hand (learned push strength, push family): the best sustained
    push, or the smallest push whose learned advance covers the remaining distance."""
    for cmd, adv in sg["curve"]:
        if adv >= dist and cmd < sg["best_cmd"]:
            return cmd
    return sg["best_cmd"]
