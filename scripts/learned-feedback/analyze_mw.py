"""
analyze_mw.py - learn a Meta-World task's dynamics and target from logged play (mw_play.py). Generic version of
analyze_play.py / analyze_assembly.py / analyze_pick_place.py. NO expert policy, NO env feedback/instruction text.

Prior: mw_tasks.py (key meanings, family). Learned here, every value with its sample count:
  robot     controller (absolute targets, per-step cap), lowest hand z, gripper response. Tasks whose observation
            has no gripper reading reuse the gripper facts learned from the other tasks' play (same robot).
  target    WHERE the task wants the object (or the hand). info['obj_to_target'] is a distance; per episode the
            target point is located by fitting those distances (multilateration) for each candidate point
            (object, hand, tool) and the best-fitting one is kept. The per-episode targets are then explained
            per axis as an anchor + a learned offset: a goal key, the object's / hand's / tool's start position,
            or a constant. Without a usable distance, the success states give the target instead.
  success   radius: success <=> that distance < r
  contact   (push, press, linear, rotate, tool) from moves that carried the object toward the target: where the
            hand (or the held tool) was relative to the object, measured along the object->target direction,
            which gripper value was used, and how far the object moved per unit of hand motion
  grasp     (grasp, insert, tool) the generic grasp/hold/carry analysis of analyze_assembly.py, on the object (or
            the tool)

    python analyze_mw.py --env drawer-open
"""
import argparse
import glob
import json
import pathlib

import numpy as np

import analyze_assembly as AA
from analyze_play import bin_of, wilson_lb
from mw_tasks import TASKS, full

AXES = "xyz"


EXTRA_PLAY = "play_data"   # older play of the same tasks (collect_play.py: explore + program rounds, seeds >= 1000)


def load(env_name, play_dir="play_mw"):
    """All recorded play of the task: play_mw/<env>/ and, where it exists, play_data/<env>/ (same record format, no
    tool / gcmd fields; its episode names get a 'pd:' prefix so they never merge with play_mw episodes)."""
    eps = {}
    for d, pre in ((play_dir, ""), (EXTRA_PLAY, "pd:")):
        for p in sorted(glob.glob(f"{d}/{env_name}/*.jsonl")):
            for line in open(p):
                r = json.loads(line)
                r["state"].setdefault("tool", None)
                eps.setdefault(pre + r["episode"], []).append(r)
    return {e: sorted(rs, key=lambda r: r["t"]) for e, rs in eps.items()}


def grip_value(st):
    """Gripper reading, or (no reading in this task) a stand-in from the last command: open 1.0 / closed 0.3."""
    if st.get("gripper") is not None:
        return float(st["gripper"])
    return 1.0 if (st.get("gcmd") is None or st["gcmd"] <= 0.0) else 0.3


def arr(v):
    return np.array([np.nan if x is None else x for x in v], dtype=float) if v is not None else None


def transitions(eps):
    T = []
    for e, rs in eps.items():
        s0 = rs[0]["state"]
        for a, b in zip(rs, rs[1:]):
            if b["action"] is None:
                continue
            s, s2 = a["state"], b["state"]
            T.append(dict(ep=e, t=b["t"], h=arr(s["hand"]), o=arr(s["obj"]), g=grip_value(s), h2=arr(s2["hand"]),
                          o2=arr(s2["obj"]), g2=grip_value(s2), a=np.array(b["action"], dtype=float),
                          info=b["info"], r=b["reward"], goal=arr(s["goal"]), tool=arr(s["tool"]),
                          tool2=arr(s2["tool"]), o0=arr(s0["obj"]), h0=arr(s0["hand"]), tool0=arr(s0["tool"]),
                          reading=s2.get("gripper") is not None))
    return T


def pct(v, q):
    return [round(float(x), 3) for x in np.percentile(v, q)] if len(v) else None


# ---------------------------------------------------------------- target
def fit_point(X, d, iters=60):
    """Least-squares T with |X_i - T| ~ d_i (damped Gauss-Newton from the centroid). Returns T, rms residual."""
    T = X.mean(axis=0) + 1e-4
    for _ in range(iters):
        D = np.linalg.norm(X - T, axis=1) + 1e-9
        r = D - d
        J = (T - X) / D[:, None]
        A = J.T @ J
        step = np.linalg.solve(A + 1e-3 * (np.trace(A) / 3 + 1e-9) * np.eye(3), -J.T @ r)
        T = T + step
        if np.linalg.norm(step) < 1e-6:
            break
    D = np.linalg.norm(X - T, axis=1)
    return T, float(np.sqrt(np.mean((D - d) ** 2)))


def learn_target(T, eps, cfg):
    by_ep = {}
    for t in T:
        by_ep.setdefault(t["ep"], []).append(t)
    cands = ["obj", "hand"] + (["tool"] if cfg["tool"] else [])
    pts = {"obj": "o2", "hand": "h2", "tool": "tool2"}
    res = {c: [] for c in cands}
    per_ep = {c: {} for c in cands}
    for e, ts in by_ep.items():
        ts = [t for t in ts if "obj_to_target" in t["info"]]
        if len(ts) < 4:
            continue
        d = np.array([t["info"]["obj_to_target"] for t in ts])
        for c in cands:
            X = np.array([t[pts[c]] for t in ts])
            if np.max(np.linalg.norm(X - X.mean(axis=0), axis=1)) < 0.02:    # the point barely moved: no fix
                continue
            Te, rms = fit_point(X, d)
            res[c].append(rms)
            if rms < 0.02:
                per_ep[c][e] = Te
    med = {c: float(np.median(v)) for c, v in res.items() if len(v) >= 5}
    out = dict(candidates={c: dict(n_episodes=len(res[c]), median_rms=round(med[c], 4) if c in med else None)
                           for c in cands})
    point = min(med, key=med.get) if med else None
    source = "obj_to_target"
    Tes = per_ep[point] if point and med[point] < 0.02 else {}
    if len(Tes) < 5:   # fallback: where each candidate point was when info['success'] first became 1;
        source = "success states"   # keep the point whose success positions are most consistent
        best = None
        for c in cands:
            S = {}
            for e, ts in by_ep.items():
                for t in ts:
                    if t["info"].get("success", 0) > 0.5:
                        S[e] = t[pts[c]]
                        break
            if len(S) >= 5:
                _, tot = fit_axes(S, by_ep, cfg)
                out["candidates"][c]["success_spread"] = round(tot, 4)
                if best is None or tot < best[0]:
                    best = (tot, c, S)
        point, Tes = (best[1], best[2]) if best else (point, {})
    out.update(point=point, source=source, n_episodes=len(Tes))
    if len(Tes) < 5:
        out["axes"] = None
        pooled_fit(T, out, cfg)
        return out
    axes, _ = fit_axes(Tes, by_ep, cfg)
    out["axes"] = axes
    pooled_fit(T, out, cfg)
    if out["source"] == "obj_to_target":
        fit_scale(T, out, pts[out["point"]])
    return out


def pooled_fit(T, tm, cfg):
    """Target = anchor + constant offset, fitted over ALL play at once from the env's distance (d^2 = |p - base - c|^2,
    linear in c), for each point (obj / hand / tool) and anchor (goal key, object start, hand start, tool start).
    An axis on which p - base never varies (the object stays in one plane: a door, a box on the table) only enters
    through the constant: c_k = r_k +- sqrt(disc) (mirror images: the one nearer the anchor is kept); with disc ~ 0
    the target lies in that plane. Per-episode fits
    can not tell those apart (door-close: x = goal + 0.997, z = goal - 2.5; stick-pull: z = 0.244 although the env
    distance is exactly |obj - goal_pos|). Replaces the per-episode result when its 90th-percentile error is < 0.005
    and below the per-episode one; also used when the per-episode fit found nothing."""
    rows = [t for t in T if "obj_to_target" in t["info"]]
    if len(rows) < 200:
        return
    d = np.array([t["info"]["obj_to_target"] for t in rows])
    pts = {"obj": "o2", "hand": "h2"}
    if cfg["tool"]:
        pts["tool"] = "tool2"
    bases = {"goal": "goal", "obj_start": "o0", "hand_start": "h0"}
    if cfg["tool"]:
        bases["tool_start"] = "tool0"

    def err_of(point, axes):
        P = np.array([t[pts[point]] for t in rows])
        Tg = np.array([target_of(dict(axes=axes), t) for t in rows])
        e = np.abs(np.linalg.norm(P - Tg, axis=1) - d)
        return float(np.percentile(e, 90)) if not np.any(np.isnan(e)) else np.inf
    cur = err_of(tm["point"], tm["axes"]) if tm.get("axes") else np.inf
    best = None
    for pn, pk in pts.items():
        P = np.array([t[pk] for t in rows])
        if np.any(np.isnan(P)):
            continue
        for an, bk in bases.items():
            B = np.array([t[bk] for t in rows])
            if np.any(np.isnan(B)):
                continue
            R = P - B
            var = [k for k in range(3) if R[:, k].std() > 0.005]
            fixed = [k for k in range(3) if k not in var]
            y = d ** 2 - (R ** 2).sum(1)
            X = np.c_[R[:, var], np.ones(len(R))]
            co, *_ = np.linalg.lstsq(X, y, rcond=None)
            c = np.zeros(3)
            for j, k in enumerate(var):
                c[k] = -co[j] / 2
            rest = co[-1] - sum(c[k] ** 2 for k in var)   # = sum over fixed axes of c_k^2 - 2 c_k r_k
            if fixed:
                # one fixed axis carries the whole remainder (others put in their plane: c_k = r_k)
                for k in fixed:
                    c[k] = float(np.median(R[:, k]))
                k = fixed[-1]
                rk = c[k]
                rest_k = rest - sum(c[j] ** 2 - 2 * c[j] * float(np.median(R[:, j])) for j in fixed[:-1])
                disc = rk ** 2 + rest_k
                # two mirror roots r_k +- sqrt(disc) fit equally: keep the simpler one (nearer the anchor)
                c[k] = min((rk + np.sqrt(max(disc, 0.0)), rk - np.sqrt(max(disc, 0.0))), key=abs)
            axes = {ax: dict(anchor=an, offset=round(float(c[k]), 4), spread=0.0) for k, ax in enumerate(AXES)}
            e = err_of(pn, axes)
            rank = e + (0.0 if an == "goal" else 0.001) + 0.001 * float(np.linalg.norm(c))   # simplest unless clearly better
            if best is None or rank < best[3]:
                best = (e, pn, axes, rank)
    if best is None:
        return
    tm["pooled_fit"] = dict(err90=round(best[0], 4), point=best[1], err90_per_episode=round(cur, 4) if cur < np.inf else None)
    if best[0] < 0.005 and best[0] < cur:
        tm.update(point=best[1], axes=best[2], source="obj_to_target")


def fit_scale(T, tm, pkey):
    """The env's distance may weigh the axes differently (basketball: height counts twice). Per-episode isotropic fits
    cannot see it when the object stays at one height (the table): they read a height gap h as 2h and put the target
    at the mirrored height. Pooled over all play: d^2 = sum_k w_k (p_k - base_k - c_k)^2, linear in (p - base)^2,
    (p - base), 1 with base = each axis's learned anchor. Used (offsets c_k replace the axis offsets, 'scale' =
    sqrt(w_k / min w)) only when its 90th-percentile error is under half the isotropic one and the weights differ
    by > 1.3x. Distances to the target are then |scale * (p - T)|."""
    rows = [t for t in T if "obj_to_target" in t["info"] and not np.any(np.isnan(t["goal"]))]
    if len(rows) < 200:
        return
    zero = dict(axes={ax: dict(a, offset=0.0) for ax, a in tm["axes"].items()})
    R = np.array([t[pkey] - target_of(zero, t) for t in rows])
    d = np.array([t["info"]["obj_to_target"] for t in rows])
    if np.any(np.isnan(R)):
        return
    X = np.c_[R ** 2, R, np.ones(len(R))]
    c, *_ = np.linalg.lstsq(X, d ** 2, rcond=None)
    w = c[:3]
    if np.any(w <= 1e-6):
        return
    ck = -c[3:6] / (2 * w)
    err_w = np.percentile(np.abs(np.sqrt(np.clip(X @ c, 0, None)) - d), 90)
    off = np.array([tm["axes"][ax]["offset"] for ax in AXES])
    err_i = np.percentile(np.abs(np.linalg.norm(R - off, axis=1) - d), 90)
    tm["scale_fit"] = dict(weights=[round(float(x), 3) for x in w], err90_weighted=round(float(err_w), 4),
                           err90_isotropic=round(float(err_i), 4))
    if err_w < 0.5 * err_i and w.max() / w.min() > 1.3:
        for k, ax in enumerate(AXES):
            tm["axes"][ax]["offset"] = round(float(ck[k]), 4)
        tm["scale"] = [round(float(np.sqrt(x / w.min())), 3) for x in w]


def tdist(tm, v):
    """Distance as the env measures it (learned per-axis scale; 1, 1, 1 unless fit_scale found otherwise)."""
    return float(np.linalg.norm(np.asarray(tm.get("scale", [1.0, 1.0, 1.0])) * np.asarray(v)))


def fit_axes(Tes, by_ep, cfg):
    """Explain each axis of the per-episode targets as anchor + offset; returns (axes, total spread)."""
    starts = {e: by_ep[e][0] for e in Tes}
    anchors = {"const": lambda t, k: 0.0, "obj_start": lambda t, k: t["o0"][k], "hand_start": lambda t, k: t["h0"][k],
               "goal": lambda t, k: t["goal"][k]}
    if cfg["tool"]:
        anchors["tool_start"] = lambda t, k: t["tool0"][k]
    axes, total = {}, 0.0
    for k in range(3):
        best = None
        for name, f in anchors.items():
            v = np.array([Tes[e][k] - f(starts[e], k) for e in Tes])
            if np.any(np.isnan(v)):
                continue
            off = float(np.median(v))
            spread = float(np.median(np.abs(v - off)))
            rank = spread + (0.0 if name in ("goal", "const") else 0.002)   # simplest anchor unless clearly tighter
            if best is None or rank < best[0]:
                best = (rank, name, off, spread)
        axes[AXES[k]] = dict(anchor=best[1], offset=round(best[2], 4), spread=round(best[3], 4))
        total += best[3]
    return axes, total


def target_of(tm, t):
    """Predicted target point for transition t (uses its episode-start state)."""
    v = []
    for k, ax in enumerate(AXES):
        a = tm["axes"][ax]
        base = {"const": 0.0, "obj_start": t["o0"][k], "hand_start": t["h0"][k], "goal": t["goal"][k],
                "tool_start": t["tool0"][k] if t["tool0"] is not None else np.nan}[a["anchor"]]
        v.append(base + a["offset"])
    return np.array(v)


def learn_fixed_axes(T, max_share=0.05, max_range=0.01):
    """Axes the object never moves along: among steps where it moved > 3 mm, the 95th percentile of the share of the
    move along the axis is < `max_share`, and its coordinate stays within `max_range` of where it started in every
    episode (not of one fixed place: handle-pull-side's handle starts anywhere in a 0.1 box, so the absolute range never
    passed and the push aimed 0.047 sideways toward the target point, pulling the hand off the rising handle). The direction to
    the target leaves them out (a goal below such an object cannot pull the push down into the table). stick-pull:
    the thermos point stays at z 0.132 while the goal is at z 0.02 - the push direction pointed 25 degrees down and
    the stick was pushed into the table; drawers, door-open, button-press: z fixed too (their targets are level)."""
    D = np.array([t["o2"] - t["o"] for t in T])
    O = np.array([t["o"] - t["o0"] for t in T])     # from where it started: objects start in different places
    mv = np.linalg.norm(D, axis=1) > 0.003
    if mv.sum() < 50:
        return []
    share = np.abs(D[mv]) / np.linalg.norm(D[mv], axis=1, keepdims=True)
    return [ax for k, ax in enumerate(AXES) if np.percentile(share[:, k], 95) < max_share
            and np.percentile(O[:, k], 99) - np.percentile(O[:, k], 1) < max_range]


def movable(tm, v):
    """v with the object's fixed axes (tm['fixed_axes']) set to 0."""
    v = np.array(v, dtype=float)
    for ax in tm.get("fixed_axes") or []:
        v[AXES.index(ax)] = 0.0
    return v


def learn_success(T, tm, cfg):
    pts = {"obj": "o2", "hand": "h2", "tool": "tool2"}
    rows = [t for t in T if "obj_to_target" in t["info"]] if tm["source"] == "obj_to_target" else []
    if rows:
        d = np.array([t["info"]["obj_to_target"] for t in rows])
    else:   # distance to the learned target
        rows = T
        d = np.array([tdist(tm, t[pts[tm["point"]]] - target_of(tm, t)) for t in rows])
    s = np.array([t["info"].get("success", 0) > 0.5 for t in rows])
    if not s.any():
        return dict(radius=None, n_success=0)
    # the env's own distance separates success exactly; a learned target is only as good as play shows, and a few
    # odd successes (e.g. an object knocked into place at an angle) would set the radius: 95th percentile there
    hi = float(d[s].max()) if tm["source"] == "obj_to_target" else float(np.percentile(d[s], 95))
    above = d[(~s) & (d > hi - 1e-9)]
    r = (hi + float(above.min())) / 2 if len(above) else hi
    r_in = float(np.mean(s[d < r])) if np.any(d < r) else None
    return dict(radius=round(r, 4), n_success=int(s.sum()), success_rate_inside=round(r_in, 3) if r_in else None,
                distance_source="obj_to_target" if tm["source"] == "obj_to_target" else "learned target")


# ---------------------------------------------------------------- contact model
ALONG = [-0.2, -0.12, -0.08, -0.05, -0.03, -0.01, 0.01, 0.03, 0.06, 0.12, 0.25]
VPERP = [-0.08, -0.03, -0.01, 0.01, 0.03, 0.05, 0.08, 0.12]
LAT = [0.0, 0.015, 0.03, 0.06]


def contact_frame(u):
    """Unit 'up' direction orthogonal to u (None if u is vertical)."""
    v = np.array([0.0, 0.0, 1.0]) - u[2] * u
    return v / np.linalg.norm(v) if np.linalg.norm(v) > 0.3 else None


def learn_coast(T):
    """How far the object keeps moving on its own: with the hand (or tool) > 0.06 away before and after a step, the
    object's step as a fraction of its previous step (least squares over x, y). 0 = it stops at once."""
    import collections
    by = collections.defaultdict(dict)
    for t in T:
        by[t["ep"]][t["t"]] = t
    X, Y = [], []
    for d in by.values():
        for k, t in d.items():
            p = d.get(k - 1)
            if p is None:
                continue
            v = (t["o"] - p["o"])[:2]
            if np.linalg.norm(v) < 0.005:
                continue
            if np.linalg.norm(t["h"] - t["o"]) > 0.06 and np.linalg.norm(t["h2"] - t["o2"]) > 0.06:
                X.append(v)
                Y.append((t["o2"] - t["o"])[:2])
    if len(X) < 30:
        return dict(n=len(X), rate=None)
    X, Y = np.array(X), np.array(Y)
    c = float((X * Y).sum() / (X * X).sum())
    return dict(n=len(X), rate=round(min(max(c, 0.0), 0.95), 3))


def learn_hinge(T):
    """Does the object move on a circle (a hinge)? Pool every object position relative to its reset position,
    fit the plane of motion (PCA) and a circle in it (algebraic fit, 3 rounds of outlier removal)."""
    P = [t["o2"] - t["o0"] for t in T if np.linalg.norm(t["o2"] - t["o0"]) > 0.03]
    if len(P) < 30:
        return None
    P = np.unique(np.round(np.array(P), 3), axis=0)
    m = P.mean(0)
    _, _, Vt = np.linalg.svd(P - m)
    e1, e2, nrm = Vt[0], Vt[1], Vt[2]
    Q = np.c_[(P - m) @ e1, (P - m) @ e2]
    keep = np.ones(len(Q), bool)
    for _ in range(3):
        A_ = np.c_[2 * Q[keep], np.ones(keep.sum())]
        sol = np.linalg.lstsq(A_, (Q[keep] ** 2).sum(1), rcond=None)[0]
        c2, rad = sol[:2], float(np.sqrt(sol[2] + sol[:2] @ sol[:2]))
        res = np.abs(np.linalg.norm(Q - c2, axis=1) - rad)
        keep = res < 3 * np.median(res[keep]) + 1e-3
    med = float(np.median(res[keep]))
    if med > 0.01 or rad > 1.0:
        return dict(n=len(P), circle=False, residual=round(med, 4))
    center = m + c2[0] * e1 + c2[1] * e2
    return dict(n=int(keep.sum()), circle=True, center_from_reset=[round(float(v), 4) for v in center],
                radius=round(rad, 4), normal=[round(float(v), 4) for v in nrm], residual=round(med, 4))


def hinge_dir(hg, o, tg, o0):
    """Unit tangent of the hinge circle at o, pointing the way that turns the object toward tg."""
    c = np.array(o0) + np.array(hg["center_from_reset"])
    n = np.array(hg["normal"])
    r, rt = o - c, tg - c
    r, rt = r - np.dot(r, n) * n, rt - np.dot(rt, n) * n
    tan = np.cross(n, r)
    if np.linalg.norm(tan) < 1e-6:
        return None
    sgn = 1.0 if np.dot(n, np.cross(r, rt)) >= 0 else -1.0
    return sgn * tan / np.linalg.norm(tan)


def learn_contact(T, tm, use_tool, hinge=None, floor_z=None):
    """P(object moves toward the target | where the effector was relative to it, gripper) from every move that
    drove the effector toward the target direction - failed pushes included. The best-supported cell (Wilson lower
    bound) gives the contact pose: 'along' the object->target direction and 'vperp' up/down across it."""
    from analyze_play import wilson_lb
    rows = []
    for t in T:
        eff, eff2 = (t["tool"], t["tool2"]) if use_tool else (t["h"], t["h2"])
        tg = target_of(tm, t)
        u = movable(tm, tg - t["o"])
        if np.linalg.norm(u) < 0.02:
            continue
        u = u / np.linalg.norm(u)
        if hinge:                                       # turning object: push along the circle, not the chord
            u = hinge_dir(hinge, t["o"], tg, t["o0"])
            if u is None:
                continue
        de = eff2 - eff
        if np.linalg.norm(de) < 0.01 or np.dot(de, u) < 0.7 * np.linalg.norm(de):
            continue                                    # the effector did not move toward the target direction
        rel = eff - t["o"]
        along = float(np.dot(rel, u))
        vh = contact_frame(u)
        perp = rel - along * u
        vp = float(np.dot(perp, vh)) if vh is not None else 0.0
        lat = float(np.linalg.norm(perp - vp * (vh if vh is not None else 0)))
        gain = float(np.dot(t["o2"] - t["o"], u))
        rows.append(dict(rest_z=float(t["o0"][2] + rel[2]), cmd=float(np.dot(np.asarray(t["a"][:3]) - (t["tool"] - t["h"] if use_tool else 0) - eff, u)),
                         along=along, vp=vp, lat=lat, closed=int(t["a"][3] > 0.0), ok=gain > 0.3 * np.dot(de, u),
                         gain=gain, de=float(np.dot(de, u)), u=u, rel=rel))
    tab = {}
    for r in rows:
        k = (r["closed"], bin_of(r["along"], ALONG), bin_of(r["vp"], VPERP), bin_of(r["lat"], LAT))
        if None in k:
            continue
        tab.setdefault(k, []).append(r)
    # directions the task needs: 45-degree sectors of the object->target direction (world x, y; 'v' = mostly up /
    # down) holding >= 5% of the moves. A pose is scored by its WORST needed sector (Wilson lower bound; a sector
    # with no move from that pose scores 0), so a pose that only works one way loses to one that works every way the
    # targets lie. push-back: dragging with the gripper open moved the puck 93% of the time toward -y but 0% toward
    # -x / +x, while closed over the puck it followed in every direction; pooled, the open drag won (most targets lie
    # toward -y) and diagonal targets failed.
    for r in rows:
        r["sector"] = sector_of(r["u"])
    cnt = {}
    for r in rows:
        cnt[r["sector"]] = cnt.get(r["sector"], 0) + 1
    need = sorted(sc for sc, m in cnt.items() if m >= 0.05 * len(rows))

    def score(v):
        by = {sc: [x["ok"] for x in v if x["sector"] == sc] for sc in need}
        return min(wilson_lb(sum(o), len(o)) if o else 0.0 for o in by.values())
    def reachable(v):
        # the pose applied at the object's reset position must be above the floor: a pose seen only while the object
        # was already lifted cannot start a push (handle-pull: moves 0.065 under a raised handle = below the table at
        # rest; the program pressed the handle down from above, 0/100)
        return floor_z is None or float(np.median([x["rest_z"] for x in v])) >= floor_z - 0.01
    cells = [(score(v), wilson_lb(sum(x["ok"] for x in v), len(v)), len(v), k) for k, v in tab.items()
             if len(v) >= 15 and reachable(v)]
    if not cells:
        return dict(n=len(rows))
    pooled = max(cells, key=lambda c: (c[1], c[2]))      # best on all moves pooled (the earlier rule)
    worst, lb, n, k = max(cells)
    if pooled[0] >= POOLED_OK:
        # the pooled best already works every needed way: keep it (the worst-sector score only breaks a pose that
        # fails some direction; a near tie between good poses should not move a working one)
        worst, lb, n, k = pooled
    pooled_worst = round(pooled[0], 3)
    best = tab[k]
    ok = [x for x in best if x["ok"]]

    def eff_lb(v):
        """Lower 95% bound of the object's advance per unit of effector advance (clipped to 0-1.5): a slip and a
        weak drag (hand resting on a handle) both score low, a firm push or hook high."""
        g = np.clip([x["gain"] / max(x["de"], 1e-3) for x in v], 0, 1.5)
        return float(g.mean() - 1.96 * g.std() / np.sqrt(len(g)))

    def refine(key, lo, hi, same, step=0.005):
        """Inside the chosen cell, the 5 mm sub-bin of one offset with the best worst case: the lowest score (eff_lb)
        of it and its neighbours (looking one step past the cell; sub-bins with n < 15 are unknown), ties to the
        better own score: robust to a few mm of tracking error. The cell's midpoint can sit on a cliff (push: the hand 0.060-0.065 above the puck
        moved it 98% of the time, 0.070-0.075 above it 33%)."""
        pool = [r for r in rows if same(r)]
        lb = {}
        for x0 in np.arange(lo - step, hi + step - 1e-9, step):
            v = [x for x in pool if x0 <= x[key] < x0 + step]
            lb[round(x0, 4)] = eff_lb(v) if len(v) >= 15 else None
        sub = []
        for x0 in np.arange(lo, hi - 1e-9, step):
            own = lb.get(round(x0, 4))
            if own is None:
                continue
            near = [lb.get(round(x0 + d, 4)) for d in (-step, step)]
            # robust to a few mm of tracking error: its worst case is the lowest score of itself and its known
            # neighbours; the best worst case wins, ties to the better own score (plate-slide: 0.055-0.060 above the
            # plate scored 0.93, 0.060-0.065 0.73, nothing lower reachable: the old 'no cliff next to it' rule
            # dropped 0.055 for its weaker neighbour and chose 0.0625, where the clean hand slid over the plate)
            sub.append((min([own] + [x for x in near if x is not None]), own, x0 + step / 2))
        prof[key] = {f"{x0:.3f}": (None if v is None else round(v, 3)) for x0, v in lb.items()}
        if not sub or len(best) < REFINE_MIN:                 # too few moves to split the cell: its midpoint
            return (lo + hi) / 2
        return round(max(sub)[2], 4)
    prof = {}
    cell = lambda r, skip: all(bin_of(r[f], E) == k[i] for i, f, E in ((1, "along", ALONG), (2, "vp", VPERP), (3, "lat", LAT))
                               if f != skip) and r["closed"] == k[0]
    along = refine("along", ALONG[k[1]], ALONG[k[1] + 1], lambda r: cell(r, "along"))
    vp = refine("vp", VPERP[k[2]], VPERP[k[2] + 1], lambda r: cell(r, "vp"))

    def window(key, val, lo, hi, step=0.005):
        """The contiguous 5 mm sub-bins around the chosen offset scoring within 0.1 of it (unknown sub-bins end it):
        the range of this offset that pushed as well. The cell itself when it was not split."""
        lbs = {float(x): v for x, v in prof.get(key, {}).items()}
        x0 = max((x for x in lbs if x <= val - step / 2 + 1e-9), default=None)
        if len(best) < REFINE_MIN or x0 is None or lbs.get(x0) is None:
            return [round(lo, 4), round(hi, 4)]
        a = b = x0
        while lbs.get(round(a - step, 4)) is not None and lbs[round(a - step, 4)] >= lbs[x0] - 0.1:
            a = round(a - step, 4)
        while lbs.get(round(b + step, 4)) is not None and lbs[round(b + step, 4)] >= lbs[x0] - 0.1:
            b = round(b + step, 4)
        return [round(a, 4), round(b + step, 4)]
    vp_window = window("vp", vp, VPERP[k[2]], VPERP[k[2] + 1])
    um = np.median(np.array([x["u"] for x in best]), axis=0)
    um = um / (np.linalg.norm(um) + 1e-9)
    vh = contact_frame(um)
    rel = along * um + (vp * vh if vh is not None else 0)
    gain = float(np.median([np.clip(x["gain"] / max(x["de"], 1e-3), 0.1, 3) for x in ok])) if ok else None
    obj_step = float(np.median([x["gain"] for x in ok])) if ok else None     # object advance per successful push
    hand_step = float(np.median([x["cmd"] for x in ok])) if ok else None    # how far ahead those pushes aimed
    by_sector = {sc: dict(n=len(o), rate=round(sum(o) / len(o), 3) if o else None)
                 for sc in need for o in [[x["ok"] for x in best if x["sector"] == sc]]}
    top = sorted(cells, key=lambda c: (c[1], c[2]), reverse=True)[:START_CANDIDATES]
    cand = [dict(along=round((ALONG[c[3][1]] + ALONG[c[3][1] + 1]) / 2, 4), vperp=round((VPERP[c[3][2]] + VPERP[c[3][2] + 1]) / 2, 4),
                 lat=round((LAT[c[3][3]] + LAT[c[3][3] + 1]) / 2, 4) if c[3][3] + 1 < len(LAT) else LAT[-1],
                 closed=int(c[3][0]), lb=round(c[1], 3), n=c[2]) for c in top]
    return dict(candidates=cand, n=len(rows), cell_n=n, success_rate=round(sum(x["ok"] for x in best) / n, 3), wilson_lb=round(lb, 3),
                sectors_needed=need, worst_sector_lb=round(worst, 3), pooled_best_worst_lb=pooled_worst, by_sector=by_sector,
                along=round(along, 4), vperp=round(vp, 4), closed_rate=float(k[0]), gain_ratio=round(gain, 3) if gain else None,
                obj_step=round(obj_step, 4) if obj_step else None,
                hand_step=round(hand_step, 4) if hand_step else None,
                u_median=[round(float(v), 3) for v in um], rel_median=[round(float(v), 4) for v in rel],
                along_edges=ALONG, vperp_edges=VPERP, refine_lb=prof, vp_window=vp_window)


START_TAG = "start"     # play tag prefix of the start-pose probes
START_CANDIDATES = 8    # best cells of the pose-from-moves table the start probes test from rest
START_RADIUS = 0.012    # trials whose start offsets lie within this (each axis) of a candidate count as its trials
START_MIN = 15          # trials needed around a candidate
START_PROGRESS = 1.01   # a trial worked only on the env's success (progress >= 1.01 never): half way was too weak -
                        # lever-pull's spring-loaded lever got half way from the baseline pose in 68% of trials, the program 0/100


def pose_frame(u):
    """Push frame for an object->target direction u: e2 = 'up' across u (contact_frame), or world x when u is vertical;
    e3 = u x e2 (sideways across the push; world y for a vertical push up)."""
    e2 = contact_frame(u)
    if e2 is None:
        e2 = np.array([1.0, 0.0, 0.0]) - u[0] * u
        e2 = e2 / np.linalg.norm(e2)
    return e2, np.cross(u, e2)


def frame_offset(u, along, vperp, lateral):
    e2, e3 = pose_frame(u)
    return along * u + vperp * e2 + lateral * e3


def start_trials(env_name, play_dir="play_mw", K=None):
    """One row per start-probe trial (play_<START_TAG>*.jsonl): the offset from the object the effector was SENT to, in
    the push frame (what a program controls; where it got when the push began is kept as 'reached' - near a handle the
    two differ, the hand is blocked), gripper, approach, kind (baseline / focus / uniform) and whether it worked (success, or the object covered
    START_PROGRESS of its distance to the target)."""
    K = K or json.load(open(f"knowledge_mw/{env_name}.json"))
    tm = K["target"]
    hg = (K.get("hinge") or {}) if (K.get("hinge") or {}).get("circle") else None
    rows = []
    for p in sorted(glob.glob(f"{play_dir}/{env_name}/play_{START_TAG}*.jsonl")):
        eps = {}
        for line in open(p):
            r = json.loads(line)
            eps.setdefault(r["episode"], []).append(r)
        for rs in eps.values():
            rs.sort(key=lambda r: r["t"])
            k = next((i for i, r in enumerate(rs) if (r.get("probe") or {}).get("phase", 0) >= 1), None)
            if k is None or k == 0:
                continue
            s0, sb = rs[0]["state"], rs[k - 1]["state"]
            t0 = dict(o0=arr(s0["obj"]), h0=arr(s0["hand"]), goal=arr(s0["goal"]), tool0=arr(s0["tool"]))
            Tg = target_of(tm, t0)
            o, h = arr(sb["obj"]), arr(sb["hand"])
            u = hinge_dir(hg, o, Tg, t0["o0"]) if hg else None
            if u is None:
                u = movable(tm, Tg - o)
                if np.linalg.norm(u) < 1e-6:
                    continue
                u = u / np.linalg.norm(u)
            e2, e3 = pose_frame(u)
            rel = h - o
            d0 = np.linalg.norm(movable(tm, Tg - t0["o0"]))
            prog = max(1 - np.linalg.norm(movable(tm, Tg - arr(r["state"]["obj"]))) / max(d0, 1e-6) for r in rs[k:])
            ok = any(r["info"].get("success", 0) > 0.5 for r in rs) or prog >= START_PROGRESS
            pr = rs[k]["probe"]
            rows.append(dict(off=[float(v) for v in pr["off"]], reached=[round(float(np.dot(rel, x)), 4) for x in (u, e2, e3)], g=int(pr["g"]),
                             appr=pr["appr"], kind=pr["kind"], ok=bool(ok), progress=round(float(prog), 3)))
    return rows


def start_focus(rows, top=10):
    """Where the next start-probe round samples: the `top` best neighbourhoods (Wilson lower bound over trials with
    the same gripper and approach within START_RADIUS; distinct: a centre within START_RADIUS of a better one is
    skipped). Successive halving - spreading over every success kept each good neighbourhood under START_MIN."""
    from analyze_play import wilson_lb
    if not rows:
        return []
    O = np.array([r["off"] for r in rows])
    G = np.array([r["g"] for r in rows])
    A = np.array([r["appr"] for r in rows])
    OK = np.array([r["ok"] for r in rows])
    sc = []
    for i in np.flatnonzero(OK):
        m = (G == G[i]) & (A == A[i]) & (np.abs(O - O[i]) <= START_RADIUS).all(1)
        sc.append((wilson_lb(int(OK[m].sum()), int(m.sum())), i))
    out = []
    for lb, i in sorted(sc, reverse=True):
        if any(G[j] == G[i] and A[j] == A[i] and (np.abs(O[j] - O[i]) <= START_RADIUS).all() for j in out):
            continue
        out.append(i)
        if len(out) >= top:
            break
    return [dict(off=list(O[i]), g=int(G[i]), appr=str(A[i])) for i in out]


def learn_start_pose(rows):
    """The start pose that worked most reliably from rest: every successful trial is a candidate; its trials are those
    with the same gripper and a start offset within START_RADIUS on each axis; the candidate with the best Wilson
    lower bound (>= START_MIN trials) wins and its pose is the mean offset of its successful trials. A candidate's
    trials share its gripper and approach (down / +-x / +-y) and lie within START_RADIUS of its offset on each axis.
    Adopted only if that bound is above the upper bound of the baseline trials (those started at the pose learned from
    moves): the probes then showed a better start, not noise."""
    from analyze_play import wilson_lb
    if not rows:
        return None
    base = [r["ok"] for r in rows if r["kind"] == "baseline"]
    base_ub = wilson_ub(sum(base), len(base)) if base else 1.0
    O = np.array([r["off"] for r in rows])
    G = np.array([r["g"] for r in rows])
    OK = np.array([r["ok"] for r in rows])
    A = np.array([r["appr"] for r in rows])
    best = None
    for i in np.flatnonzero(OK):
        m = (G == G[i]) & (A == A[i]) & (np.abs(O - O[i]) <= START_RADIUS).all(1)
        n, k = int(m.sum()), int(OK[m].sum())
        if n < START_MIN:
            continue
        lb = wilson_lb(k, n)
        if best is None or (lb, n) > (best[0], best[1]):
            best = (lb, n, k, m)
    out = dict(n_trials=len(rows), n_ok=int(OK.sum()), baseline=dict(n=len(base), rate=round(float(np.mean(base)), 3) if base else None,
               ub=round(base_ub, 3)), radius=START_RADIUS, min_n=START_MIN, progress=START_PROGRESS)
    if best is None:
        return dict(out, adopted=False, reason="no candidate with enough trials")
    lb, n, k, m = best
    sel = m & OK
    off = O[sel].mean(0)
    by = {}
    for r, mm in zip(rows, m):
        if mm:
            by.setdefault(r["appr"], []).append(r["ok"])
    rates = {a: dict(n=len(v), rate=round(float(np.mean(v)), 3), lb=round(wilson_lb(sum(v), len(v)), 3)) for a, v in sorted(by.items())}
    appr = str(A[sel][0])
    return dict(out, adopted=bool(lb > base_ub), along=round(float(off[0]), 4), vperp=round(float(off[1]), 4),
                lateral=round(float(off[2]), 4), closed=int(G[sel][0]), n=n, k=k, wilson_lb=round(lb, 3),
                approach=appr, approach_rates=rates, rule="lower bound > baseline's upper bound")


def sector_of(u):
    """45-degree sector of a direction's x, y heading ('-90' = toward -y), or 'v' when it is mostly up / down."""
    if np.linalg.norm(u[:2]) < 0.5 * np.linalg.norm(u):
        return "v"
    a = np.degrees(np.arctan2(u[1], u[0]))
    return str(int(45 * np.round(a / 45)) % 360 if np.round(a / 45) != -4 else 180)


POOLED_OK = 0.5      # worst-sector lower bound at which the pooled best pose is kept
REFINE_MIN = 100     # moves in the chosen cell needed before it is split into 5 mm sub-bins
TOL_BANDS = [0.0, 0.02, 0.04, 0.08]


def learn_contact_tolerance(T, tm, c, use_tool):
    """How often a move toward the target direction moved the object (same test as learn_contact), by how far the
    effector was from the learned contact pose for that direction: bands 0-0.02, 0.02-0.04, 0.04-0.08."""
    B = [[] for _ in TOL_BANDS[:-1]]
    for t in T:
        eff, eff2 = (t["tool"], t["tool2"]) if use_tool else (t["h"], t["h2"])
        u = movable(tm, target_of(tm, t) - t["o"])
        if np.linalg.norm(u) < 0.02:
            continue
        u = u / np.linalg.norm(u)
        de = eff2 - eff
        if np.linalg.norm(de) < 0.01 or np.dot(de, u) < 0.7 * np.linalg.norm(de):
            continue
        vh = contact_frame(u)
        Pc = t["o"] + c["along"] * u + (c["vperp"] * vh if vh is not None else 0)
        i = int(np.searchsorted(TOL_BANDS, np.linalg.norm(eff - Pc), side="right") - 1)
        if i < len(B):
            B[i].append(bool(np.dot(t["o2"] - t["o"], u) > 0.3 * np.dot(de, u)))
    return [dict(band=[TOL_BANDS[i], TOL_BANDS[i + 1]], n=len(b), rate=round(float(np.mean(b)), 3) if b else None)
            for i, b in enumerate(B)]


def wilson_ub(k, n, z=1.96):
    """Upper 95% Wilson bound of a rate k/n."""
    if n == 0:
        return 1.0
    p = k / n
    d = 1 + z * z / n
    return float((p + z * z / (2 * n) + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d)


APPROACH_DIRS = {"+x": [1, 0, 0], "-x": [-1, 0, 0], "+y": [0, 1, 0], "-y": [0, -1, 0]}


def learn_approach_path(T, tm, c, use_tool, min_n=20, pose_of=None, reached=None):
    """How the effector gets to the contact point (or, with `pose_of`, another learned point at the object, as the
    grasp point). Every move sent to it (aim within 0.02 of the contact pose for the
    current object position) from more than 0.03 away is classed by its direction: 'down' (mostly downward) or the
    sideways direction it moved in (+x, -x, +y, -y); it reached the point if it ended within 0.025 of the contact pose
    for the object's new position. The plan comes down from above unless a sideways direction reached it more often:
    its 95% lower bound above the upper bound for 'down' (min_n moves each; 'down' with fewer moves counts as never
    reaching). plate-slide-back: +y (in from the front, under the structure over the plate) 13% of 46 vs down 0.4%
    of 761. handle-pull: the point is under
    the handle - coming down onto it from above hits the handle."""
    by = {}
    for t in T:
        eff, eff2 = (t["tool"], t["tool2"]) if use_tool else (t["h"], t["h2"])
        if pose_of is not None:
            pose = pose_of                    # another learned point at the object (the grasp point)
        else:
            u = movable(tm, target_of(tm, t) - t["o"])
            if np.linalg.norm(u) < 0.02:
                continue
            u = u / np.linalg.norm(u)
            vh = contact_frame(u)
            pose = lambda o, u=u, vh=vh: o + c["along"] * u + (c["vperp"] * vh if vh is not None else 0)
        Pc = pose(t["o"])
        aim = t["a"][:3] - (t["h"] - eff)
        d = Pc - eff
        if np.linalg.norm(aim - Pc) > 0.02 or np.linalg.norm(d) < 0.03:
            continue
        if d[2] < -0.6 * np.linalg.norm(d):
            k = "down"
        else:
            i = int(np.argmax(np.abs(d[:2])))
            k = ("+" if d[i] > 0 else "-") + AXES[i]
        ok = reached(eff2, t["o2"]) if reached is not None else np.linalg.norm(eff2 - pose(t["o2"])) < 0.025
        by.setdefault(k, []).append(bool(ok))
    rates = {k: dict(n=len(v), rate=round(float(np.mean(v)), 3)) for k, v in sorted(by.items())}
    dn = by.get("down", [])
    down_ub = wilson_ub(sum(dn), len(dn)) if len(dn) >= min_n else 0.0
    side = [(wilson_lb(sum(v), len(v)), k) for k, v in by.items() if k != "down" and len(v) >= min_n]
    choice = "down"
    if side and max(side)[0] > down_ub:
        choice = max(side)[1]
    return dict(choice=choice, by_dir=rates, min_n=min_n, rule="side's 95% lower bound > down's upper bound")


STR_OFF = [0.0, 0.03, 0.045, 0.06]                       # hand distance from the contact pose
STR_CMD = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.125, 0.15]      # how far past the contact point the hand was sent


def learn_strength(T, tm, c, use_tool, horizon=20, repo_steps=2):
    """Push / pull strength (every contact family): u = the object->target direction (as in learn_contact). For every
    move that sent the effector (hand, or held tool) along u from within 0.06 of the learned contact pose for u,
    'cmd' = how far past the contact point along u it was sent, 'adv' = how far the object moved along u, and where
    the effector ended relative to the object's new contact pose. Per (offset bin, cmd bin): mean advance and the
    next offset bin (beyond 0.06 = contact lost). Each fixed cmd bin is scored by the expected advance over `horizon`
    steps from offset bin 0, a lost contact costing `repo_steps` steps of repositioning. best_cmd = the best-scoring
    bin; tol = the largest offset whose advance is still >= half of the best bin's at the closest offset; curve =
    mean advance per cmd bin within tol (for short final moves)."""
    nb = len(STR_OFF)

    def ob(x):
        return int(np.searchsorted(STR_OFF, x, side="right") - 1) if x < STR_OFF[-1] else nb - 1

    def pose(o, u):
        vh = contact_frame(u)
        return o + c["along"] * u + (c["vperp"] * vh if vh is not None else 0)
    S = {}
    for t in T:
        eff, eff2 = (t["tool"], t["tool2"]) if use_tool else (t["h"], t["h2"])
        u = movable(tm, target_of(tm, t) - t["o"])
        if np.linalg.norm(u) < 0.02:
            continue
        u = u / np.linalg.norm(u)
        aim = t["a"][:3] - (t["h"] - eff)                # where the effector was sent
        d = aim - eff
        if np.linalg.norm(d) < 0.01 or np.dot(d, u) < 0.7 * np.linalg.norm(d):
            continue
        Pc = pose(t["o"], u)
        off = float(np.linalg.norm(eff - Pc))
        cmd = float(np.dot(aim - Pc, u))
        j = int(np.searchsorted(STR_CMD, cmd, side="right") - 1)
        if off >= STR_OFF[-1] or j < 0 or j >= len(STR_CMD) - 1:
            continue
        S.setdefault((ob(off), j), []).append((float(np.dot(t["o2"] - t["o"], u)),
                                               ob(float(np.linalg.norm(eff2 - pose(t["o2"], u))))))
    rows = []
    for j in range(len(STR_CMD) - 1):
        cells = [S.get((i, j), []) for i in range(nb - 1)]
        if min(len(x) for x in cells) < 10:
            continue
        A = np.array([np.mean([a for a, _ in x]) for x in cells])
        P = np.zeros((nb - 1, nb))
        for i, x in enumerate(cells):
            for _, k in x:
                P[i, k] += 1 / len(x)
        dist = np.zeros(nb + repo_steps)
        dist[0] = 1.0
        tot = 0.0
        for _ in range(horizon):
            new = np.zeros_like(dist)
            for i in range(nb - 1):
                tot += dist[i] * A[i]
                new[:nb] += dist[i] * P[i]
            for r in range(repo_steps):                 # lost -> repositioning steps -> offset bin 0
                new[nb + r] += dist[nb - 1 + r]
            new[0] += dist[nb - 1 + repo_steps]
            dist = new
        rows.append(dict(cmd=[STR_CMD[j], STR_CMD[j + 1]], n=[len(x) for x in cells],
                         adv_by_offset=[round(float(v), 4) for v in A], keep_from_close=round(1 - float(P[0, -1]), 3),
                         advance_over_horizon=round(tot, 3)))
    if not rows:
        return dict(n=sum(len(v) for v in S.values()), best_cmd=None)
    best = max(rows, key=lambda r: r["advance_over_horizon"])
    tol = STR_OFF[1]
    for i in range(1, nb - 1):
        if best["adv_by_offset"][i] >= 0.5 * best["adv_by_offset"][0]:
            tol = STR_OFF[i + 1]
        else:
            break
    k = sum(1 for e in STR_OFF[1:] if e <= tol)
    curve = [[round(sum(r["cmd"]) / 2, 4), round(float(np.mean(r["adv_by_offset"][:k])), 4)] for r in rows]
    for i in range(1, len(curve)):                      # monotone in cmd
        curve[i][1] = max(curve[i][1], curve[i - 1][1])
    return dict(n=sum(len(v) for v in S.values()), horizon=horizon, rows=rows, tol=tol,
                best_cmd=round(sum(best["cmd"]) / 2, 4), best_adv=round(float(np.mean(best["adv_by_offset"][:k])), 4),
                curve=curve)


# ---------------------------------------------------------------- grasp model (reuse analyze_assembly)
def learn_release(T, tm, radius, xy_zone=0.04, dz_edges=tuple(np.round(np.arange(0.0, 0.101, 0.01), 3))):
    """Grasp / insert families: with the hand on the object and the object within xy_zone of the target in x, y (not
    yet within the success radius), how often the next step reached success when the gripper was opened (action < 0)
    vs kept closed, by the object's height above the target (0.01 bins). 'bands' = the heights where opening
    succeeded >= 50% and at least twice as often (n >= 15 each): there the object has to be let go to get in (e.g.
    the fingers cannot follow it into a hole). Elsewhere (e.g. a goal in the air) opening drops it."""
    v = {}
    for t in T:
        tg = target_of(tm, t)
        if tg is None or np.any(np.isnan(tg)):
            continue
        b = bin_of(float(t["o"][2] - tg[2]), list(dz_edges))
        if b is None or np.linalg.norm(t["o"][:2] - tg[:2]) >= xy_zone or np.linalg.norm(t["h"][:2] - t["o"][:2]) > 0.03 \
                or np.linalg.norm(t["o"] - tg) < radius:
            continue
        c = v.setdefault(b, {0: [0, 0], 1: [0, 0]})[int(t["a"][3] < 0)]
        c[0] += 1
        c[1] += int(t["info"].get("success", 0) > 0.5)
    table, bands = {}, []
    for b, x in sorted(v.items()):
        ro = x[1][1] / x[1][0] if x[1][0] else None
        rc = x[0][1] / x[0][0] if x[0][0] else None
        table[f"{dz_edges[b]:.2f}"] = dict(n_open=x[1][0], rate_open=None if ro is None else round(ro, 3),
                                           n_closed=x[0][0], rate_closed=None if rc is None else round(rc, 3))
        if x[1][0] >= 15 and x[0][0] >= 15 and ro >= 0.5 and ro >= 2 * rc:
            bands.append([float(dz_edges[b]), float(dz_edges[b + 1]), round(ro, 3), round(rc, 3), x[1][0], x[0][0]])
    return dict(xy_zone=xy_zone, bands=bands, table=table)


APPROACH_COS = np.cos(np.radians(35))


def learn_approach(T, tm):
    """Grasp / insert families: does the object have to reach the target from one side (along a hole's or peg's axis)?
    Moves with the hand on the object (within 0.08), the object 0.015-0.12 from the target (and carried, unless the
    target is not above it) and the hand sent toward the target (cosine >= 0.7, >= 0.01): 'progress' = success or the
    object got at least half the commanded distance closer. Binned by the side the object came from (within 35 deg of
    +x, -x, +y, -y, +z, -z from the target). A side is REQUIRED when its moves progressed at least twice as often as
    the moves from the other sides and the difference is clear (two-proportion z >= 3; n >= 20 each); the best such side is kept. A side that
    only reflects where objects start (e.g. pick-place: -y 91% vs 85%) fails the 2x test.
    For the required side, from the successful episodes: 'along_before' / 'perp' = the object's median distance
    along that axis / across it one step before the first success, 'line_up' = median distance along it 3 steps
    before (where to line it up before moving in; at least the 1-step distance), from successes that came from that
    side (basketball's earlier successes came from below, which gave a line-up point under the hoop)."""
    rows, rows_d = [], []
    for t in T:
        tg = target_of(tm, t)
        if tg is None or np.any(np.isnan(tg)):
            continue
        rel = t["o"] - tg
        d = float(np.linalg.norm(rel))
        if not 0.015 < d < 0.12 or np.linalg.norm(t["h"] - t["o"]) > 0.08:
            continue
        if t["o"][2] < t["o0"][2] + 0.01 and tg[2] > t["o"][2]:
            continue                                   # still on the table and the target is above: not carried yet
        cmd = t["a"][:3] - t["h"]
        c = float(np.linalg.norm(cmd))
        if c < 0.01 or float(np.dot(cmd, -rel)) / (c * d) < 0.7:
            continue
        ok = t["info"].get("success", 0) > 0.5 or np.linalg.norm(t["o2"] - tg) < d - 0.5 * min(c, d)
        rows.append((rel / d, bool(ok)))
        rows_d.append((rel / d, bool(ok), d))
    sides = {}
    for i, ax in enumerate(AXES):
        for sg in (1, -1):
            al = [ok for u, ok in rows if sg * u[i] > APPROACH_COS]
            ot = [ok for u, ok in rows if not sg * u[i] > APPROACH_COS]
            if len(al) >= 20 and len(ot) >= 20:
                sides[("+" if sg > 0 else "-") + ax] = (round(float(np.mean(al)), 3), round(float(np.mean(ot)), 3),
                                                        len(al), len(ot))
    def zstat(v):
        ra, ro, na, no = v
        pp = (ra * na + ro * no) / (na + no)
        return (ra - ro) / np.sqrt(pp * (1 - pp) * (1 / na + 1 / no) + 1e-12)
    req = [(k, v) for k, v in sides.items() if v[0] >= 2 * v[1] and zstat(v) >= 3]
    out = dict(n=len(rows), sides=sides, side=None)
    if not req:
        return out
    side, (ra, ro, na, no) = max(req, key=lambda kv: kv[1][0])
    i, sg = AXES.index(side[1]), (1 if side[0] == "+" else -1)
    # line-up statistics only from approaches that came from the required side: successful episodes whose object
    # was on that side one step before success (else the moves from that side that made progress)
    by = {}
    for t in T:
        by.setdefault(t["ep"], []).append(t)
    R = {1: [], 3: []}
    for ts in by.values():
        ts = sorted(ts, key=lambda t: t["t"])
        j = next((j for j, t in enumerate(ts) if t["info"].get("success", 0) > 0.5), None)
        if not j:
            continue
        rel1 = ts[j]["o"] - target_of(tm, ts[j])
        if sg * rel1[i] <= APPROACH_COS * np.linalg.norm(rel1):
            continue
        for k in R:
            if j - k + 1 >= 0:
                rel = ts[j - k + 1]["o"] - target_of(tm, ts[j - k + 1])
                R[k].append((sg * rel[i], float(np.linalg.norm(np.delete(rel, i)))))
    if len(R[1]) >= 20 and len(R[3]) >= 20:
        a1, a3, src = np.array(R[1]), np.array(R[3]), "successes from that side"
    else:
        mv = np.array([(sg * u[i] * dd, float(np.linalg.norm(np.delete(u, i))) * dd) for u, ok, dd in rows_d
                       if ok and sg * u[i] > APPROACH_COS])
        if len(mv) < 20:
            return out
        a1 = a3 = mv
        src = "moves from that side that made progress"
    out.update(side=side, rate_along=ra, rate_other=ro, n_along=na, n_other=no, line_up_source=src,
               along_before=round(float(np.median(a1[:, 0])), 3), perp=round(float(np.median(a1[:, 1])), 3),
               line_up=round(float(max(np.median(a3[:, 0]), np.median(a1[:, 0]))), 3))
    return out
    a1, a3 = np.array(R[1]), np.array(R[3])
    out.update(side=side, rate_along=ra, rate_other=ro, n_along=na, n_other=no,
               along_before=round(float(np.median(a1[:, 0])), 3), perp=round(float(np.median(a1[:, 1])), 3),
               line_up=round(float(np.median(a3[:, 0])), 3))
    return out


PLACE_XY = [0.0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08]


def learn_place(T, tm):
    """Grasp / insert families, target BELOW the object (e.g. a hole): how often a downward move with the hand on the
    object, the object within 0.08 of the target in x, y, got it down (success, or the object dropped >= 0.01), by
    the object's x, y distance from the target. Only moves that start with the object at its starting height (not
    already part-way in). 'xy_tol' = the largest distance d such that moves within d succeeded >= 60% and at least
    twice as often as moves beyond d (n >= 10 each side): the data show a rim. Else None: no funnel in this task."""
    rows = []
    for t in T:
        tg = target_of(tm, t)
        if tg is None or np.any(np.isnan(tg)) or tg[2] > t["o"][2] - 0.02 or t["o"][2] < t["o0"][2] - 0.01:
            continue
        dxy = float(np.linalg.norm(t["o"][:2] - tg[:2]))
        if dxy >= PLACE_XY[-1] or np.linalg.norm(t["h"][:2] - t["o"][:2]) > 0.03 or t["a"][2] > t["h"][2] - 0.02 \
                or np.linalg.norm(t["a"][:2] - t["h"][:2]) > 0.04:
            continue
        ok = t["info"].get("success", 0) > 0.5 or t["o2"][2] < t["o"][2] - 0.01
        rows.append((bin_of(dxy, PLACE_XY), ok))
    tab = {}
    for b, ok in rows:
        tab.setdefault(b, [0, 0])
        tab[b][0] += 1
        tab[b][1] += int(ok)
    tol, rin, rout = None, None, None
    for i in range(1, len(PLACE_XY)):                    # cumulative: everything within PLACE_XY[i] vs beyond it
        n_in = sum(v[0] for k, v in tab.items() if k < i)
        n_out = sum(v[0] for k, v in tab.items() if k >= i)
        if n_in < 10 or n_out < 10:
            continue
        r_in = sum(v[1] for k, v in tab.items() if k < i) / n_in
        r_out = sum(v[1] for k, v in tab.items() if k >= i) / n_out
        if r_in >= 0.6 and r_out <= r_in / 2:
            tol, rin, rout = PLACE_XY[i], r_in, r_out
    return dict(xy_edges=PLACE_XY, n=len(rows), xy_tol=tol,
                rate_within=round(rin, 3) if tol else None, rate_beyond=round(rout, 3) if tol else None,
                table={str(b): dict(n=v[0], rate=round(float(v[1] / v[0]), 3)) for b, v in sorted(tab.items())})


def learn_sweep(eps, bin_w=0.02, min_n=20, max_rate=0.10):
    """How high above the object an open hand must pass sideways not to move it. Every open-hand move of more than
    0.03 sideways whose path passes within 0.04 of the object in x, y (not starting and ending over it), the object
    at rest the step before (moved < 2 mm): did the object move more than 5 mm? Binned by the hand's lowest height
    above the object; the answer is the lowest bin from which every bin (with min_n moves) moved it at most
    max_rate of the time. Most grasp tasks: 0.06-0.08; box-close: 0.14 (the lid's handle sticks up)."""
    B = {}
    for rs in eps.values():
        for p, a, b in zip(rs, rs[1:], rs[2:]):
            if a["action"] is None or b["action"] is None or b["action"][3] > 0:
                continue
            h, h2 = arr(a["state"]["hand"]), arr(b["state"]["hand"])
            o, o2, op = arr(a["state"]["obj"]), arr(b["state"]["obj"]), arr(p["state"]["obj"])
            if np.linalg.norm(o - op) > 0.002 or np.linalg.norm((h2 - h)[:2]) < 0.03:
                continue
            if np.linalg.norm((h - o)[:2]) < 0.04 and np.linalg.norm((h2 - o)[:2]) < 0.04:
                continue
            u = (h2 - h)[:2]
            f = float(np.clip(np.dot(o[:2] - h[:2], u) / np.dot(u, u), 0, 1))
            if np.linalg.norm(h[:2] + f * u - o[:2]) > 0.04:
                continue
            k = round(float(np.floor((min(h[2], h2[2]) - o[2]) / bin_w) * bin_w), 3)
            B.setdefault(k, []).append(bool(np.linalg.norm(o2 - o) > 0.005))
    rows = {k: (round(float(np.mean(v)), 3), len(v)) for k, v in sorted(B.items()) if k >= 0 and len(v) >= min_n}
    dz = None
    for k in sorted(rows, reverse=True):
        if rows[k][0] > max_rate:
            break
        dz = k
    return dict(dz=dz, by_dz={f"{k:.2f}": v for k, v in rows.items()})


def learn_grasp(T, eps, tm, use_tool):
    TT, E = [], {}
    for t in T:
        o, o2 = (t["tool"], t["tool2"]) if use_tool else (t["o"], t["o2"])
        tg = target_of(tm, t) if tm.get("axes") else np.zeros(3)
        TT.append(dict(ep=t["ep"], h=t["h"], o=o, g=t["g"], goal=tg, h2=t["h2"], o2=o2, g2=t["g2"], a=t["a"],
                       info=t["info"], r=t["r"]))
    for i, t in enumerate(TT):
        t["next"] = [u for u in TT[i + 1:i + 4] if u["ep"] == t["ep"]]
    for e, rs in eps.items():
        s = rs[0]["state"]
        E[e] = [dict(t=0, state=dict(obj=(s["tool"] if use_tool else s["obj"])))]
    K, rep = AA.analyze(TT, E)
    return K, rep


# ---------------------------------------------------------------- main
MIN_WALL_SPAN = 0.04   # a wall blocks moves along its face: jams spread >= 0.04 across (learned walls 0.05-0.20;
                       # plate-slide-back's two 'walls' were jams within 0.005 / 0.023 of one spot, over the plate)


def learn_walls(eps, T, min_frac=0.025, min_eps=8, run=3):
    """Walls on the plan's path. A jam: in program-guided play (rounds) the hand stayed put (< 4 mm) for `run` steps in
    a row while sent at least 0.06 away, touching nothing (more than 0.06 from the object / tool). Jams are grouped by
    the main sideways direction the hand was sent (+x, -y, ...); a group is a wall if jams happened in at least
    `min_frac` of guided episodes (and `min_eps` episodes) and play also saw the hand more than 0.05 past it. Its
    face: the median coordinate of the jammed hands; 'depth': how much farther in jammed hands got (95th pct);
    'top': the highest hand stuck (any play, jam or single step) moving that way within the face's reach: above it
    moves that way never got stuck.
    reach-wall: 28 of 400 guided episodes jammed toward +y at y 0.72-0.79; the 17 other tasks 0-7 (1.8%), scattered
    at the edge of the reachable space; play saw the hand at y up to 0.93 past it."""
    rounds = {e: rs for e, rs in eps.items() if "round" in str(rs[0].get("source", ""))}
    jams = {}
    for e, rs in rounds.items():
        k = 0
        for a, b in zip(rs, rs[1:]):
            if b["action"] is None:
                continue
            h0, h1, o = arr(a["state"]["hand"]), arr(b["state"]["hand"]), arr(a["state"]["obj"])
            tl = arr(a["state"].get("tool"))
            d = np.array(b["action"][:3], dtype=float) - h0
            ok = (np.linalg.norm(d) > 0.06 and np.linalg.norm(h1 - h0) < 0.004 and np.linalg.norm(h0 - o) > 0.06
                  and (tl is None or np.isnan(tl).any() or np.linalg.norm(h0 - tl) > 0.06))
            k = k + 1 if ok else 0
            if k >= run:
                i = int(np.argmax(np.abs(d[:2])))
                jams.setdefault((i, 1.0 if d[i] > 0 else -1.0), []).append((e, h0))
    H2 = np.array([t["h2"] for t in T])
    walls, summary = [], {}
    for (i, sg), js in sorted(jams.items()):
        name = ("+" if sg > 0 else "-") + AXES[i]
        neps = len({e for e, _ in js})
        summary[name] = neps
        if neps < max(min_eps, min_frac * len(rounds)):
            continue
        H = np.array([h for _, h in js])
        face = float(np.median(H[:, i]))
        j = 1 - i
        lo, hi = (float(v) for v in np.percentile(H[:, j], [5, 95]))
        if hi - lo < MIN_WALL_SPAN:
            continue          # every jam at one spot: the hand pinned there, not a wall face blocking moves along it
        depth = float(np.percentile(sg * (H[:, i] - face), 95))
        past = int(np.sum((sg * (H2[:, i] - face) > depth + 0.05) & (H2[:, j] >= lo - 0.05) & (H2[:, j] <= hi + 0.05)))
        if past < 50:
            continue
        # every stuck step (any play) moving that way, at the face (from 0.03 before it to depth after), across it
        tops = [t["h"][2] for t in T
                if np.linalg.norm(t["a"][:3] - t["h"]) > 0.06 and np.linalg.norm(t["h2"] - t["h"]) < 0.004
                and sg * (t["a"][i] - t["h"][i]) > 0.5 * np.linalg.norm(t["a"][:2] - t["h"][:2])
                and -0.03 <= sg * (t["h"][i] - face) <= depth + 0.01 and lo - 0.05 <= t["h"][j] <= hi + 0.05
                and np.linalg.norm(t["h"] - t["o"]) > 0.06]
        walls.append(dict(dir=name, axis=AXES[i], face=round(face, 3), depth=round(depth, 3),
                          top=round(float(max(tops)), 3), n_stuck=len(tops), across=[round(lo, 3), round(hi, 3)],
                          n_jams=len(js), n_eps=neps, n_past=past))
    # moves toward +x jammed at about the same place as moves toward -x (faces within 0.05): the hand was pinned
    # there whichever way it was sent, not stopped by a wall facing one way (coffee-pull: +x at 0.016, -x at 0.041,
    # over the mug)
    pinned = {w["dir"] for w in walls for v in walls if w["axis"] == v["axis"] and w["dir"] != v["dir"]
              and abs(w["face"] - v["face"]) < 0.05}
    walls = [w for w in walls if w["dir"] not in pinned]
    return dict(walls=walls, jammed_episodes_by_dir=summary, n_guided=len(rounds), pinned=sorted(pinned))


def learn_carry_walls(T, min_n=100, min_rate=0.15, max_spread=0.10):
    """Walls met while carrying. A carrying move: gripper commanded closed, the object under the hand (within 0.03 in
    x, y, less than 0.08 below it) and lifted more than 0.02 above where it started, the hand sent more than 0.06
    sideways. It is blocked if the hand advanced less than a quarter of the way (of at most 0.10) toward where it was
    sent. Grouped by the main sideways direction; a wall if at least `min_n` moves, at least `min_rate` of them
    blocked, and the blocked hands bunched along that axis (10-90% within `max_spread`). Face: their median
    coordinate; 'top': the highest of them within 0.03 of the face (blocks elsewhere are not this wall; the 90th percentile left push-wall's top at 0.089 while pucks carried at
    0.11 still hit the wall, and rising there while wedged flung the puck off the table). pick-place-wall +y 48% blocked at y 0.718-0.724,
    shelf-place +y 24% (the shelf's front), bin-picking +x 28% (the bin's side); the other grasp tasks <= 8%."""
    G = {}
    for t in T:
        r, d = t["h"] - t["o"], t["a"][:3] - t["h"]
        if not (t["a"][3] > 0 and np.linalg.norm(r[:2]) < 0.03 and 0 < r[2] < 0.08 and t["o"][2] > t["o0"][2] + 0.02):
            continue
        n = np.linalg.norm(d[:2])
        if n < 0.06:
            continue
        i = int(np.argmax(np.abs(d[:2])))
        prog = float(np.dot((t["h2"] - t["h"])[:2], d[:2]) / n)
        G.setdefault((i, 1.0 if d[i] > 0 else -1.0), []).append((prog < 0.25 * min(n, 0.10), t["h"], t["ep"]))
    walls, summary = [], {}
    for (i, sg), ms in sorted(G.items()):
        name = ("+" if sg > 0 else "-") + AXES[i]
        B = np.array([h for b, h, _ in ms if b])
        summary[name] = [len(ms), round(len(B) / len(ms), 3)]
        if len(ms) < min_n or len(B) < min_rate * len(ms):
            continue
        lo10, hi90 = np.percentile(B[:, i], [10, 90])
        if hi90 - lo10 > max_spread:
            continue
        face = float(np.median(B[:, i]))
        j = 1 - i
        lo, hi = (float(v) for v in np.percentile(B[:, j], [5, 95]))
        H = np.array([h for _, h, _ in ms])
        walls.append(dict(kind="carry", dir=name, axis=AXES[i], face=round(face, 3),
                          depth=round(float(np.percentile(sg * (B[:, i] - face), 95)), 3),
                          top=round(float(np.max(B[np.abs(B[:, i] - face) <= 0.03, 2])), 3),
                          across=[round(lo, 3), round(hi, 3)],
                          n_stuck=int(len(B)), n_jams=int(len(B)), n_eps=len({e for b, _, e in ms if b}),
                          n_past=int(np.sum(sg * (H[:, i] - face) > 0.05)), n_moves=len(ms),
                          rate=round(len(B) / len(ms), 3)))
    return walls, summary


def learn_plan(eps, min_n=100, margin=0.05):
    """Push family: push the object (contact plan, guided rounds 'mw_round*') or hold it and carry it low (grasp
    plan, guided rounds 'mw_hold_round*')? The share of guided episodes that reached success under each; 'hold' only
    if it beat 'contact' by more than `margin` with at least `min_n` episodes each. push-back: grasp exploration
    succeeded in 50 of 400 episodes vs pokes ...; dragging the puck with open fingers followed only toward -y."""
    runs = {"contact": [], "hold": []}
    for e, rs in eps.items():
        src = str(rs[0].get("source", ""))
        k = "hold" if src.startswith("mw_hold_round") else "contact" if src.startswith("mw_round") else None
        if k:
            runs[k].append(any((r["info"] or {}).get("success", 0) > 0.5 for r in rs))
    rates = {k: (round(sum(v) / len(v), 3) if v else None, len(v)) for k, v in runs.items()}
    ok = all(len(v) >= min_n for v in runs.values())
    choice = "hold" if ok and rates["hold"][0] > rates["contact"][0] + margin else "contact"
    return dict(choice=choice, rates=rates, margin=margin, min_n=min_n)


def analyze(env_name, play_dir="play_mw", robot_from=None):
    cfg = TASKS[env_name]
    # start-pose probes (mw_play --probe start) are read only by learn_start_pose: the other learners see the same
    # play as before they existed
    eps = {e: v for e, v in load(env_name, play_dir).items() if not e.startswith(START_TAG)}
    T = transitions(eps)
    K = dict(env=env_name, family=cfg["family"], n_episodes=len(eps), n_transitions=len(T),
             has_gripper_reading=bool(cfg["gripper"]))
    rep = []
    tm = learn_target(T, eps, cfg)
    K["target"] = tm
    tm["fixed_axes"] = learn_fixed_axes(T)
    if tm.get("axes"):
        rep.append(f"target: {tm['point']} is measured; from {tm['source']} over {tm['n_episodes']} episodes; "
                   + ", ".join(f"{ax} = {a['anchor']} {a['offset']:+.3f} (spread {a['spread']:.3f})"
                               for ax, a in tm["axes"].items()))
        K["success"] = learn_success(T, tm, cfg)
        rep.append(f"success: distance < {K['success']['radius']} (n_success={K['success']['n_success']}, "
                   f"{K['success']['distance_source']})")
    else:
        rep.append(f"target: NOT learned ({tm})")
        K["success"] = dict(radius=None, n_success=0)
    G, grep = learn_grasp(T, eps, tm, use_tool=cfg["family"] == "tool")
    for k in ("controller", "floor", "gripper", "held_model", "grasp", "carry", "object", "success_held"):
        K[k] = G.get(k)
    if K.get("grasp") is not None and cfg["family"] != "tool":
        sw = learn_sweep(eps)
        K["grasp"]["sweep_dz"], K["grasp"]["sweep_by_dz"] = sw["dz"], sw["by_dz"]
        rep.append(f"sweep: an open hand passing sideways over the object at rest moved it by height above it "
                   f"{sw['by_dz']} -> pass over it at least {sw['dz']} above")
    # the grasp learner is shared with analyze_assembly.py, whose report says 'wrench': here it is the task's object
    rep += [r.replace("wrench", "object") for r in grep
            if r.split(":")[0] in ("controller", "floor", "gripper", "held", "grasp", "carry")]
    # R1: the table height is the lowest height the hand reaches in play (1st percentile). The blocked-move median
    # above also counts fixtures under the hand (button box, drawer, door frame), so it is kept only as 'stopped_median'.
    # (as check_consistency R1) the table is measured away from the target (> 0.20 in x, y); a fixture at the target
    # that lets the hand lower (a hole) is a separate fact: the lowest height within 0.08 of it, if 0.02+ lower
    dtg = [(np.linalg.norm(t["h2"][:2] - target_of(tm, t)[:2]) if tm.get("axes") else np.inf, t["h2"][2]) for t in T]
    far = [z for d, z in dtg if not d <= 0.20]
    hz = np.array(far if len(far) >= 100 else [z for _, z in dtg])
    K["floor"] = dict(K.get("floor") or {}, stopped_median=(K.get("floor") or {}).get("hand_min_z"),
                      hand_min_z=round(float(np.percentile(hz, 1)), 3),
                      source="1st percentile of hand z in play more than 0.20 from the target in x, y")
    rep.append(f"floor: the lowest hand height in play away from the target is z~{K['floor']['hand_min_z']} "
               f"(1st percentile, n={len(hz)})")
    K["obstacles"] = ob = learn_walls(eps, T)
    cw, ob["carry_moves_by_dir"] = learn_carry_walls(T)
    ob["walls"] += [w for w in cw if w["dir"] not in {v["dir"] for v in ob["walls"]}]
    rep.append("walls: " + ("; ".join(f"guided moves toward {w['dir']} jammed at {w['axis']}~{w['face']} (up to "
                                       f"{w['depth']} deeper) in {w['n_eps']} episodes, {w['across']} across; stuck "
                                       f"hands up to z {w['top']} (n={w['n_stuck']}); hand seen past it {w['n_past']} "
                                       f"times" if w.get("kind") != "carry" else
                                       f"carrying moves toward {w['dir']} blocked at {w['axis']}~{w['face']} "
                                       f"({w['n_stuck']} of {w['n_moves']}), {w['across']} across; blocked hands "
                                       f"up to z {w['top']} (90th pct)" for w in ob["walls"]) or "none")
               + f" (jammed guided episodes by direction {ob['jammed_episodes_by_dir']} of {ob['n_guided']}; "
               f"carrying moves [n, blocked share] by direction {ob['carry_moves_by_dir']})")
    near = [z for d, z in dtg if d < 0.08]
    if len(near) >= 50 and np.percentile(near, 1) < K["floor"]["hand_min_z"] - 0.02:
        K["floor"]["near_target"] = dict(radius=0.08, min_z=round(float(np.percentile(near, 1)), 3), n=len(near))
        rep.append(f"floor: within 0.08 of the target in x, y the hand went down to z~{K['floor']['near_target']['min_z']} "
                   f"(n={len(near)}): something at the target lets it go lower")
    if cfg["family"] in ("push", "press", "linear", "rotate"):
        K["plan"] = learn_plan(eps)
        rep.append(f"plan: guided play success by plan {K['plan']['rates']} -> {K['plan']['choice']}")
    if (cfg["family"] in ("grasp", "insert") or K.get("plan", {}).get("choice") == "hold") and tm.get("axes"):
        K["place"] = pl = learn_place(T, tm)
        pl["release"] = rl = learn_release(T, tm, K["success"]["radius"])
        pl["approach"] = ap = learn_approach(T, tm)
        rep.append(f"approach: progress of moves toward the target by the side the object came from "
                   f"(rate, rate from other sides, n, n other): {ap['sides']} -> "
                   + (f"must come from {ap['side']} ({ap['rate_along']:.0%} vs {ap['rate_other']:.0%}); one step before "
                      f"success {ap['along_before']} out along it and {ap['perp']} across, 3 steps before {ap['line_up']} out"
                      if ap["side"] else "no required side"))
        rep.append(f"release: object within {rl['xy_zone']} of the target in x, y: opening beat keeping closed at heights "
                   f"{[(b[0], b[1]) for b in rl['bands']] or 'none'} above the target ([lo, hi, rate open, rate closed, "
                   f"n open, n closed]: {rl['bands']}); by height {rl['table']}")
        rep.append(f"place: target below the object: a downward move on it got it down {pl['rate_within']:.0%} of the "
                   f"time within {pl['xy_tol']} of the target in x, y vs {pl['rate_beyond']:.0%} farther (n={pl['n']}); "
                   f"by bin {pl['table']}" if pl["xy_tol"] else
                   f"place: no rim found (n={pl['n']}, by bin {pl['table']}): no x, y alignment rule")
    if not cfg["gripper"]:
        # no reading in this task: the gripper's response is a robot fact learned from other tasks' play
        src = robot_from or "knowledge/llf-metaworld-pick-place-v2.json"
        K["gripper"] = json.load(open(src))["gripper"]
        K["gripper"]["learned_from"] = pathlib.Path(src).stem
        rep.append(f"gripper: no reading in this task; response learned from {K['gripper']['learned_from']} play")
    if cfg["family"] in ("push", "rotate"):
        K["coast"] = learn_coast(T)
        rep.append(f"coast: with nothing touching it the object's next step is {K['coast']['rate']} x its last step "
                   f"(n={K['coast']['n']})")
    if cfg["family"] == "rotate":
        K["hinge"] = learn_hinge(T)
        rep.append(f"hinge: {K['hinge']}")
    if cfg["family"] in ("push", "press", "linear", "rotate", "tool") and tm.get("axes"):
        # strength probes start at the contact pose already learned, so they would bias the pose table: the pose is
        # learned without them, the strength (below) from all play
        # the hold plan's data (grasp exploration, hold rounds) is carrying, not pushing: with it 'closed right over
        # the puck' became push's contact pose (534 moves) and the contact plan lowered a closed hand onto the puck
        Tc = [t for t in T if not t["ep"].startswith(("strength", "explore_grasp", "mw_hold_round"))]
        K["contact"] = learn_contact(Tc, tm, use_tool=cfg["family"] == "tool",
                                     floor_z=None if cfg["family"] == "tool" else (K.get("floor") or {}).get("hand_min_z"))
        c = K["contact"]
        if c.get("along") is not None:
            c["by_offset"] = learn_contact_tolerance(Tc, tm, c, use_tool=cfg["family"] == "tool")
            c["approach"] = learn_approach_path(Tc, tm, c, use_tool=cfg["family"] == "tool")
            rep.append(f"approach path: reached the contact point by direction {c['approach']['by_dir']} -> "
                       f"{c['approach']['choice']}")
        rep.append(f"contact: from n={c.get('n')} moves toward the target direction, the object followed most "
                   f"reliably ({c.get('success_rate')}, n={c.get('cell_n')}) with the "
                   f"{'tool' if cfg['family'] == 'tool' else 'hand'} {c.get('along')} along the object->target "
                   f"direction and {c.get('vperp')} up across it, gripper {'closed' if c.get('closed_rate') else 'open'}; "
                   f"object moves {c.get('gain_ratio')} per unit of motion; typical contact offset {c.get('rel_median')}; "
                   f"moved by distance from the contact pose {c.get('by_offset')}")
        if c.get("along") is not None:
            K["strength"] = sg = learn_strength([t for t in T if not t["ep"].startswith(("explore_grasp", "mw_hold_round"))],
                                                tm, c, use_tool=cfg["family"] == "tool")
            rep.append(f"strength: best push = hand sent {sg.get('best_cmd')} past the contact point "
                       f"({sg.get('best_adv')} object advance per step); contact tolerance {sg.get('tol')}; "
                       f"curve {sg.get('curve')}")
        if cfg["family"] != "tool" and c.get("along") is not None:
            sp = learn_start_pose(start_trials(env_name, play_dir, K))
            if sp:
                c["start_pose"] = sp
                rep.append(f"start pose (probes from rest): {sp}")
                if sp["adopted"]:
                    c["pose_from_moves"] = dict(along=c["along"], vperp=c["vperp"], closed_rate=c["closed_rate"],
                                                approach=c["approach"]["choice"])
                    c["along"], c["vperp"], c["lateral"] = sp["along"], sp["vperp"], sp["lateral"]
                    c["closed_rate"] = float(sp["closed"])
                    c["approach"] = dict(c["approach"], choice=sp["approach"], by_dir=sp["approach_rates"], source="start_pose")
                    c["vp_window"] = [round(sp["vperp"] - START_RADIUS, 4), round(sp["vperp"] + START_RADIUS, 4)]
    return K, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--play", default="play_mw")
    ap.add_argument("--out", default="knowledge_mw")
    a = ap.parse_args()
    env_name = full(a.env)
    K, rep = analyze(env_name, a.play)
    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    json.dump(K, open(out / f"{env_name}.json", "w"), indent=1, default=float)
    text = f"{env_name}: {K['n_episodes']} episodes, {K['n_transitions']} transitions\n" + "\n".join("- " + r for r in rep)
    open(out / f"{env_name}_report.txt", "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
