"""Closed-loop waypoint controller for the 50 Meta-World (LLF-Bench) Sawyer tasks.

act() returns [x, y, z, gripper]. x, y, z is the absolute end-effector target and
gripper is -1 (open) to 1 (closed). Each task maps to a primitive that builds a list
of waypoints from the initial observation. The current waypoint is found each call by
replaying the episode history, so act() keeps no state between calls.

Offsets are engineering estimates. They have not been tuned against the simulator.
"""
import math
import re
import numpy as np

OPEN, CLOSE = -1.0, 1.0
NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


# --------------------------------------------------------------------- parsing
def parse(v):
    if isinstance(v, (int, float)):
        return np.array([float(v)])
    if isinstance(v, (list, tuple, np.ndarray)):
        return np.asarray(v, dtype=float).ravel()
    return np.array([float(x) for x in NUM.findall(str(v))], dtype=float)


def get(o, *keys, default=None):
    for k in keys:
        if k in o:
            a = parse(o[k])
            if a.size:
                return a
    return None if default is None else np.asarray(default, dtype=float)


def v3(*a):
    return np.array(a, dtype=float)


def hand(o):
    return get(o, "hand_pos", default=[0.0, 0.6, 0.2])[:3]


def obj(o, *keys, default=(0.0, 0.6, 0.02)):
    a = get(o, *keys, default=default)
    if a.size == 2:
        a = np.append(a, default[2])
    return a[:3]


# ----------------------------------------------------------------- waypoints
# A waypoint is (pos, grip, tol, dwell). Advance once the hand has been within tol
# of pos for more than dwell steps, or after TIMEOUT steps on that waypoint.
TIMEOUT = 7


def W(p, g=OPEN, tol=0.02, dwell=0):
    return (np.asarray(p, dtype=float), float(g), float(tol), int(dwell))


def track(wps, obs_seq, ret_idx=False):
    idx, near, spent = 0, 0, 0
    for o in obs_seq[:-1]:
        if idx >= len(wps) - 1:
            break
        p, _, tol, d = wps[idx]
        spent += 1
        near = near + 1 if np.linalg.norm(hand(o) - p) < tol else 0
        if near > d or spent >= TIMEOUT + d:
            idx, near, spent = idx + 1, 0, 0
    return idx if ret_idx else wps[idx]


# ----------------------------------------------------------------- primitives
def reach(goal, via_z=None):
    wps = []
    if via_z is not None:
        wps.append(W([goal[0], goal[1] - 0.08, via_z], CLOSE, 0.04))
    wps.append(W(goal, CLOSE, 0.005, 50))
    return wps


def pick_place(o_pos, goal, off=(0, 0, 0), lift=0.15, release=False, pre=None):
    """Grasp at o_pos + off, lift to z=lift, optionally pass via pre, settle at goal."""
    g = o_pos + np.asarray(off, dtype=float)
    wps = [W(g + v3(0, 0, 0.10), OPEN, 0.02),
           W(g, OPEN, 0.012),
           W(g, CLOSE, 0.03, 2),
           W([g[0], g[1], max(lift, g[2] + 0.02)], CLOSE, 0.03)]
    top = max(lift, goal[2])
    if pre is not None:
        wps.append(W(pre, CLOSE, 0.03))
    else:
        wps.append(W([goal[0], goal[1], top], CLOSE, 0.03))
    wps.append(W(goal, CLOSE, 0.01, 1))
    if release:
        wps += [W(goal, OPEN, 0.05, 2), W(goal + v3(0, 0, 0.1), OPEN, 0.02, 50)]
    else:
        wps.append(W(goal, CLOSE, 0.002, 50))
    return wps


def push(o_pos, goal, z=0.03, back=0.06, over=0.03, grip=CLOSE):
    """Get behind the object, opposite the goal direction, and push it to the goal."""
    d = goal[:2] - o_pos[:2]
    d = d / (np.linalg.norm(d) + 1e-9)
    b = np.append(o_pos[:2] - d * back, z)
    end = np.append(goal[:2] + d * over, z)
    return [W(b + v3(0, 0, 0.12), grip, 0.02),
            W(b, grip, 0.015),
            W(end, grip, 0.01, 50)]


def press(p, approach, depth, grip=CLOSE):
    """Line up at p + approach, then drive to p + depth."""
    a = p + np.asarray(approach, dtype=float)
    return [W(a, grip, 0.02), W(p + np.asarray(depth, dtype=float), grip, 0.003, 50)]


def path(p, rel_pts, grips, tol=0.02):
    """Follow offsets from p. The last waypoint is held."""
    wps = [W(p + np.asarray(r, dtype=float), g, tol) for r, g in zip(rel_pts, grips)]
    q, g, _, _ = wps[-1]
    wps[-1] = W(q, g, 0.002, 50)
    return wps


def grasp_then(o_pos, off, rel_after, lift=0.06):
    """Grasp at o_pos + off, then move through absolute or computed points."""
    g = o_pos + np.asarray(off, dtype=float)
    wps = [W(g + v3(0, 0, 0.10), OPEN, 0.02), W(g, OPEN, 0.012),
           W(g, CLOSE, 0.03, 2), W(g + v3(0, 0, lift), CLOSE, 0.03)]
    for p in rel_after[:-1]:
        wps.append(W(p, CLOSE, 0.03))
    wps.append(W(rel_after[-1], CLOSE, 0.002, 50))
    return wps


# ------------------------------------------------------- closed-loop tasks
def _avg_obs(seq):
    """Average the first few post-reset frames to suppress observation noise."""
    frames = seq[1:5] if len(seq) > 1 else seq[:1]
    out = dict(frames[-1])
    for k in list(out):
        try:
            arrs = [parse(f[k]) for f in frames if k in f]
            if arrs and arrs[0].size and all(a.shape == arrs[0].shape for a in arrs):
                out[k] = np.mean(arrs, axis=0)
        except Exception:
            pass
    return out


def arc_push(obs0, seq, key, approach, off, dir0, step=0.06):
    """Approach, then push ahead of the object along its observed motion (hinge/arc following)."""
    p0 = obj(obs0, key)
    wps = [W(p0 + np.asarray(a, dtype=float), CLOSE, 0.025, 1) for a in approach]
    idx = track(wps + [W(p0, CLOSE)], seq, ret_idx=True)
    if idx < len(wps):
        return wps[idx][0], CLOSE
    pc = obj(seq[-1], key)
    d = pc - p0
    n = np.linalg.norm(d)
    u0 = np.asarray(dir0, dtype=float)
    u = d / n if n > 0.015 else u0 / (np.linalg.norm(u0) + 1e-9)
    return pc + np.asarray(off, dtype=float) + step * u, CLOSE


def dyn_door_open(obs0, seq):
    def tgt(q):
        return obj(q, "door_pos") + v3(-0.05, 0, 0)

    def eng(q):
        h, t = hand(q), tgt(q)
        return np.linalg.norm(h[:2] - t[:2]) < 0.12 and abs(h[2] - t[2]) < 0.03
    o = seq[-1]
    h, t = hand(o), tgt(o)
    if any(eng(q) for q in seq[1:]):
        c = complex(*(t[:2] - tgt(obs0)[:2]))
        u = -(c / abs(c)) ** 2 if abs(c) > 0.02 else complex(-1.0, 0.0)
        return t + v3(0.07 * u.real, 0.07 * u.imag, 0.0), CLOSE
    if np.linalg.norm(h[:2] - t[:2]) > 0.12:
        return t + v3(0.06, 0.02, 0.2), CLOSE
    return t + v3(0.06, 0.02, 0.0), CLOSE


def dyn_push(obs0, seq, key, z=0.03, back=0.07):
    o = seq[-1]
    h, b, g = hand(o), obj(o, key), obj(o, "goal_pos")
    d = g[:2] - b[:2]
    d = d / (np.linalg.norm(d) + 1e-9)
    rel = h[:2] - b[:2]
    along = float(rel @ d)
    lat = float(np.linalg.norm(rel - along * d))
    if -0.09 < along < -0.015 and lat < 0.025 and h[2] < z + 0.035:
        return np.append(b[:2] + d * 0.08, z), CLOSE
    behind = b[:2] - d * back
    if np.linalg.norm(h[:2] - behind) > 0.03:
        return np.append(behind, 0.12), CLOSE
    return np.append(behind, z), CLOSE


def dyn_lever(obs0, seq, r=0.2, lead=0.45, back=0.04):
    """Push the lever tip around its hinge (pivot r ahead in +y) and stop it at 90 degrees."""
    p0 = obj(obs0, "lever_pos")
    appr = [W(p0 + v3(0, -0.12, -0.09), CLOSE, 0.025, 1), W(p0 + v3(0, 0.0, -0.09), CLOSE, 0.025, 1)]
    idx = track(appr + [W(p0, CLOSE)], seq, ret_idx=True)
    if idx < len(appr):
        return appr[idx][0], CLOSE
    P = p0 + v3(0, r, 0)
    pc = obj(seq[-1], "lever_pos")
    th = math.atan2(pc[2] - P[2], P[1] - pc[1])
    th = min(max(th, 0.0), math.pi / 2)
    tt = min(th + lead, math.pi / 2)
    tip = P + v3(0, -r * math.cos(tt), r * math.sin(tt))
    tan = v3(0, math.sin(tt), math.cos(tt))
    return tip - back * tan, CLOSE


DYNAMIC = {
    "door-open": dyn_door_open,
    "soccer": lambda o0, s: dyn_push(o0, s, "ball_pos"),
    "lever-pull": dyn_lever,
    "door-lock": lambda o0, s: arc_push(o0, s, "lock_pos", [(0, -0.04, 0.06)],
                                        (0, -0.04, 0.01), (0, 0, -1), 0.07),
    "door-unlock": lambda o0, s: arc_push(o0, s, "lock_pos", [(-0.07, -0.02, 0.06), (-0.07, -0.02, -0.01)],
                                          (-0.02, -0.02, -0.01), (0.9, 0, 0.4), 0.07),
}


# ------------------------------------------------------------ task config
def _hoop(o):
    hx = get(o, "hoop_x", default=[0.0])[0]
    hyz = get(o, "hoop_yz", default=[0.9, 0.25])
    return v3(hx, hyz[0], hyz[1])


def _shelf(o, y, z):
    return v3(get(o, "shelf_x", default=[0.0])[0], y, z)


TASK_CONFIG = {
    "assembly": lambda o: pick_place(obj(o, "wrench_pos"), obj(o, "peg_pos") + v3(0.13, 0, 0.05),
                                     off=(-0.01, 0, 0), lift=0.25, release=True,
                                     pre=obj(o, "peg_pos") + v3(0.13, 0, 0.22)),
    "basketball": lambda o: pick_place(obj(o, "ball_pos"), _hoop(o) + v3(0, -0.06, 0.03),
                                       off=(0, 0, 0.01), lift=0.30, release=True,
                                       pre=_hoop(o) + v3(0, -0.06, 0.1)),
    "bin-picking": lambda o: pick_place(obj(o, "cube_pos"), v3(0.12, 0.7, 0.12),
                                        lift=0.18, release=True),
    "box-close": lambda o: pick_place(obj(o, "lid_pos"), obj(o, "box_pos", default=(0, 0.8, 0.0)) * v3(1, 1, 0) + v3(0, 0, 0.16),
                                      off=(0, 0, 0.0), lift=0.28, release=True),
    "button-press": lambda o: press(obj(o, "button_pos"), (0, -0.10, 0), (0, 0.06, 0)),
    "button-press-topdown": lambda o: press(obj(o, "button_pos"), (0, 0, 0.10), (0, 0, -0.08)),
    "button-press-topdown-wall": lambda o: press(obj(o, "button_pos"), (0, -0.02, 0.10), (0, -0.02, -0.08)),
    "button-press-wall": lambda o: path(obj(o, "button_pos"),
                                        [(0, -0.15, 0.10), (0, -0.04, 0.10), (0, -0.04, 0.02), (0, 0.10, 0.02)],
                                        [CLOSE] * 4),
    "coffee-button": lambda o: press(obj(o, "button_pos"), (0, -0.10, 0), (0, 0.06, 0)),
    "coffee-pull": lambda o: pick_place(obj(o, "mug_pos"), obj(o, "target_pos") + v3(0, 0, 0.05),
                                        off=(0, -0.01, 0.05), lift=0.10),
    "coffee-push": lambda o: pick_place(obj(o, "mug_pos"), obj(o, "goal_xy", default=(0, 0.75, 0.0)) + v3(0, 0, 0.05),
                                        off=(0, -0.01, 0.05), lift=0.08),
    "dial-turn": lambda o: path(obj(o, "dial_pos"),
                                [(-0.05, 0.03, 0.15), (-0.05, 0.03, 0.04), (0.02, 0.0, 0.04),
                                 (0.05, -0.06, 0.04)],
                                [CLOSE] * 4),
    "disassemble": lambda o: grasp_then(obj(o, "wrench_pos"), (-0.01, 0, 0),
                                        [obj(o, "wrench_pos") + v3(-0.01, 0, 0.25)], lift=0.10),
    "door-close": lambda o: path(obj(o, "goal_pos"),
                                  [(-0.30, -0.18, 0.05), (-0.30, -0.18, 0.0), (-0.203, -0.181, 0.0),
                                   (-0.119, -0.133, 0.0), (-0.07, -0.05, 0.0), (-0.05, -0.03, 0.0)],
                                  [CLOSE] * 6, tol=0.03),
    "door-lock": lambda o: press(obj(o, "lock_pos"), (0, -0.04, 0.05), (0, -0.04, -0.15)),
    "door-unlock": lambda o: path(obj(o, "lock_pos"),
                                  [(-0.05, -0.04, 0.05), (-0.05, -0.04, 0.0), (0.12, -0.04, 0.0)],
                                  [CLOSE] * 3),
    "door-open": lambda o: path(obj(o, "door_pos"),
                                [(0.0, 0.02, 0.12), (0.0, 0.02, 0.0), (-0.015, -0.10, 0.0), (-0.06, -0.21, 0.0),
                                 (-0.13, -0.30, 0.0), (-0.22, -0.37, 0.0), (-0.32, -0.42, 0.0)],
                                [CLOSE] * 7),
    "drawer-close": lambda o: path(obj(o, "drwr_pos"),
                                   [(0, -0.06, 0.12), (0, -0.06, 0.0), (0, 0.22, 0.0)],
                                   [CLOSE] * 3),
    "drawer-open": lambda o: path(obj(o, "drwr_pos"),
                                  [(0, 0.0, 0.12), (0, 0.0, -0.01), (0, -0.20, -0.01)],
                                  [OPEN, OPEN, OPEN]),
    "faucet-close": lambda o: path(obj(o, "faucet_pos"),
                                   [(0.06, 0.0, 0.08), (0.05, 0.0, 0.0), (-0.05, 0.005, 0.0),
                                    (-0.13, 0.05, 0.0), (-0.18, 0.15, 0.0)],
                                   [CLOSE] * 5),
    "faucet-open": lambda o: path(obj(o, "faucet_pos"),
                                  [(-0.06, 0.0, 0.08), (-0.05, 0.0, 0.0), (0.05, 0.005, 0.0),
                                   (0.13, 0.05, 0.0), (0.18, 0.15, 0.0)],
                                  [CLOSE] * 5),
    "hammer": lambda o: grasp_then(obj(o, "hammer_pos"), (-0.04, 0, 0.0),
                                   [v3(0.04, 0.62, 0.12), v3(0.04, 0.72, 0.12), v3(0.04, 0.86, 0.12)]),
    "hand-insert": lambda o: pick_place(obj(o, "obj_pos"), obj(o, "goal_pos"), lift=0.12),
    "handle-press": lambda o: press(obj(o, "handle_pos"), (0, -0.02, 0.06), (0, -0.02, -0.18)),
    "handle-press-side": lambda o: press(obj(o, "handle_pos"), (0.02, 0, 0.06), (0.02, 0, -0.12)),
    "handle-pull": lambda o: path(obj(o, "handle_pos"),
                                  [(0, -0.10, -0.03), (0, 0.0, -0.03), (0, 0.0, 0.15)],
                                  [CLOSE] * 3),
    "handle-pull-side": lambda o: path(obj(o, "handle_pos"),
                                       [(0.10, 0.0, -0.03), (0.0, 0.0, -0.03), (0.0, 0.0, 0.15)],
                                       [CLOSE] * 3),
    "lever-pull": lambda o: path(obj(o, "lever_pos"),
                                 [(0, -0.15, -0.09), (0, -0.05, -0.09), (0, -0.05, 0.03),
                                  (0, 0.0, 0.13), (0, 0.06, 0.22), (0, 0.12, 0.30)],
                                 [CLOSE] * 6),
    "peg-insert-side": lambda o: grasp_then(obj(o, "peg_pos"), (0, 0, 0),
                                            [obj(o, "goal_pos") + v3(0.28, 0, 0.0),
                                             obj(o, "goal_pos") + v3(0.10, 0, 0.0)], lift=0.12),
    "peg-unplug-side": lambda o: grasp_then(obj(o, "peg_pos"), (-0.02, 0, -0.01),
                                            [obj(o, "peg_pos") + v3(0.18, 0, 0.0)], lift=0.0),
    "pick-out-of-hole": lambda o: pick_place(obj(o, "puck_pos"), obj(o, "goal_pos"), lift=0.20),
    "pick-place": lambda o: pick_place(obj(o, "puck_pos"), obj(o, "goal_pos"), lift=0.15),
    "pick-place-wall": lambda o: pick_place(obj(o, "puck_pos"), obj(o, "goal_pos"), lift=0.30),
    "plate-slide": lambda o: push(obj(o, "puck_pos"), _shelf(o, 0.85, 0.015), z=0.03, back=0.05),
    "plate-slide-back": lambda o: path(obj(o, "puck_pos"),
                                        [(0, -0.065, 0.125), (0, -0.065, 0.025), (0, -0.23, 0.025)],
                                        [CLOSE] * 3),
    "plate-slide-back-side": lambda o: push(obj(o, "puck_pos"), obj(o, "goal_pos", default=(0.05, 0.6, 0.015)),
                                             z=0.03, back=0.05, over=0.07),
    "plate-slide-side": lambda o: push(obj(o, "puck_pos"), v3(-0.3, 0.6, 0.015), z=0.03, back=0.05),
    "push": lambda o: pick_place(obj(o, "puck_pos"), obj(o, "goal_pos") + v3(0, 0, 0.01), lift=0.04),
    "push-back": lambda o: pick_place(obj(o, "puck_pos"), obj(o, "goal_pos") + v3(0, 0, 0.01), lift=0.04),
    "push-wall": lambda o: pick_place(obj(o, "obj_pos"), obj(o, "goal_pos") + v3(0, 0, 0.01), lift=0.18),
    "reach": lambda o: reach(obj(o, "goal_pos")),
    "reach-wall": lambda o: reach(obj(o, "goal_pos"), via_z=0.30),
    "shelf-place": lambda o: pick_place(obj(o, "block_pos"), _shelf(o, 0.82, 0.30), lift=0.32,
                                        release=True, pre=_shelf(o, 0.70, 0.32)),
    "soccer": lambda o: push(obj(o, "ball_pos"), obj(o, "goal_pos"), z=0.03, back=0.06, over=0.06),
    "stick-pull": lambda o: grasp_then(obj(o, "stick_pos"), (0, 0, 0),
                                       [obj(o, "obj_pos") * v3(1, 1, 0) + v3(-0.12, -0.02, 0.10),
                                        obj(o, "obj_pos") * v3(1, 1, 0) + v3(-0.12, 0.08, 0.10),
                                        obj(o, "goal_pos") * v3(1, 1, 0) + v3(0.04, -0.01, 0.10)],
                                       lift=0.10),
    "stick-push": lambda o: grasp_then(obj(o, "stick_pos"), (0, 0, 0),
                                       [v3(obj(o, "stick_pos")[0], obj(o, "obj_pos")[1], 0.12),
                                        obj(o, "goal_pos") * v3(1, 1, 0) + v3(-0.18, 0, 0.12)],
                                       lift=0.10),
    "sweep": lambda o: pick_place(obj(o, "cube_pos"), obj(o, "goal_pos") * v3(1, 1, 0) + v3(0, 0, 0.05),
                                  lift=0.06),
    "sweep-into": lambda o: pick_place(obj(o, "cube_pos"), obj(o, "goal_pos") + v3(0, 0, 0.03),
                                       lift=0.06, release=True),
    "window-close": lambda o: path(obj(o, "wndw_pos"),
                                   [(0.06, -0.06, 0.0), (0.06, 0.0, 0.0), (-0.25, 0.0, 0.0)],
                                   [CLOSE] * 3),
    "window-open": lambda o: path(obj(o, "wndw_pos"),
                                  [(-0.06, -0.06, 0.0), (-0.06, 0.0, 0.0), (0.25, 0.0, 0.0)],
                                  [CLOSE] * 3),
}


# ----------------------------------------------------------------- entry point
def act(task_name: str, obs: dict, step: int, history: list) -> list:
    name = task_name.replace("-v2", "").replace("-v3", "").strip().lower()
    seq0 = [h[0] for h in history] + [obs]
    obs0 = _avg_obs(seq0)
    dyn = DYNAMIC.get(name)
    if dyn is not None:
        try:
            p, g = dyn(obs0, seq0)
        except Exception:
            p, g = hand(obs), CLOSE
        out = np.clip(np.append(np.asarray(p, dtype=float)[:3], g), -1.0, 1.0)
        return [0.0 if math.isnan(x) else float(x) for x in out]
    builder = TASK_CONFIG.get(name)
    if builder is None:
        g = get(obs, "goal_pos")
        return [float(x) for x in np.clip(np.append(g[:3] if g is not None else hand(obs), CLOSE), -1, 1)]
    try:
        wps = builder(obs0)
    except Exception:
        wps = [W(hand(obs), OPEN, 0.01, 50)]
    seq = [h[0] for h in history] + [obs]
    p, g, _, _ = track(wps, seq)
    out = np.clip(np.append(np.asarray(p, dtype=float)[:3], g), -1.0, 1.0)
    out = [0.0 if math.isnan(x) else float(x) for x in out]
    return out
