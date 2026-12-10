"""
mw_play.py - play collection for ANY Meta-World task (generic version of collect_play.py). NO expert policy, NO
env feedback, NO env instruction.

Task knowledge used: mw_tasks.py (what the observation keys mean, the family) and that an action is
[x, y, z, g]. The exploration does not know where hidden targets are, how to grasp or which side to push from:
every height, offset, direction and gripper value is drawn at random; analyze_mw.py finds what works.

Explorers (re-randomized macros, mixed with purely random targets):
  reach          random points around the goal and anywhere in the workspace
  grasp / insert approach the object, close, carry it toward the goal (or a random point if the goal is
                 unknown or partial), random heights and gripper values
  push / press / linear / rotate
                 "pokes": go to a random point beside the object (random side, height and distance), then move
                 through it in a random direction for a few steps, gripper open or closed at random; sometimes
                 close the gripper first (grab-and-move)
  tool           grasp the tool, then poke the object with it (random side and direction)
--program follows a feedback program's suggested action with noise (program-guided rounds), as collect_play.py.
--probe strength (push family): measures push strength. Each probe puts the hand at the contact pose learned from
                 earlier play (knowledge_mw/, K["contact"]) plus a random offset, pushes 1-4 steps with a random
                 commanded advance (0-0.15 past the contact point) in a random horizontal direction (toward the goal
                 half the time), then lifts, holds or backs off and watches the object for 3 steps. Noise 0.02 on
                 every move. analyze_mw.learn_strength reads it (source tag starting with 'strength').

--probe approach (grasp / insert): grasp, carry to a line-up point on a side of the learned target drawn uniformly
                 from +-x, +-y, +-z, then move in; see ApproachProbe.
--probe pose (contact families): contact-pose probes - start offsets uniform in a box around the object in the
                 object->target frame (learned target), then a push along that direction; see PoseProbe.

Writes play_mw/<env>/play_<tag>.jsonl (separate from play_data/, which the task-specific programs use), one JSON line per step:
    {source, episode, seed, t, state:{hand, gripper, gcmd, obj, goal, tool}, action, reward, info, done}
goal is [x, y, z] with null for axes the observation does not give.

    python mw_play.py --env drawer-open --episodes 400 --seed_start 1000 --tag explore
    python mw_play.py --env drawer-open --program feedback_mw.py --noise 0.02 --episodes 200 --seed_start 3000 --tag mw_round1
"""
import argparse
import json
import pathlib
import re
import warnings

import numpy as np

from mw_tasks import TASKS, full

warnings.filterwarnings("ignore")
import llfbench as gym  # noqa: E402

_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?")
AX = {"x": 0, "y": 1, "z": 2}
G_VALUES = [-1.0, -0.5, 0.0, 0.5, 1.0]


def obs_dict(o):
    if isinstance(o, dict):
        o = o.get("text", o)
    return json.loads(o) if isinstance(o, str) else o


def vec(x):
    return [float(v) for v in _NUM.findall(str(x))]


def parse(cfg, o, gcmd):
    d = obs_dict(o)
    goal = [None, None, None]
    for k, axes in cfg["goal"]:
        v = vec(d[k])
        for a, val in zip(axes, v):
            goal[AX[a]] = val
    return dict(hand=vec(d["hand_pos"]), gripper=vec(d[cfg["gripper"]])[0] if cfg["gripper"] else None,
                gcmd=gcmd, obj=vec(d[cfg["obj"]]), goal=goal, tool=vec(d[cfg["tool"]]) if cfg["tool"] else None)


def clean_info(info):
    out = {}
    for k, v in info.items():
        if k == "video":
            continue
        try:
            a = np.asarray(v, dtype=float)
            if a.size == 1:
                out[k] = float(a.reshape(-1)[0])
        except Exception:
            pass
    return out


def rand_target(r):
    return np.array([r.uniform(-0.35, 0.35), r.uniform(0.4, 0.95), r.uniform(0.0, 0.35)])


class Explorer:
    def __init__(self, cfg, rng, succ_offsets=None):
        self.cfg, self.r = cfg, rng
        self.fam = cfg["family"]
        self.succ = succ_offsets or []      # --near_success: object - goal at past successes (grasp / insert)

    def reset(self, st):
        r = self.r
        self.p = dict(p_random=r.uniform(0.0, 0.25), p_flip=r.uniform(0.0, 0.15), xy_noise=r.uniform(0.0, 0.03),
                      hover=r.uniform(0.0, 0.15), grasp_dz=r.uniform(-0.04, 0.06), g_open=r.choice(G_VALUES),
                      g_close=r.choice(G_VALUES), carry_z=r.uniform(0.0, 0.3), final_dz=r.uniform(-0.1, 0.1),
                      rand_goal=rand_target(r), aim_off=self.aim_offset())
        self.new_poke(st)
        self.phase, self.k = 0, 0

    def aim_offset(self):
        """Where to put the object relative to the goal key: the key itself, a random offset (the success point
        may be offset from the key, e.g. a ring around a peg), or near a past success (--near_success)."""
        r = self.r
        if self.succ and r.random() < 0.7:
            return np.array(self.succ[r.integers(len(self.succ))]) + r.normal(0, 0.02, 3)
        if r.random() < 0.5:
            return np.zeros(3)
        return np.array([r.uniform(-0.15, 0.15), r.uniform(-0.15, 0.15), r.uniform(-0.1, 0.15)])

    def new_poke(self, st):
        r = self.r
        u = r.normal(0, 1, 3)
        if r.random() < 0.6:
            u[2] = 0.0                    # mostly horizontal pushes
        elif r.random() < 0.5:
            u[:2] *= 0.2                  # some mostly vertical ones
        u /= np.linalg.norm(u) + 1e-9
        self.poke = dict(u=u, back=r.uniform(0.0, 0.07), side=r.normal(0, 0.015, 3), dz=r.uniform(-0.05, 0.06),
                         step=r.uniform(0.03, 0.15), n=int(r.integers(2, 7)), g=r.choice([-1.0, 1.0]),
                         grab=r.random() < 0.25, k=0, phase=0)

    def goal_or_random(self, st):
        g = np.array([v if v is not None else np.nan for v in st["goal"]], dtype=float)
        rg = self.p["rand_goal"]
        return np.where(np.isnan(g), rg, g)

    def act(self, st):
        r, p = self.r, self.p
        hand, obj = np.array(st["hand"]), np.array(st["obj"])
        if r.random() < p["p_random"]:
            return [*rand_target(r), r.choice(G_VALUES)]
        if self.fam == "reach":
            g = self.goal_or_random(st)
            tgt = g + r.normal(0, 0.05 + p["xy_noise"], 3) if r.random() < 0.7 else rand_target(r)
            return [*tgt, r.choice(G_VALUES)]
        if self.fam in ("grasp", "insert"):
            return self.grasp_act(st, obj, self.goal_or_random(st) + p["aim_off"])
        if self.fam == "tool":
            tool = np.array(st["tool"])
            if self.phase < 2:                         # grasp the tool first
                return self.grasp_act(st, tool, None)
            return self.poke_act(st, obj, eff=tool, hand=hand)
        return self.poke_act(st, obj, eff=hand, hand=hand)

    def grasp_act(self, st, obj, goal):
        r, p = self.r, self.p
        hand = np.array(st["hand"])
        n = r.normal(0, p["xy_noise"], 2)
        self.k += 1
        if self.phase == 0:
            tgt, g = [obj[0] + n[0], obj[1] + n[1], obj[2] + p["hover"]], p["g_open"]
            if self.k >= r.integers(1, 4):
                self.phase, self.k = 1, 0
        elif self.phase == 1:
            tgt, g = [obj[0] + n[0] / 2, obj[1] + n[1] / 2, obj[2] + p["grasp_dz"]], p["g_close"]
            if self.k >= r.integers(1, 4):
                self.phase, self.k = 2, 0
        elif goal is None:                               # tool: phase 2 onward is handled by poke_act
            return self.poke_act(st, np.array(st["obj"]), eff=np.array(st["tool"]), hand=hand)
        elif self.phase == 2:
            off = goal - obj
            tgt, g = [hand[0] + off[0] + n[0], hand[1] + off[1] + n[1], p["carry_z"]], p["g_close"]
            if self.k >= r.integers(1, 5):
                self.phase, self.k = 3, 0
        else:
            off = goal - obj + [0.0, 0.0, p["final_dz"]]
            tgt, g = [hand[0] + off[0] + n[0], hand[1] + off[1] + n[1], hand[2] + off[2]], p["g_close"]
            if self.k >= r.integers(2, 5):
                self.reset(st)
        if r.random() < p["p_flip"]:
            g = r.choice(G_VALUES)
        return [*tgt, g]

    def poke_act(self, st, obj, eff, hand):
        """Put the effector (hand or held tool) beside obj, then move it through obj along u."""
        r, q = self.r, self.poke
        u = q["u"]
        P = obj - u * q["back"] + q["side"] + np.array([0, 0, q["dz"]])   # where the effector should start
        to_hand = hand - eff                                                 # keep the hand-effector offset
        g = q["g"]
        if q["phase"] == 0:                       # above P, then down to P
            above = P + [0, 0, 0.12]
            tgt = above if np.linalg.norm((eff - P)[:2]) > 0.03 and eff[2] < P[2] + 0.08 else P
            if np.linalg.norm(eff - P) < 0.025 or q["k"] > 6:
                q["phase"], q["k"] = (1 if q["grab"] else 2), 0
            q["k"] += 1
            return [*(tgt + to_hand), g if not self.fam == "tool" else 1.0]
        if q["phase"] == 1:                       # grab: close the gripper in place
            q["phase"] = 2
            return [*hand, 1.0]
        q["k"] += 1                               # move through the object
        if q["k"] > q["n"]:
            self.new_poke(st)
        gg = 1.0 if (q["grab"] or self.fam == "tool") else g
        return [*(hand + u * q["step"]), gg]


class PoseProbe:
    """Contact-pose probes (every contact family; analyze_mw keeps them for the pose table). Uses only the target
    learned from exploration (K['target']). Each probe starts the hand at an offset drawn UNIFORMLY in a box around the
    object in the object->target frame (along -0.15..0.02, up across -0.08..0.10, sideways N(0, 0.015)), so the pose
    table sees every start equally, then moves 0-0.15 past that start along the object->target direction (+ noise
    0.1) for 1-4 steps, then lifts, holds or backs off. Random exploration rarely pushes a button 0.06 in front of and
    0.05 below its observed point in the right direction; this does it on purpose without knowing where it works."""

    def __init__(self, K, rng, noise, wide=False, at_pose=False, grid=False):
        import analyze_mw as M
        self.M, self.tm, self.r, self.noise, self.wide = M, K["target"], rng, noise, wide
        # pose_approach: start AT the learned contact pose (+-5 mm), reached from a direction drawn uniformly from
        # down / +x / -x / +y / -y - the data analyze_mw.learn_approach_path needs (moves aimed at the pose itself;
        # the box probes aim around the object, so handle-pull-side got ~20 sideways moves per direction)
        self.c = K.get("contact") if at_pose else None
        # pose_grid: start offsets uniform in world x, y (+-0.10) and height (-0.04..+0.03) around the object's point,
        # pushed along the movable direction (analyze_mw.learn_side_offset: on which side of a vertically pushed
        # object's point the hand has to be - play rarely put the hand level with handle-pull-side's handle)
        self.grid = grid

    def reset(self, st):
        def arr(v):
            return np.array([np.nan if x is None else x for x in v], dtype=float) if v is not None else None
        t = dict(o0=arr(st["obj"]), h0=arr(st["hand"]), goal=arr(st["goal"]), tool0=arr(st["tool"]))
        self.T = self.M.target_of(self.tm, t)
        self.new(st)

    def new(self, st):
        r = self.r
        u = self.T - np.array(st["obj"]) if not np.any(np.isnan(self.T)) else r.normal(0, 1, 3)
        u = u / (np.linalg.norm(u) + 1e-9) + r.normal(0, 0.1, 3)
        u = u / np.linalg.norm(u)
        v = np.array([0.0, 0.0, 1.0]) - u[2] * u
        v = v / np.linalg.norm(v) if np.linalg.norm(v) > 0.3 else np.cross(u, [1.0, 0.0, 0.0])
        v = v / (np.linalg.norm(v) + 1e-9)
        w = np.cross(u, v)
        side = r.uniform(-0.08, 0.08) if self.wide else r.normal(0, 0.015)   # pose_wide: along a bar / lever too
        self.q = dict(u=u, off=r.uniform(-0.15, 0.02) * u + r.uniform(-0.08, 0.10) * v + side * w,
                      cmd=r.uniform(0.0, 0.15), n=int(r.integers(1, 5)), after=r.choice(["lift", "hold", "back"]),
                      phase=0, k=0, g=r.choice([-1.0, 1.0]),
                      # how to reach the start point: down from above, or sideways moving +x/-x/+y/-y from 0.08 out
                      appr=r.choice(["down", "down", "+x", "-x", "+y", "-y"]))
        if self.grid:
            um = self.M.movable(self.tm, u)
            self.q["u"] = um / np.linalg.norm(um) if np.linalg.norm(um) > 0.1 else u
            self.q["off"] = np.array([r.uniform(-0.1, 0.1), r.uniform(-0.1, 0.1), r.uniform(-0.04, 0.03)])
            self.q["appr"] = r.choice(["down", "+x", "-x", "+y", "-y"])
            self.q["cmd"] = r.uniform(0.05, 0.2)
        if self.c:
            self.q["appr"] = r.choice(["down", "+x", "-x", "+y", "-y"])
            self.q["jit"] = r.uniform(-0.005, 0.005, 3)

    def act(self, st):
        q, r = self.q, self.r
        hand, obj = np.array(st["hand"]), np.array(st["obj"])
        P = obj + q["off"]
        if self.c and q["phase"] == 0 and not np.any(np.isnan(self.T)):
            u = self.M.movable(self.tm, self.T - obj)
            if np.linalg.norm(u) > 0.02:
                u = u / np.linalg.norm(u)
                vh = self.M.contact_frame(u)
                P = obj + self.c["along"] * u + (self.c["vperp"] * vh if vh is not None else 0) + q["jit"] + np.asarray(self.c.get("side_offset") or 0.0)
                q["u"], q["off"] = u, P - obj
        q["k"] += 1
        if q["phase"] == 0 and q["appr"] != "down":   # sideways: over a start point 0.08 out, down, then in
            D = np.array({"+x": [1, 0, 0], "-x": [-1, 0, 0], "+y": [0, 1, 0], "-y": [0, -1, 0]}[q["appr"]], float)
            S = P - D * 0.08
            rel = hand - S
            al = float(np.dot(rel, D))
            if np.linalg.norm(hand - P) < 0.02 or (-0.01 <= al <= 0.09 and np.linalg.norm(rel - al * D) < 0.02):
                tgt = P
            elif np.linalg.norm((hand - S)[:2]) < 0.02:
                tgt = S
            elif hand[2] < S[2] + 0.04:
                tgt = np.array([hand[0], hand[1], S[2] + 0.08])
            else:
                tgt = np.array([S[0], S[1], max(S[2] + 0.08, hand[2])])
            if np.linalg.norm(hand - P) < 0.03 or q["k"] > 10:
                q["phase"], q["k"] = 1, 0
                q["start"] = hand.copy()
        elif q["phase"] == 0:                    # above P, then down to P
            far = np.linalg.norm((hand - P)[:2]) > 0.03
            tgt = P + [0, 0, 0.12] if far and hand[2] < P[2] + 0.08 else P
            if (not far and abs(hand[2] - P[2]) < 0.03) or q["k"] > 8:
                q["phase"], q["k"] = 1, 0
                q["start"] = hand.copy()
        elif q["phase"] == 1:                    # move along u from where the hand started
            tgt = q["start"] + q["u"] * q["cmd"] * min(1.0, q["k"] / q["n"] * 2)
            if q["k"] >= q["n"]:
                q["phase"], q["k"] = 2, 0
        else:
            tgt = {"lift": hand + [0, 0, 0.15], "hold": hand, "back": hand - q["u"] * 0.06 + [0, 0, 0.03]}[q["after"]]
            if q["after"] == "lift" and q["k"] > 1:
                tgt = hand
            if q["k"] >= 3:
                self.new(st)
        tgt = np.asarray(tgt, dtype=float) + r.normal(0, self.noise, 3)
        return [*tgt, q["g"]]


START_NOISE = 0.005


class StartProbe:
    """Start-pose probes (contact families; analyze_mw.learn_start_pose reads them). ONE trial per episode, so it always
    starts with the object at rest - the situation the program's first push is in. Drawn per trial: the effector's
    offset from the object in the push frame (analyze_mw.pose_frame: along the object->target direction u, across it
    'up' (e2), across it sideways (e3); for a vertical u, e2 / e3 are world x / y), the approach (down from above, or
    sideways from 0.08 out along +-x / +-y) and the gripper (open / closed). 20% of trials sit at the pose learned so
    far (the baseline the learner compares with); in later rounds (earlier play_start* files exist) 60% are drawn
    within ~1 cm of earlier trials that worked, the rest uniform. Then it pushes like the program: up to 12 steps
    aimed at the same offset from the object's CURRENT position plus u * the learned push strength, re-aimed every
    step. The pose-move learner pools moves made after the object had moved (handle-pull: the hand above a raised
    handle 'followed' it, so the learned pose landed on top of the grip bar at rest)."""

    BOX = dict(along=(-0.09, 0.06), vperp=(-0.06, 0.10), lateral=(-0.08, 0.08))

    def __init__(self, K, rng, noise, focus=()):
        import analyze_mw as M
        self.M, self.K, self.tm, self.r, self.noise = M, K, K["target"], rng, noise
        self.c = K.get("contact") or {}
        self.hg = (K.get("hinge") or {}) if (K.get("hinge") or {}).get("circle") else None
        self.cmd = (K.get("strength") or {}).get("best_cmd") or 0.03
        gk = K["gripper"]
        self.gv = {0: gk["open_value"], 1: gk["close_value"]}
        self.focus = list(focus)

    def reset(self, st):
        def arr(v):
            return np.array([np.nan if x is None else x for x in v], dtype=float) if v is not None else None
        self.o0 = arr(st["obj"])
        t = dict(o0=self.o0, h0=arr(st["hand"]), goal=arr(st["goal"]), tool0=arr(st["tool"]))
        self.T = self.M.target_of(self.tm, t)
        r = self.r
        x = r.uniform()
        if x < 0.2 and self.c.get("along") is not None:
            kind, off = "baseline", [self.c["along"], self.c["vperp"], self.c.get("lateral") or 0.0]
            if self.c.get("lateral") is None and self.M.contact_frame(self.u_at(self.o0)) is None:
                off[1] = 0.0                   # the program ignores 'vperp' for a vertical push (old frame)
            off = list(np.array(off) + r.uniform(-0.005, 0.005, 3))
            g = int(self.c.get("closed_rate", 0) >= 0.5)
        elif x < 0.5 and self.c.get("candidates"):
            # a top cell of the pose-from-moves table, tested from rest; that table knows how far to the side the hand
            # was ('lat') but not which way, so the side is drawn: +-e3 (and +-e2 when the push is vertical, where
            # the old frame has no 'up' axis)
            cd = self.c["candidates"][r.integers(len(self.c["candidates"]))]
            vert = self.M.contact_frame(self.u_at(self.o0)) is None
            vp, lat = (0.0 if vert else cd["vperp"]), 0.0
            if cd["lat"] > 0.01 and r.uniform() < 2 / 3:    # else centred, as the program used the cell
                side = r.integers(4 if vert else 2)
                if side < 2:
                    lat = cd["lat"] * (1 if side == 0 else -1)
                else:
                    vp = cd["lat"] * (1 if side == 2 else -1)
            kind, off, g = "candidate", list(np.array([cd["along"], vp, lat]) + r.uniform(-0.005, 0.005, 3)), cd["closed"]
        elif x < 0.8 and self.focus:
            f = self.focus[r.integers(len(self.focus))]
            kind, off, g = "focus", list(np.array(f["off"]) + r.normal(0, 0.008, 3)), f["g"]
        else:
            kind, off, g = "uniform", [r.uniform(*self.BOX[k]) for k in ("along", "vperp", "lateral")], int(r.integers(2))
        appr = f["appr"] if kind == "focus" else str(r.choice(["down", "+x", "-x", "+y", "-y"]))
        if kind == "baseline":
            appr = (self.c.get("approach") or {}).get("choice", "down")
        self.q = dict(kind=kind, off=[round(float(v), 4) for v in off], g=g, appr=appr, phase=0, k=0, pushes=0)

    def u_at(self, obj):
        u = self.M.hinge_dir(self.hg, obj, self.T, self.o0) if self.hg else None
        if u is None:
            u = self.M.movable(self.tm, self.T - obj)
            n = np.linalg.norm(u)
            u = u / n if n > 1e-6 else np.array([0.0, 0.0, 1.0])
        return u

    def info(self):
        return dict(kind=self.q["kind"], off=self.q["off"], g=self.q["g"], appr=self.q["appr"], phase=self.q["phase"])

    def act(self, st):
        q, r = self.q, self.r
        hand, obj = np.array(st["hand"]), np.array(st["obj"])
        u = self.u_at(obj)
        P = obj + self.M.frame_offset(u, *q["off"])
        fz = (self.K.get("floor") or {}).get("hand_min_z")
        if fz is not None and P[2] < fz:              # as feedback_mw.floor_clamp: the hand stops at the floor
            P[2] = fz
        q["k"] += 1
        if q["phase"] == 0 and q["appr"] != "down":        # sideways: over a start point 0.08 out, down, then in
            D = np.array({"+x": [1, 0, 0], "-x": [-1, 0, 0], "+y": [0, 1, 0], "-y": [0, -1, 0]}[q["appr"]], float)
            S = P - D * 0.08
            rel = hand - S
            al = float(np.dot(rel, D))
            if np.linalg.norm(hand - P) < 0.02 or (-0.01 <= al <= 0.09 and np.linalg.norm(rel - al * D) < 0.02):
                tgt = P
            elif np.linalg.norm((hand - S)[:2]) < 0.02:
                tgt = S
            elif hand[2] < S[2] + 0.04:
                tgt = np.array([hand[0], hand[1], S[2] + 0.08])
            else:
                tgt = np.array([S[0], S[1], max(S[2] + 0.08, hand[2])])
            # blocked going down at the start point: move in from here (as feedback_mw.side_approach)
            moved = np.linalg.norm(hand - q["last"]) if q.get("last") is not None else 1.0
            q["still"] = q.get("still", 0) + 1 if moved < 0.003 else 0
            q["last"] = hand.copy()
            if np.linalg.norm((hand - S)[:2]) < 0.02 and q["still"] >= 2:
                tgt = P
            if np.linalg.norm(hand - P) < 0.02 or q["k"] > 10:
                q["phase"], q["k"] = 1, 0
        elif q["phase"] == 0:                                # above P, then down to P
            far = np.linalg.norm((hand - P)[:2]) > 0.02
            tgt = P + [0, 0, 0.12] if far and hand[2] < P[2] + 0.08 else P
            if np.linalg.norm(hand - P) < 0.02 or q["k"] > 8:
                q["phase"], q["k"] = 1, 0
        if q["phase"] == 1:                                  # push like the program, re-aimed every step
            tgt = P + u * self.cmd
            q["pushes"] += 1
        if q["phase"] == 2:
            tgt = hand
        tgt = np.asarray(tgt, dtype=float) + r.normal(0, self.noise, 3)
        return [*tgt, self.gv[q["g"]]]


class ApproachProbe:
    """Approach probes (grasp / insert families; analyze_mw.learn_approach reads them like any play). Uses the target
    and the grasp learned so far (K['target'], K['grasp'], K['gripper']). Grasp the object, lift it, carry it to a
    line-up point on a side of the target drawn UNIFORMLY from +-x, +-y, +-z (jitter 0.3, 0.04-0.15 out), then move
    it toward the target for 3 steps of 0.02-0.06, then let go and start again. Neither exploration nor the program
    ever brings an object in from above, so the side test could not see that basketball needs it."""

    SIDES = [np.array(v, dtype=float) for v in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1])]

    def __init__(self, K, rng, noise):
        import analyze_mw as M
        self.M, self.K, self.r, self.noise = M, K, rng, noise

    def reset(self, st):
        def arr(v):
            return np.array([np.nan if x is None else x for x in v], dtype=float) if v is not None else None
        t = dict(o0=arr(st["obj"]), h0=arr(st["hand"]), goal=arr(st["goal"]), tool0=arr(st["tool"]))
        self.T = self.M.target_of(self.K["target"], t)
        self.new()

    def new(self):
        r = self.r
        sd = self.SIDES[r.integers(6)] + r.normal(0, 0.3, 3)
        self.q = dict(L=self.T + sd / np.linalg.norm(sd) * r.uniform(0.04, 0.15), step=r.uniform(0.02, 0.06),
                      phase=0, k=0)

    def act(self, st):
        q, r, gk, gr = self.q, self.r, self.K["gripper"], self.K["grasp"]
        hand, obj = np.array(st["hand"]), np.array(st["obj"])
        op, cl = gk["open_value"], gk["close_value"]
        q["k"] += 1
        ph = q["phase"]
        if ph == 0:                                   # over the object, open
            tgt, g = np.array([obj[0], obj[1], obj[2] + 0.12]), op
            if np.linalg.norm((hand - tgt)[:2]) < 0.02 or q["k"] > 4:
                q["phase"], q["k"] = 1, 0
        elif ph == 1:                                 # down, open
            tgt, g = np.array([obj[0], obj[1], obj[2] + gr["best_target_dz"]]), op
            if hand[2] - obj[2] < gr["close_max_start_dz"] or q["k"] > 3:
                q["phase"], q["k"] = 2, 0
        elif ph == 2:                                 # close
            tgt, g = hand.copy(), cl
            if q["k"] >= 2:
                q["phase"], q["k"] = 3, 0
        elif ph == 3:                                 # lift, then carry to the line-up point (rising first if low)
            dest = q["L"]
            if obj[2] < max(dest[2], self.T[2]) + 0.05 and np.linalg.norm((dest - obj)[:2]) > 0.05 and q["k"] <= 2:
                dest = np.array([obj[0], obj[1], max(dest[2], self.T[2]) + 0.08])
            off = dest - obj
            off = off * min(1.0, 0.12 / (np.linalg.norm(off) + 1e-9))
            tgt, g = hand + off, cl
            if np.linalg.norm(q["L"] - obj) < 0.02 or q["k"] > 8:
                q["phase"], q["k"] = 4, 0
        elif ph == 4:                                 # move in toward the target
            u = self.T - obj
            tgt, g = hand + u / (np.linalg.norm(u) + 1e-9) * min(q["step"], np.linalg.norm(u)), cl
            if q["k"] >= 3:
                q["phase"], q["k"] = 5, 0
        else:                                         # let go, rise, start again
            tgt, g = hand + [0, 0, 0.1], op
            if q["k"] >= 2:
                self.new()
        tgt = np.asarray(tgt, dtype=float) + r.normal(0, self.noise, 3)
        return [*tgt, g]


class ToolPoseProbe:
    """Contact-pose probes for the tool family (as PoseProbe, with the held tool as the effector). Uses the target and
    the grasp learned so far (K['target'], K['grasp'], K['gripper']). Grasp the tool (open over it, down, close),
    lift it, then repeatedly: put the tool at an offset drawn UNIFORMLY in a box around the object in the
    object->target frame (along -0.25..0.10, up across -0.06..0.15, sideways N(0, 0.04)), coming down from above,
    move it 0-0.2 along the object->target direction for 1-4 steps, then lift it; re-grasp if it was dropped.
    stick-pull: random pokes with the stick moved the object to its target once in 800 episodes."""

    def __init__(self, K, rng, noise, strength=False):
        import analyze_mw as M
        self.M, self.K, self.r, self.noise, self.strength = M, K, rng, noise, strength

    def reset(self, st):
        def arr(v):
            return np.array([np.nan if x is None else x for x in v], dtype=float) if v is not None else None
        t = dict(o0=arr(st["obj"]), h0=arr(st["hand"]), goal=arr(st["goal"]), tool0=arr(st["tool"]))
        self.T = self.M.target_of(self.K["target"], t)
        self.phase, self.k, self.off0 = 0, 0, None
        self.new(st)

    def new(self, st):
        r = self.r
        u = self.T - np.array(st["obj"])
        u = u / (np.linalg.norm(u) + 1e-9) + r.normal(0, 0.1, 3)
        u = u / np.linalg.norm(u)
        v = np.array([0.0, 0.0, 1.0]) - u[2] * u
        v = v / np.linalg.norm(v) if np.linalg.norm(v) > 0.3 else np.cross(u, [1.0, 0.0, 0.0])
        v = v / (np.linalg.norm(v) + 1e-9)
        w = np.cross(u, v)
        if self.strength:
            # strength mode (--probe tool_strength): start at the learned tool contact pose (+- 0.02) and push 1-6
            # steps with a random advance 0-0.15 past it, as StrengthProbe does for the hand
            c = self.K["contact"]
            self.q = dict(u=u, off=c["along"] * u + c["vperp"] * v + r.normal(0, 0.02, 3), cmd=r.uniform(0.0, 0.15),
                          n=int(r.integers(1, 7)), phase=0, k=0, per_step=True)
            return
        self.q = dict(u=u, off=r.uniform(-0.25, 0.10) * u + r.uniform(-0.06, 0.15) * v + r.normal(0, 0.04) * w,
                      cmd=r.uniform(0.0, 0.2), n=int(r.integers(1, 5)), phase=0, k=0)

    def act(self, st):
        r, gk, gr = self.r, self.K["gripper"], self.K["grasp"]
        hand, obj, tool = np.array(st["hand"]), np.array(st["obj"]), np.array(st["tool"])
        op, cl = gk["open_value"], gk["close_value"]
        self.k += 1
        if self.phase >= 3 and self.off0 is not None and np.linalg.norm(tool - hand - self.off0) > 0.05:
            self.phase, self.k, self.off0 = 0, 0, None              # the tool was dropped: grasp it again
        if self.phase == 0:                                       # over the tool, open
            tgt, g = np.array([tool[0], tool[1], tool[2] + 0.12]), op
            if np.linalg.norm((hand - tgt)[:2]) < 0.02 or self.k > 4:
                self.phase, self.k = 1, 0
        elif self.phase == 1:                                     # down, open
            tgt, g = np.array([tool[0], tool[1], tool[2] + gr["best_target_dz"]]), op
            if hand[2] - tool[2] < gr["close_max_start_dz"] or self.k > 3:
                self.phase, self.k = 2, 0
        elif self.phase == 2:                                     # close
            tgt, g = hand.copy(), cl
            if self.k >= 2:
                self.phase, self.k, self.off0 = 3, 0, tool - hand
        else:                                                     # probe with the held tool
            q = self.q
            to_hand = hand - tool
            P = obj + q["off"]
            q["k"] += 1
            if q["phase"] == 0:                                   # above P, then down to P
                far = np.linalg.norm((tool - P)[:2]) > 0.03
                t2 = P + [0, 0, 0.12] if far and tool[2] < P[2] + 0.08 else P
                if (not far and abs(tool[2] - P[2]) < 0.03) or q["k"] > 8:
                    q["phase"], q["k"], q["start"] = 1, 0, tool.copy()
            elif q["phase"] == 1:                                 # move along u
                if q.get("per_step"):                             # strength: each step 'cmd' past the contact pose
                    c = self.K["contact"]
                    uu = self.T - obj
                    uu = uu / (np.linalg.norm(uu) + 1e-9)
                    vv = np.array([0.0, 0.0, 1.0]) - uu[2] * uu
                    vv = vv / np.linalg.norm(vv) if np.linalg.norm(vv) > 0.3 else np.zeros(3)
                    t2 = obj + c["along"] * uu + c["vperp"] * vv + uu * q["cmd"]
                else:
                    t2 = q["start"] + q["u"] * q["cmd"] * min(1.0, q["k"] / q["n"] * 2)
                if q["k"] >= q["n"]:
                    q["phase"], q["k"] = 2, 0
            else:                                                 # lift, then the next probe
                t2 = tool + [0, 0, 0.1]
                if q["k"] >= 2:
                    self.new(st)
            tgt, g = t2 + to_hand, cl
        tgt = np.asarray(tgt, dtype=float) + r.normal(0, self.noise, 3)
        return [*tgt, g]


class StrengthProbe:
    """Push-strength probes (see the module docstring). Uses only K['contact'] (learned from earlier play)."""

    def __init__(self, K, rng, noise):
        self.c, self.r, self.noise = K["contact"], rng, noise

    def reset(self, st):
        self.new(st)

    def new(self, st):
        r = self.r
        um = np.array(self.c.get("u_median") or [0.0, 0.0, 0.0], dtype=float)
        x = r.random()
        if x < 0.5 and np.linalg.norm(um) > 0.5:
            u = um + r.normal(0, 0.1, 3)          # the learned object->target direction (any family; may be vertical)
        elif x < 0.75 and None not in st["goal"][:2]:
            u = np.array([*(np.array(st["goal"][:2]) - np.array(st["obj"][:2])), 0.0])
        else:
            u = np.array([*r.normal(0, 1, 2), 0.0])
        u = u / (np.linalg.norm(u) + 1e-9)
        self.q = dict(u=u, off=r.normal(0, 0.02, 3) * (r.random() < 0.7), cmd=r.uniform(0.0, 0.15),
                      n=int(r.integers(1, 5)), after=r.choice(["lift", "hold", "back"]), phase=0, k=0)

    def pose(self, obj):
        u = self.q["u"]
        v = np.array([0.0, 0.0, 1.0]) - u[2] * u          # 'up across' the push line, as analyze_mw.contact_frame
        v = v / np.linalg.norm(v) if np.linalg.norm(v) > 0.3 else np.zeros(3)
        return obj + self.c["along"] * u + self.c["vperp"] * v + np.asarray(self.c.get("side_offset") or 0.0)

    def act(self, st):
        q, r = self.q, self.r
        hand, obj = np.array(st["hand"]), np.array(st["obj"])
        P = self.pose(obj) + q["off"]
        q["k"] += 1
        if q["phase"] == 0:                      # above P, then down to P
            far = np.linalg.norm((hand - P)[:2]) > 0.03
            tgt = P + [0, 0, 0.12] if far else P
            if (not far and abs(hand[2] - P[2]) < 0.03) or q["k"] > 8:
                q["phase"], q["k"] = 1, 0
        elif q["phase"] == 1:                    # push: aim cmd past the contact point
            tgt = self.pose(obj) + q["u"] * q["cmd"]
            if q["k"] >= q["n"]:
                q["phase"], q["k"] = 2, 0
        else:                                    # release and watch
            tgt = {"lift": hand + [0, 0, 0.15], "hold": hand, "back": hand - q["u"] * 0.06 + [0, 0, 0.03]}[q["after"]]
            if q["after"] == "lift" and q["k"] > 1:
                tgt = hand
            if q["k"] >= 4:
                self.new(st)
        tgt = np.asarray(tgt, dtype=float) + r.normal(0, self.noise, 3)
        return [*tgt, 1.0 if self.c["closed_rate"] >= 0.5 else -1.0]


class ProgramPolicy:
    """Follows a feedback program's 'Suggested next action' with noise (as collect_play.ProgramPolicy)."""

    def __init__(self, path, env_name, max_steps, noise, rng):
        import importlib.util
        sp = importlib.util.spec_from_file_location("fbprog", path)
        self.m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(self.m)
        self.env_name, self.max_steps, self.noise, self.r = env_name, max_steps, noise, rng

    def start(self, obs_text, info):
        self.spec = self.m.make_spec(self.env_name, self.max_steps)
        st = self.m.parse_state(obs_text, self.spec)
        self.traj = [self.m.Record(state=st, info=info, stage=self.m.infer_stage(self.spec, st, info))]
        self.fb = self.m.make_feedback(self.spec, st, info, self.traj)

    def act(self):
        m = re.search(r"Suggested next action:\s*\[([^\]]*)\]", self.fb)
        if not m:
            return np.array([*rand_target(self.r), 0.0])
        a = np.array([float(x) for x in m.group(1).split(",")])
        a[:3] += self.r.normal(0, self.noise, 3)
        if self.r.random() < 0.1:
            a[3] = self.r.choice(G_VALUES)
        return a

    def observe(self, obs_text, info, action, reward):
        st = self.m.parse_state(obs_text, self.spec)
        self.traj.append(self.m.Record(state=st, info=info, action=np.array(action), reward=reward,
                                       stage=self.m.infer_stage(self.spec, st, info)))
        self.fb = self.m.make_feedback(self.spec, st, info, self.traj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--seed_start", type=int, default=1000, help="keep away from the evaluation seeds 1-100")
    ap.add_argument("--max_steps", type=int, default=30)
    ap.add_argument("--out", default="play_mw")
    ap.add_argument("--tag", default="explore")
    ap.add_argument("--program", default=None)
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--probe", default=None, choices=[None, "strength", "pose", "pose_wide", "pose_approach", "pose_grid", "start", "approach", "tool_pose", "tool_strength"])
    ap.add_argument("--explorer", default=None, choices=[None, "reach", "grasp", "push", "tool"],
                    help="use another family's explorer (push family: grasp exploration, so a hold-and-slide plan "
                         "can learn the grasp)")
    ap.add_argument("--near_success", action="store_true",
                    help="grasp / insert: aim the object near where it was (relative to the goal) at past successes "
                         "in this task's play files")
    a = ap.parse_args()
    if a.seed_start < 1000:
        raise SystemExit("play seeds must be >= 1000")
    env_name = full(a.env)
    cfg = TASKS[env_name]
    out_dir = pathlib.Path(a.out) / env_name
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"play_{a.tag}.jsonl"
    env = __import__("mw_env").make(env_name, layouts=a.seed_start)   # play has its own layout pool (mw_env.py)
    rng = np.random.default_rng(a.seed_start)
    succ = []
    if a.near_success:
        for fp in sorted(out_dir.glob("play_*.jsonl")):
            seen = set()
            for line in open(fp):
                rec = json.loads(line)
                if rec["info"].get("success", 0) > 0.5 and rec["episode"] not in seen and None not in rec["state"]["goal"]:
                    seen.add(rec["episode"])
                    succ.append(np.array(rec["state"]["obj"]) - np.array(rec["state"]["goal"]))
        print(f"near_success: {len(succ)} past successes")
    pol = Explorer(dict(cfg, family=a.explorer) if a.explorer else cfg, rng, succ)
    if a.probe == "approach":
        if cfg["family"] not in ("grasp", "insert"):
            raise SystemExit("--probe approach is for the grasp / insert families")
        pol = ApproachProbe(json.load(open(f"knowledge_mw/{env_name}.json")), rng, a.noise)
    if a.probe in ("pose", "pose_wide", "pose_approach", "pose_grid"):
        if cfg["family"] not in ("push", "press", "linear", "rotate"):
            raise SystemExit("--probe pose is for the contact families")
        pol = PoseProbe(json.load(open(f"knowledge_mw/{env_name}.json")), rng, a.noise, wide=a.probe == "pose_wide",
                        at_pose=a.probe == "pose_approach", grid=a.probe == "pose_grid")
    if a.probe == "start":
        if cfg["family"] not in ("push", "press", "linear", "rotate"):
            raise SystemExit("--probe start is for the contact families")
        import analyze_mw as M
        K = json.load(open(f"knowledge_mw/{env_name}.json"))
        focus = M.start_focus(M.start_trials(env_name, a.out))
        # small execution noise: the program's moves are exact (the bench's clean mode); 0.02 per step hid the poses
        # that need precision (handle-pull: 2 cm under the bar from -x, 36/40 without noise, ~0/12 with)
        pol = StartProbe(K, rng, START_NOISE, focus=focus)
        print(f"start probes: sampling around {len(focus)} best neighbourhoods so far")
    if a.probe == "tool_pose":
        if cfg["family"] != "tool":
            raise SystemExit("--probe tool_pose is for the tool family")
        pol = ToolPoseProbe(json.load(open(f"knowledge_mw/{env_name}.json")), rng, a.noise)
    if a.probe == "tool_strength":
        if cfg["family"] != "tool":
            raise SystemExit("--probe tool_strength is for the tool family")
        pol = ToolPoseProbe(json.load(open(f"knowledge_mw/{env_name}.json")), rng, a.noise, strength=True)
    if a.probe == "strength":
        if cfg["family"] not in ("push", "press", "linear", "rotate"):
            raise SystemExit("--probe strength is for the contact families")
        pol = StrengthProbe(json.load(open(f"knowledge_mw/{env_name}.json")), rng, a.noise)
    prog = ProgramPolicy(a.program, env_name, a.max_steps, a.noise, rng) if a.program else None
    n_succ = 0
    n_env_err = 0
    with open(path, "w") as f:
        for ep in range(a.episodes):
            seed = a.seed_start + ep
            obs, info = env.reset(seed=seed)
            gcmd = -1.0
            st = parse(cfg, obs["observation"], gcmd)
            pol.reset(st)
            if prog:
                prog.start(obs["observation"], info)

            def log(t, action, reward, info, done):
                rec = dict(source=a.tag, episode=f"{a.tag}-{seed}", seed=seed, t=t, state=st,
                           action=action, reward=reward, info=clean_info(info), done=done)
                if hasattr(pol, "info") and not prog:
                    rec["probe"] = pol.info()          # start probes: the trial's drawn pose, approach and gripper
                f.write(json.dumps(rec) + "\n")
            log(0, None, None, info, False)
            for t in range(1, a.max_steps + 1):
                act = [round(float(np.clip(x, -1, 1)), 4) for x in (prog.act() if prog else pol.act(st))]
                obs, r, term, trunc, info = env.step(str(act))
                if obs.get("observation") is None:
                    # llfbench bug: its Meta-World wrapper computes the scripted expert's action for its own feedback
                    # on every step, and for some tasks / states that raises (handle-pull: 'zero-dimensional arrays
                    # cannot be concatenated'); the step then returns no observation. End the episode there.
                    n_env_err += 1
                    break
                gcmd = act[3]
                if prog:
                    prog.observe(obs["observation"], info, act, float(r))
                st = parse(cfg, obs["observation"], gcmd)
                done = bool(term or trunc or info.get("success"))
                log(t, act, float(r), info, done)
                n_succ += bool(info.get("success"))
                if done:
                    break
    env.close()
    print(f"{env_name}: wrote {path} ({a.episodes} episodes, {n_succ} successes; {n_env_err} ended early by the env returning no observation)")


if __name__ == "__main__":
    main()
