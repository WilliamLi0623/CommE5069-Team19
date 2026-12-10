"""
Feedback program for ANY LLF-Bench Meta-World task (one program, one plan per task family). Env dynamics and
targets are LEARNED FROM PLAY (mw_play.py -> analyze_mw.py -> knowledge_mw/<env>.json); no expert policy.

Inputs at run time
  * observation['observation']   the task's keys (mw_tasks.py says what each means)
  * info (full)                   success, obj_to_target, ...
  * trajectory                    this episode's states, actions, rewards, info
  * knowledge_mw/<env>.json       written by analyze_mw.py from scripted play only (exploration + noisy rounds of
                                  this program). Every learned fact the family needs is required: a missing one
                                  raises an error (no defaults).
Never read: the scripted expert, observation['feedback'], observation['instruction'], env source constants.

Built-in prior (mw_tasks.py): what the observation keys mean, the family, the task in words.

Family plans (each written from one representative task; the other tasks of the family use the same plan with
their own learned values). Each step the stage and the waypoint are re-decided from the current state:
  reach    reach                               hand -> target point
  grasp    approach, grasp, carry, place       pick-place's plan (feedback_pick_place_v1.py), target learned
  insert   approach, grasp, carry, place       the same plan; the target is a learned offset from a fixture
  push / press / linear / rotate
           position, push|press|slide|turn     put the hand at the learned contact point beside the object (along
                                               the object->target direction), then move it so the object goes
                                               to the target; re-aimed every step (so arcs are followed)
  tool     approach, grasp, position, push     grasp the tool, then do the contact plan with the tool

LEVELS (identical rule in feedback_assembly_v2.py, feedback_hand_insert_v4.py, feedback_pick_place_v1.py)
  facts     : stage + its goal (in words), the current state (distances, hold status, gripper reading), what happened
              (progress, drops, blocked moves) and what past play showed about the env. No commands and no number
              that gives a target, a height to go to or a move.
  direction : facts + "Next: move the hand by dx, dy, dz from hand_pos; open/close the gripper".
  action    : direction + "Suggested next action: [x, y, z, g]".
The task instruction (same at every level) states the learned target, so `facts` is solvable.
"""
import ast
import json
import os
import pathlib
import re
import sys
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mw_tasks import TASKS  # noqa: E402

AXES = "xyz"
STAGES = {
    "reach": ["reach"],
    "grasp": ["approach", "grasp", "carry", "place"],
    "insert": ["approach", "grasp", "carry", "place"],
    "push": ["position", "push"],
    "press": ["position", "press"],
    "linear": ["position", "slide"],
    "rotate": ["position", "turn"],
    "tool": ["approach", "grasp", "position", "push"],
}
CONTACT = ("push", "press", "linear", "rotate")
CLEAR = 0.08          # plan constant: height above the contact point for moving over the object


# ---------------------------------------------------------------- 1. Knowledge -> spec
def knowledge_path(env_name):
    d = os.environ.get("FEEDBACK_KNOWLEDGE_DIR")
    base = pathlib.Path(d) if d else pathlib.Path(__file__).resolve().parent / "knowledge_mw"
    return base / f"{env_name}.json"


def _get(d, *path, default=None):
    for p in path:
        if not isinstance(d, dict) or d.get(p) is None:
            return default
        d = d[p]
    return d


REQ_ALL = [("controller", "max_move_per_step"), ("target", "axes"), ("target", "point"), ("success", "radius"),
           ("gripper", "open_value"), ("gripper", "close_value"), ("gripper", "open_level"),
           ("gripper", "closed_level"), ("gripper", "closed_below")]
REQ_GRASP = [("grasp", "hover_dz"), ("grasp", "best_target_dz"), ("grasp", "align_xy"), ("grasp", "close_max_start_dz"), ("carry", "max_step_kept"),
             ("held_model", "table"), ("carry", "rate_closing"), ("carry", "rate_not_closing")]
REQ_CONTACT = [("contact", "along"), ("contact", "vperp"), ("contact", "closed_rate"), ("contact", "gain_ratio"),
               ("contact", "rel_median"), ("contact", "obj_step"), ("contact", "by_offset")]


@dataclass
class Spec:
    env: str
    max_steps: int
    K: dict
    cfg: dict
    family: str = ""


def supports(env_name):
    return env_name in TASKS


def make_spec(env_name, max_steps):
    if env_name not in TASKS:
        raise RuntimeError(f"{env_name} is not in mw_tasks.py")
    p = knowledge_path(env_name)
    if not p.exists():
        raise RuntimeError(f"No knowledge at {p}. Run mw_play.py then analyze_mw.py first.")
    K = json.load(open(p))
    cfg = TASKS[env_name]
    fam = cfg["family"]
    req = REQ_ALL + (REQ_GRASP if fam in ("grasp", "insert", "tool") else []) + \
        (REQ_CONTACT if fam in CONTACT + ("tool",) else []) + \
        ([("coast", "rate")] if fam in MOVING else []) + ([("strength", "best_cmd")] if fam in CONTACT + ("tool",) else []) + ([("hinge", "circle")] if fam == "rotate" else [])
    missing = [".".join(q) for q in req if _get(K, *q) is None]
    if missing:
        raise RuntimeError(f"Knowledge file lacks {missing}; collect more play and re-run analyze_mw.py.")
    return Spec(env=env_name, max_steps=max_steps, K=K, cfg=cfg, family=fam)


# ---------------------------------------------------------------- 2. State parsing
@dataclass
class State:
    hand: np.ndarray
    gripper: Optional[float]
    obj: np.ndarray
    goal: np.ndarray
    tool: Optional[np.ndarray]


@dataclass
class Record:
    state: State
    info: dict
    action: Optional[np.ndarray] = None
    invalid: bool = False
    reward: Optional[float] = None
    stage: str = ""


_NUM = re.compile(r"-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")


def _vec(x):
    return np.array([float(v) for v in _NUM.findall(str(x))], dtype=float)


def _find(x, depth=0):
    if depth > 5:
        return None
    if isinstance(x, dict):
        if "hand_pos" in x:
            return x
        for v in x.values():
            r = _find(v, depth + 1)
            if r is not None:
                return r
    elif isinstance(x, str) and "hand_pos" in x:
        for loader in (json.loads, ast.literal_eval):
            try:
                return _find(loader(x), depth + 1)
            except Exception:
                pass
        for m in re.finditer(r"\{[^{}]*\}", x):
            try:
                d = json.loads(m.group(0))
                if "hand_pos" in d:
                    return d
            except Exception:
                pass
    return None


def parse_state(obs, spec) -> State:
    d = _find(obs)
    cfg = spec.cfg
    if d is None:
        raise ValueError(f"No hand_pos in {str(obs)[:300]!r}")
    goal = np.full(3, np.nan)
    for k, axes in cfg["goal"]:
        for a, v in zip(axes, _vec(d[k])):
            goal[AXES.index(a)] = v
    for k in ["hand_pos", cfg["obj"]] + ([cfg["tool"]] if cfg["tool"] else []):
        if len(_vec(d[k])) != 3:
            raise ValueError(f"{k} did not parse as 3 numbers: {d[k]!r}")
    return State(_vec(d["hand_pos"]), float(_vec(d[cfg["gripper"]])[0]) if cfg["gripper"] else None,
                 _vec(d[cfg["obj"]]), goal, _vec(d[cfg["tool"]]) if cfg["tool"] else None)


def _n(v):
    return float(np.linalg.norm(v))


def _xy(v):
    return float(np.linalg.norm(np.asarray(v)[:2]))


def _fmt(v):
    return "[" + ", ".join(f"{x:.2f}" for x in v) + "]"


def _g(v):
    return f"{v:g}"


# ---------------------------------------------------------------- 3. Target, gripper, names
def target_point(spec, s, first: Optional[State]):
    f = first or s
    v = []
    for k, ax in enumerate(AXES):
        a = spec.K["target"]["axes"][ax]
        base = {"const": 0.0, "goal": s.goal[k], "obj_start": f.obj[k], "hand_start": f.hand[k],
                "tool_start": f.tool[k] if f.tool is not None else np.nan}[a["anchor"]]
        v.append(base + a["offset"])
    return np.array(v)


def target_name(spec):
    """'goal_pos' when the learned target IS a goal key (all axes, offset < 1 cm), else 'the target point'."""
    ax = spec.K["target"]["axes"]
    g = spec.cfg["goal"]
    if len(g) == 1 and g[0][1] == "xyz" and all(a["anchor"] == "goal" and abs(a["offset"]) < 0.01 for a in ax.values()):
        return g[0][0]
    return "the target point"


# ---------------------------------------------------------------- shared learned-fact sentences (same code in
# feedback_hand_insert_v5.py, feedback_assembly_v3.py and feedback_mw.py; rules R4/R5 in check_consistency.py)
def carry_height_fact(K, thing):
    """R4. From the carry table (closed gripper, by hand z): the lowest height from which every higher bin keeps a
    carried object at least as well as the overall closed-gripper rate; stated only if the pooled rates above and
    below it differ by >= 10 points."""
    cr = K.get("carry", {})
    edges, tab, ref = cr.get("z_edges"), cr.get("table", {}), cr.get("rate_closing")
    if not edges or ref is None:
        return None
    rows = [(i, tab.get(f"1,{i}")) for i in range(len(edges) - 1)]
    rows = [(i, v) for i, v in rows if v and v.get("n", 0) >= 50]
    cut = next((i for i, _ in rows if all(v["rate"] >= ref for j, v in rows if j >= i)), None)
    if not rows or cut is None or cut == rows[0][0]:
        return None
    pool = lambda sel: sum(v["rate"] * v["n"] for v in sel) / sum(v["n"] for v in sel)
    hi, lo = pool([v for j, v in rows if j >= cut]), pool([v for j, v in rows if j < cut])
    if hi - lo < 0.10:
        return None
    return (f"In past play a carried {thing} stayed held {hi:.0%} of moves with the hand at z {edges[cut]:.2f} or "
            f"higher, vs {lo:.0%} lower down.")


def success_held_fact(K, thing):
    """R5. How often the object was held in the gripper at success (grasp and insert tasks)."""
    r = (K.get("success_held") or {}).get("rate")
    return None if r is None else f"In past play the {thing} was held in the gripper at {r:.0%} of successes."


def place_fact(K, thing):
    """R7. The learned rim (analyze_mw.learn_place): stated exactly when play showed one."""
    pl = K.get("place") or {}
    if not pl.get("xy_tol"):
        return None
    return (f"In past play a {thing} moved down onto the target went down {pl['rate_within']:.0%} of the time when it "
            f"was within {pl['xy_tol']:.2f} of the target in x, y, vs {pl['rate_beyond']:.0%} when farther.")


def approach_fact(K, thing):
    """R7. The learned required side (analyze_mw.learn_approach): stated exactly when play showed one."""
    ap = (K.get("place") or {}).get("approach") or {}
    if not ap.get("side"):
        return None
    ax = ap["side"][1]
    return (f"In past play the {thing} got onto the target only from its {ap['side']} side: moves toward the target from "
            f"that side got it closer {ap['rate_along']:.0%} of the time vs {ap['rate_other']:.0%} from other sides. Three "
            f"steps before success it was about {ap['line_up']:.2f} out from the target along {ax}, and one step before "
            f"about {ap['along_before']:.2f} out along {ax} and {ap['perp']:.2f} off that line.")


def release_fact(K, thing):
    """R7. The learned release bands (analyze_mw.learn_release): stated exactly when play showed one."""
    rl = (K.get("place") or {}).get("release") or {}
    if not rl.get("bands"):
        return None
    parts = [f"{b[0]:.2f}-{b[1]:.2f} above it, opening the gripper got it in {b[2]:.0%} of the time vs {b[3]:.0%} "
             f"with the gripper kept closed" for b in rl["bands"]]
    return f"In past play, with the {thing} within {rl['xy_zone']:.2f} of the target in x, y and " + "; and ".join(parts) + "."


def target_def(spec):
    """R2. The learned target in words, by observation keys and learned offsets (never raw coordinates of a point
    the agent could not read), e.g. 'x = goal_pos x +0.16, y = goal_pos y, z = 0.13'."""
    names = {"obj_start": f"{spec.cfg['obj']} at the start", "hand_start": "hand_pos at the start",
             "tool_start": f"{spec.cfg['tool']} at the start"}
    goal_axes = {a: k for k, axes in spec.cfg["goal"] for a in axes}
    parts = []
    for ax, a in spec.K["target"]["axes"].items():
        if a["anchor"] == "const":
            parts.append(f"{ax} = {a['offset']:.2f}")
        else:
            base = f"{goal_axes[ax]} {ax}" if a["anchor"] == "goal" else f"{names[a['anchor']]} {ax}"
            parts.append(f"{ax} = {base}" + (f" {a['offset']:+.2f}" if abs(a["offset"]) >= 0.01 else ""))
    return ", ".join(parts)


def target_ref(spec):
    """R2. How the step lines name the target: the goal key itself, or 'the target point (<definition>)'."""
    tn = target_name(spec)
    return tn if tn != "the target point" else f"the target point ({target_def(spec)})"


def grip_reading(spec, s, traj):
    """Reading, or (no reading in this task) open/closed from the last gripper action."""
    if s.gripper is not None:
        return s.gripper
    last = next((r.action for r in reversed(traj or []) if r.action is not None), None)
    gk = spec.K["gripper"]
    return gk["open_level"] if last is None or last[3] <= 0.0 else gk["closed_level"]


def obj_key(spec):
    return spec.cfg["obj"]


def mover(spec):
    """The point whose distance to the target counts: the object, the hand (reach) or the tool."""
    return spec.K["target"]["point"]


def mover_pos(spec, s):
    return {"obj": s.obj, "hand": s.hand, "tool": s.tool}[mover(spec)]


def mover_key(spec):
    return {"obj": spec.cfg["obj"], "hand": "hand_pos", "tool": spec.cfg["tool"]}[mover(spec)]


# ---------------------------------------------------------------- 4. Hold check (grasp families; as pick-place v1)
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
    v = hm["table"].get(f"{int(g < spec.K['gripper']['closed_below'])},{i},{j}")
    return v["rate"] if v and v["n"] >= 5 else 0.0


def held_evidence(spec, traj):
    if len(traj) < 2:
        return None
    a, b = traj[-2].state, traj[-1].state
    dh, do = b.hand - a.hand, held_obj(spec, b) - held_obj(spec, a)
    if _n(dh) < 0.015:
        return None
    if not (np.dot(dh[:2], (held_obj(spec, a) - a.hand)[:2]) <= 0 or dh[2] > 0.01):
        return None                       # only a pull or lift tells
    return _n(do - dh) < 0.35 * _n(dh)


def hold_status(spec, s, g, traj=None):
    if g >= spec.K["gripper"]["closed_below"]:
        return "no"
    prior = p_held_prior(spec, s, g)
    plausible = prior >= 0.15
    ev = held_evidence(spec, traj) if traj else None
    o = held_obj(spec, s)
    if ev is True:
        return "yes" if plausible or (_xy(s.hand - o) < 0.04 and 0 < s.hand[2] - o[2] < 0.08) else "no"
    if ev is False:
        return "no"
    if prior >= 0.5:
        return "yes"
    return "unconfirmed" if plausible else "no"


# ---------------------------------------------------------------- 5. Stage + waypoint per family
def contact_point(spec, s, T, eff_pos):
    """Where the effector (hand or tool) should be to push the object toward T: the learned contact pose, 'along'
    the object->target direction u and 'vperp' up/down across it (re-aimed every step, so arcs are followed)."""
    c = spec.K["contact"]
    u = T - s.obj
    u = u / (_n(u) + 1e-9)
    v = np.array([0.0, 0.0, 1.0]) - u[2] * u
    v = v / _n(v) if _n(v) > 0.3 else np.zeros(3)
    if os.environ.get("WORLD_FRAME"):
        return s.obj + np.array(c["rel_median"]), u
    return s.obj + c["along"] * u + c["vperp"] * v, u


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
    u = T - a.obj
    return _n(u) > 1e-6 and float(np.dot(b.obj - a.obj, u / _n(u))) > 0.003


def place_stalled(traj, T):
    """Grasp / insert: the last three steps were 'place' steps and the object moved < 3 mm in all and is still not at
    the target: it is stuck on something."""
    if not traj or len(traj) < 4 or any(r.stage != "place" for r in traj[-4:-1]):
        return False
    a, b = traj[-4].state, traj[-1].state
    return _n(b.obj - a.obj) < 0.003 and _n(b.obj - T) > 0.01


def stalled(traj, push_name, T):
    """The last two steps were push / slide / press / turn steps and the object did not move toward the target
    (< 3 mm in all): the hand is not in contact (e.g. stopped against the front of a handle)."""
    if not traj or len(traj) < 3 or traj[-2].stage != push_name or traj[-3].stage != push_name:
        return False
    a, b = traj[-3].state, traj[-1].state
    u = T - a.obj
    return _n(u) > 1e-6 and float(np.dot(b.obj - a.obj, u / _n(u))) < 0.003


# push and rotate families: the object keeps moving after a push (learned 'coast'); a turning object moves on a
# learned circle ('hinge'). Both are stated as facts. The rotate plan (decide_moving) also aims at where the object
# will be while positioning, moves to the contact point without lifting unless the path would hit the object or the
# door slab, and pushes less near the target so the coast does not overshoot. Push keeps the common contact plan
# (on tuning seeds the rotate-style plan did worse for a small free puck). Other families never use any of this.
MOVING = ("push", "rotate")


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


def decide_moving(spec, s, traj, T, cg):
    K, fam = spec.K, spec.family
    c = K["contact"]
    coast = K["coast"]["rate"] or 0.0
    hg = None   # the hinge is stated as a fact; the push direction stays the learned object->target one
    o0 = traj[0].state.obj if traj else s.obj

    def pose(o):
        u = hinge_dir(hg, o, T, o0) if hg else None
        if u is None:
            u = (T - o) / (_n(T - o) + 1e-9)
        v = np.array([0.0, 0.0, 1.0]) - u[2] * u
        v = v / _n(v) if _n(v) > 0.3 else np.zeros(3)
        return o + c["along"] * u + c["vperp"] * v, u

    P, u = pose(s.obj)
    push_name = STAGES[fam][-1]
    near = _n(s.hand - P)
    if stalled(traj, push_name, T):                       # not in contact: rise, then come down onto the point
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
    hit = _seg_dist_xy(s.hand, P, o) < 0.05                      # the path would sweep through the object ...
    if hg:                                                       # ... or through the slab from hinge to object
        hc = np.array(o0) + np.array(hg["center_from_reset"])
        hit = hit or any(_seg_dist_xy(s.hand, P, hc + k * (o - hc)) < 0.04 for k in np.linspace(0.2, 0.9, 8))
    if _xy(s.hand - P) > 0.02 and hit and min(s.hand[2], P[2]) < o[2] + 0.06:
        if s.hand[2] < P[2] + 0.5 * CLEAR:
            return "position", np.array([s.hand[0], s.hand[1], P[2] + CLEAR]), cg, dict(T=T, P=P)
        return "position", np.array([P[0], P[1], max(P[2] + CLEAR, s.hand[2])]), cg, dict(T=T, P=P)
    return "position", P, cg, dict(T=T, P=P)


def push_cmd(sg, dist):
    """How far past the contact point to send the hand (learned push strength, push family): the best sustained
    push, or the smallest push whose learned advance covers the remaining distance."""
    for cmd, adv in sg["curve"]:
        if adv >= dist and cmd < sg["best_cmd"]:
            return cmd
    return sg["best_cmd"]


WALL_CLEAR = 0.04     # plan constant: how far above the highest stuck hand to cross a learned wall


def walls(spec):
    return (spec.K.get("obstacles") or {}).get("walls") or []


def route(spec, s, wp):
    """Learned walls (analyze_mw.learn_walls) on the way to the waypoint: while the hand is not yet past a wall and
    the waypoint is beyond its face, first rise straight up to above the highest stuck hand, then cross at that
    height; the waypoint itself only once past. The wall's width is not known (jams were seen only where play went),
    so the hand always goes over, never around. Shared by every family; the effector is the hand."""
    for w in walls(spec):
        i, sg = AXES.index(w["axis"]), (1.0 if w["dir"][0] == "+" else -1.0)
        over = w["top"] + WALL_CLEAR
        if sg * (s.hand[i] - w["face"]) > w["depth"] + 0.03 or sg * (wp[i] - w["face"]) <= 0 or wp[2] >= over:
            continue                                         # past it already, not crossing it, or already going over
        if s.hand[2] < over - 0.01:
            return np.array([s.hand[0], s.hand[1], over + 0.01]), w     # rise in place
        return np.array([wp[0], wp[1], max(over + 0.01, s.hand[2])]), w   # cross above it
    return wp, None


def decide(spec, s, traj):
    """-> stage, waypoint (hand target), gripper action, extra facts dict; the waypoint routed over learned walls."""
    stage, wp, g, x = decide_plan(spec, s, traj)
    wp2, w = route(spec, s, wp)
    if w is not None:
        x = dict(x, wall=w)
    return stage, wp2, g, x


def decide_plan(spec, s, traj):
    """-> stage, waypoint (hand target), gripper action, extra facts dict."""
    fam, K = spec.family, spec.K
    first = traj[0].state if traj else None
    T = target_point(spec, s, first)
    g = grip_reading(spec, s, traj)
    gk = K["gripper"]
    step_cap = K["controller"]["max_move_per_step"]
    if fam == "reach":
        return "reach", T, gk["open_value"], dict(T=T)
    if fam in ("grasp", "insert") or (fam == "tool" and hold_status(spec, s, g, traj) == "no"):
        hold = hold_status(spec, s, g, traj)
        o = held_obj(spec, s)
        if hold in ("yes", "unconfirmed") and fam != "tool":
            mv = s.obj
            if place_stalled(traj, T):
                # three place steps without the held object moving: it sits on something (e.g. held at an angle on
                # top of a peg) - let go and rise, then grasp it again
                return "approach", s.hand + np.array([0.0, 0.0, CLEAR]), gk["open_value"], dict(T=T, hold=hold)
            rl = (K.get("place") or {}).get("release") or {}
            if _xy(mv - T) < rl.get("xy_zone", 0) and any(b[0] <= mv[2] - T[2] < b[1] for b in rl.get("bands", [])):
                # learned: at this height over the target the object only goes in when let go
                return "place", s.hand.copy(), gk["open_value"], dict(T=T, hold=hold)
            pl = K.get("place") or {}
            ap = pl.get("approach") or {}
            tol = pl.get("xy_tol")
            off = None
            if ap.get("side"):
                # learned: the object gets in only from one side (along a hole's / peg's axis): line it up on that
                # side - out along the axis by the learned line-up distance - then move in along the axis
                i, sg = AXES.index(ap["side"][1]), (1.0 if ap["side"][0] == "+" else -1.0)
                rel = mv - T
                perp = _n(np.delete(rel, i))
                ok = min(ap["perp"], tol / 2) if (tol and i == 2) else ap["perp"]
                if perp > ok:
                    dest = T.copy()
                    dest[i] = T[i] + sg * ap["line_up"]
                    off = dest - mv
                    if perp > 0.05 and sg * rel[i] < ap["line_up"] - 0.03:
                        off = np.where(np.arange(3) == i, off, 0.0)     # well off the line: back out along it first
            elif tol and _xy(mv - T) > tol / 2 and T[2] < mv[2] - 0.02:
                # learned rim below the object: line it up over the target at its current height, then go down
                off = np.array([T[0] - mv[0], T[1] - mv[1], 0.0])
            if off is not None:
                off = off * min(1.0, K["carry"]["max_step_kept"] / (_n(off) + 1e-9))
                return "carry", s.hand + off, gk["close_value"], dict(T=T, hold=hold)
            if _n(mv - T) < K["carry"]["max_step_kept"]:
                return "place", T + (s.hand - mv), gk["close_value"], dict(T=T, hold=hold)
            off = T - mv
            off = off * min(1.0, K["carry"]["max_step_kept"] / (_n(off) + 1e-9))
            return "carry", s.hand + off, gk["close_value"], dict(T=T, hold=hold)
        if _xy(s.hand - o) < K["grasp"]["align_xy"] and g >= gk["closed_below"]:
            # go down open; close only once the hand is low enough (learned, as the task programs do)
            low = s.hand[2] - o[2] < K["grasp"]["close_max_start_dz"]
            if not low and traj and len(traj) >= 3 and traj[-2].stage == traj[-3].stage == "grasp" \
                    and traj[-3].state.hand[2] - s.hand[2] < 0.005:
                low = True     # the open hand stopped above the learned closing height (something under it): close there
            return "grasp", np.array([o[0], o[1], o[2] + K["grasp"]["best_target_dz"]]), \
                gk["close_value"] if low else gk["open_value"], dict(T=T, hold=hold)
        hover = o[2] + max(K["grasp"]["hover_dz"], 0.05)
        if _xy(s.hand - o) > 0.04 and s.hand[2] < hover + 0.5 * CLEAR:
            # a low hand moving sideways sweeps the object away: rise first, then move over it, then down
            return "approach", np.array([s.hand[0], s.hand[1], hover + CLEAR]), gk["open_value"], dict(T=T, hold=hold)
        return "approach", np.array([o[0], o[1], hover if _xy(s.hand - o) < 0.04 else max(hover, s.hand[2])]), \
            gk["open_value"], dict(T=T, hold=hold)
    if fam == "rotate":
        return decide_moving(spec, s, traj, T, contact_g(spec))
    # contact families and the tool once held: effector = hand or tool
    eff = s.tool if fam == "tool" else s.hand
    to_hand = s.hand - eff
    P, u = contact_point(spec, s, T, eff)
    cg = gk["close_value"] if fam == "tool" else contact_g(spec)
    names = STAGES[fam]
    push_name = names[-1]
    near = _n(eff - P)
    if stalled(traj, push_name, T):                       # not in contact: rise, then come down onto the point
        return "position", np.array([eff[0], eff[1], P[2] + CLEAR]) + to_hand, cg, dict(T=T, P=P)
    sg = K.get("strength") if fam == "push" else None
    if sg and sg.get("best_cmd"):
        # push family with a learned push strength: push from anywhere within the learned contact tolerance; send the
        # hand the learned best distance past the contact point, or less when a smaller push covers what is left
        # start a push only from inside the learned height window; keep a push going that is moving the object
        if (near < start_tol(spec, sg) and in_window(spec, s, eff, u)) or (pushing(spec, traj, T) and near < 0.08):
            return push_name, P + u * push_cmd(sg, _n(T - s.obj)) + to_hand, cg, dict(T=T, P=P)
    elif near < 0.025 or (pushing(spec, traj, T) and near < 0.08):
        # aim at the contact point for where the object should be after one learned push step, so the hand stays
        # just behind the object instead of running past it
        adv = min(_n(T - s.obj), K["contact"]["obj_step"])
        P_next = P + u * adv
        return push_name, P_next + to_hand, cg, dict(T=T, P=P)
    if _xy(eff - P) > 0.02:
        if eff[2] < P[2] + 0.5 * CLEAR:
            tgt = np.array([eff[0], eff[1], P[2] + CLEAR])            # rise first
        else:
            tgt = np.array([P[0], P[1], max(P[2] + CLEAR, eff[2])])     # move over the contact point
    else:
        tgt = P                                                         # go down onto it
    return "position", tgt + to_hand, cg, dict(T=T, P=P)


def infer_stage(spec, s, info):
    return decide(spec, s, None)[0]


# ---------------------------------------------------------------- 6. Text
def goal_text(spec, stage):
    ok, tn, mk = obj_key(spec), target_name(spec), mover_key(spec)
    fam = spec.family
    held = spec.cfg["tool"] if fam == "tool" else ok
    thing = spec.cfg["objname"]
    tool = (spec.cfg["tool"] or "").replace("_pos", "")
    words = {
        "reach": f"bring the hand to {tn}",
        "approach": f"open the gripper and bring the hand above {held}",
        "grasp": f"lower the open hand onto {held} and close the gripper",
        "carry": f"lift the held {thing} (gripper closed) and carry it toward {tn}",
        "place": f"bring the held {thing} onto {tn} and keep it there",
        "position": (f"bring the held {tool} to the contact point beside {ok}" if fam == "tool" else
                     f"bring the hand to the contact point beside {ok}"),
    }
    verb = {"push": "push", "press": "press", "slide": "slide", "turn": "turn"}.get(stage)
    if verb:
        words[stage] = (f"{verb} {ok} to {tn} with the held {tool}" if fam == "tool" else
                        f"{verb} {ok} to {tn} by moving the hand against it")
    return words[stage]


def contact_words(spec):
    """The learned contact point relative to the object, in world directions and without numbers, e.g.
    'just above it and on its -y side'; and the gripper state used."""
    rel = np.array(spec.K["contact"]["rel_median"])
    parts = []
    for k, (neg, pos) in enumerate((("-x side", "+x side"), ("-y side", "+y side"), ("below", "above"))):
        if abs(rel[k]) >= 0.015:
            w = pos if rel[k] > 0 else neg
            parts.append((("just " if abs(rel[k]) < 0.05 else "") + w + " it") if k == 2 else f"on its {w}")
    where = " and ".join(parts) if parts else "touching it"
    grip = "closed" if spec.K["contact"]["closed_rate"] >= 0.5 else "open"
    return where, grip


def tolerance_fact(spec, who):
    """Contact families: how often a move toward the target moved the object, by how far the effector was from the
    contact point (analyze_mw.learn_contact_tolerance); bands with fewer than 20 moves are left out."""
    bands = [b for b in spec.K["contact"]["by_offset"] if b["n"] >= 20 and b["rate"] is not None]
    parts = [f"{b['rate']:.0%} of the time with {who} within {b['band'][1]:.2f} of the contact point" if b["band"][0] == 0
             else f"{b['rate']:.0%} at {b['band'][0]:.2f}-{b['band'][1]:.2f} from it" for b in bands]
    return (f"In past play a move toward the target moved {spec.cfg['obj']} " + ", ".join(parts[:-1])
            + (" and " if len(parts) > 1 else "") + parts[-1] + ".")


def strength_fact(spec):
    """Contact families: the learned push / pull strength (analyze_mw.learn_strength), as a fact."""
    sg, cfg = spec.K["strength"], spec.cfg
    rows = {round(sum(r["cmd"]) / 2, 4): r for r in sg["rows"]}
    best = rows[sg["best_cmd"]]
    small = min(sg["curve"], key=lambda cv: abs(cv[0] - 0.03))                  # the smallest-move entry, same for all
    who = f"the held {cfg['tool'].replace('_pos', '')}" if spec.family == "tool" else "the hand"
    more = [r for c, r in rows.items() if c > sg["best_cmd"]]
    lost = f"; going farther past lost contact more often (kept {more[0]['keep_from_close']:.0%} vs " \
           f"{best['keep_from_close']:.0%})" if more else ""
    return (f"In past play {cfg['obj']} moved farthest over many steps when {who} was moved about "
            f"{sg['best_cmd']:.2f} past the contact point each step (about {sg['best_adv']:.3f} per step); a move of "
            f"about {small[0]:.2f} past it moved {cfg['obj']} about {small[1]:.3f}{lost}.")


def contact_def(rel, key):
    """The contact point relative to the object key, e.g. '0.04 on the -y side of drwr_pos and 0.06 above it'."""
    parts = [f"{abs(v):.2f} on the {'+' if v > 0 else '-'}{ax} side" for ax, v in zip("xy", rel[:2]) if abs(v) >= 0.01]
    side = " and ".join(parts) + f" of {key}" if parts else f"over {key}"
    z = f"{abs(rel[2]):.2f} {'above' if rel[2] > 0 else 'below'} it" if abs(rel[2]) >= 0.01 else "at its height"
    return f"{side}, {z}"


def make_instruction(task_spec) -> str:
    spec, K, cfg = task_spec, task_spec.K, task_spec.cfg
    gk, c = K["gripper"], K["controller"]
    keys = [f"hand_pos (robot hand x, y, z)"]
    if cfg["gripper"]:
        keys.append(f"{cfg['gripper']} (how open the gripper is)")
    keys.append(f"{cfg['obj']} (the {cfg['objname']}'s x, y, z)")
    if cfg["tool"]:
        keys.append(f"{cfg['tool']} (the {cfg['tool'].replace('_pos', '')}'s x, y, z)")
    for k, axes in cfg["goal"]:
        keys.append(f"{k} (the goal's {', '.join(axes)})")
    lines = [f"Task: {cfg['words']}. Each observation gives " + ", ".join(keys[:-1]) + f" and {keys[-1]}.",
             "An action is [x, y, z, g]: x, y, z is where to move the hand, g in [-1, 1] sets the gripper.",
             f"Learned from play: x, y, z is an absolute target position, not a change. The hand moves toward it by "
             f"at most about {c['max_move_per_step']:.2f} per step, so far targets take several steps."]
    zero = _get(gk, "table", "0.0", "from_closed", "median_after")
    if cfg["gripper"]:
        g = (f"Gripper: {_g(gk['open_value'])} opens it fully (reading about {gk['open_level']:.1f}); "
             f"{_g(gk['close_value'])} closes it (reading about {gk['closed_level']:.2f})")
        if zero is not None and zero < gk["closed_below"] + 0.2:
            g += f"; 0 does NOT open a closed gripper (it only reaches about {zero:.2f})"
        g += "."
    else:
        g = (f"The observation has no gripper reading. Gripper (learned from play of the same robot): "
             f"{_g(gk['open_value'])} opens it fully; {_g(gk['close_value'])} closes it"
             + ("; 0 does NOT open a closed gripper" if zero is not None and zero < gk["closed_below"] + 0.2 else "")
             + ".")
    if spec.family in ("grasp", "insert", "tool"):
        rh, rm = _get(K, "grasp", "reading_after_hold"), _get(K, "grasp", "reading_after_miss")
        if cfg["gripper"] and rh and rm and spec.family != "tool" and abs(rh[1] - rm[1]) >= 0.05:   # R3
            g += f" After a successful grasp the reading was about {rh[1]:.2f} (about {rm[1]:.2f} after a miss)."
        cr = K["carry"]
        g += (f" In past play a carried {'tool' if spec.family == 'tool' else cfg['objname']} stayed held "
              f"{cr['rate_closing']:.0%} of the time with the gripper closed vs {cr['rate_not_closing']:.0%} without.")
    lines.append(g)
    floor = _get(K, "floor", "hand_min_z")
    if floor is not None:
        nt = K["floor"].get("near_target")
        lines.append(f"The table stops the hand at z about {floor:.2f}." + (
            f" Within about {nt['radius']:.2f} of the target in x, y it went down to z about {nt['min_z']:.2f} in "
            f"past play." if nt else ""))
    for w in walls(spec):
        lines.append(wall_fact(w))
    if spec.family in ("grasp", "insert", "tool"):
        held_thing = cfg["tool"].replace("_pos", "") if spec.family == "tool" else cfg["objname"]
        for fact in (carry_height_fact(K, held_thing),
                     success_held_fact(K, held_thing) if spec.family in ("grasp", "insert") else None,
                     place_fact(K, held_thing) if spec.family in ("grasp", "insert") else None,
                     release_fact(K, held_thing) if spec.family in ("grasp", "insert") else None,
                     approach_fact(K, held_thing) if spec.family in ("grasp", "insert") else None):
            if fact:
                lines.append(fact)
    if spec.family in CONTACT + ("tool",):
        where, grip = contact_words(spec)
        who = f"the held {cfg['tool'].replace('_pos', '')}" if spec.family == "tool" else "the hand"
        way = "toward the target"
        lines.append(f"In past play {cfg['obj']} followed best when {who} was {where} (the contact point) and moved "
                     f"{way}, with the gripper {grip}.")
        lines.append(tolerance_fact(spec, who))
    if spec.family in CONTACT + ("tool",):
        lines.append(strength_fact(spec))
    if spec.family == "rotate" and (K.get("hinge") or {}).get("circle"):
        hg = K["hinge"]
        side = " and ".join(f"{abs(v):.2f} to the {'+' if v > 0 else '-'}{ax} side" for ax, v in
                            zip("xyz", hg["center_from_reset"]) if abs(v) >= 0.01)
        lines.append(f"In past play {cfg['obj']} moved on a circle of radius about {hg['radius']:.2f} around a fixed "
                     f"hinge, {side} of where {cfg['obj']} was at the start.")
    if spec.family in MOVING and (K["coast"]["rate"] or 0) >= 0.1:
        lines.append(f"In past play {cfg['obj']} kept moving after a push: with nothing touching it, each step it "
                     f"moved about {K['coast']['rate']:.0%} as far as on the step before.")
    lines.append(success_line(spec))
    lines.append("Each step you also get feedback computed from the current state; it is the most reliable guide.")
    return "\n".join(lines)


def wall_fact(w):
    """A learned wall (analyze_mw.learn_walls) as a fact: where moves got stuck, how high stuck hands were, and that
    play got past it. No height to go to (facts level)."""
    lo, hi = w["across"]
    other = "y" if w["axis"] == "x" else "x"
    return (f"In past play the hand got stuck moving toward {w['dir']} at {w['axis']} about {w['face']:.2f} (seen at "
            f"{other} {lo:.2f} to {hi:.2f}; its width is unknown): something is in the way there. The hands stuck "
            f"there were at most z about {w['top']:.2f} high; the hand was also seen past it.")


def tdist(spec, v):
    """Distance to the target as the env measures it: learned per-axis scale (analyze_mw.fit_scale), else plain."""
    return float(np.linalg.norm(np.asarray(spec.K["target"].get("scale", [1.0, 1.0, 1.0])) * np.asarray(v)))


def scale_words(spec):
    sc = spec.K["target"].get("scale")
    if not sc or max(sc) / min(sc) < 1.3:
        return ""
    parts = [f"a difference in {ax} counts {v:.1f} times" for ax, v in zip(AXES, sc) if abs(v - 1) >= 0.1]
    return " (distance as play showed it is measured: " + ", ".join(parts) + ")"


def success_line(spec):
    K = spec.K
    r = K["success"]["radius"]
    mk, tn = mover_key(spec), target_name(spec)
    if tn != "the target point":
        return f"Success: {mk} within {r:.2f} of {tn}{scale_words(spec)}."
    return (f"Success (learned from play): {mk} within about {r:.2f} of the target point{scale_words(spec)}, where "
            + target_def(spec) + ". That point is the final target.")


# ---------------------------------------------------------------- 7. Diagnostics (same templates as the other programs)
def _grip_after(spec, g, from_closed=True):
    row = _get(spec.K, "gripper", "table", str(min([-1.0, -0.5, 0.0, 0.5, 1.0], key=lambda v: abs(v - g))),
               "from_closed" if from_closed else "from_open")
    return row["median_after"] if row else None


def diagnostics(spec, stage, s, info, traj: List[Record], T):
    out = []
    if len(traj) < 2:
        return out
    last, prev = traj[-1], traj[-2]
    ps = prev.state
    gk = spec.K["gripper"]
    if last.invalid:
        return ["Your last reply was not a valid action; the hand was held in place. Reply ONLY like [x, y, z, g]."]
    a = last.action
    if a is None:
        return out
    thing = spec.cfg["tool"].replace("_pos", "") if spec.family == "tool" else spec.cfg["objname"]
    holding_stages = ("carry", "place", "position", "push") if spec.family == "tool" else ("carry", "place")
    if prev.stage in holding_stages and stage in ("approach", "grasp"):
        out.append(f"The {thing} is no longer held: it did not move with the hand.")
    pg = grip_reading(spec, ps, traj[:-1])
    g = grip_reading(spec, s, traj)
    if spec.cfg["gripper"] and pg < gk["closed_below"] and gk["open_value"] < a[3] < 0.25 and \
            g < gk["closed_below"] and stage == "approach":
        after = _grip_after(spec, a[3])
        if after is not None:
            out.append(f"You sent gripper {_g(a[3])} but the gripper is still closed (reading {g:.2f}). In past "
                       f"play, {_g(a[3])} only reaches ~{after:.2f}; {_g(gk['open_value'])} opens it fully in one step.")
    elif stage in ("grasp",) + holding_stages and a[3] < 0.25 and prev.stage in holding_stages:
        out.append(f"Gripper values below {_g(gk['close_value'])} let a held {thing} go.")
    want = a[:3]
    floor = _get(spec.K, "floor", "hand_min_z")
    nt = spec.K["floor"].get("near_target")
    if floor is not None and nt and _xy(s.hand - T) < nt["radius"]:
        floor = nt["min_z"]
    stopped = want[2] < s.hand[2] - 0.03 and ps.hand[2] - s.hand[2] < 0.005 and _xy(s.hand - want) < 0.03
    if floor is not None and want[2] < floor - 0.02 and s.hand[2] < floor + 0.01 and _xy(s.hand - want) < 0.03:
        out.append(f"The table stops the hand at z~{floor:.2f}.")
    elif stopped and floor is not None and s.hand[2] > floor + 0.03:
        out.append(f"The hand did not go down: it is stopped at z~{s.hand[2]:.2f} here, above the table.")
    elif stage == "position" and _n(s.hand - ps.hand) < 0.01 and _n(want - s.hand) > 0.02 and _n(want - ps.hand) > 0.02:
        # contact families: the hand was sent somewhere and barely moved - say where it stopped relative to the target
        off = s.hand - want
        words = [f"on its {'+' if v > 0 else '-'}{ax} side" for ax, v in zip("xy", off[:2]) if abs(v) >= 0.01]
        if abs(off[2]) >= 0.01:
            words.append("above it" if off[2] > 0 else "below it")
        out.append(f"The hand stopped short of your target: it moved less than 0.01 and is still {_n(off):.2f} from "
                   f"it, {' and '.join(words) or 'next to it'}; something is in the way there.")
    elif _n(want - ps.hand) > (spec.K["controller"].get("max_step") or 0.09) + 0.05 and _n(want - s.hand) > 0.02:
        out.append(f"Your target was {_n(want - ps.hand):.2f} away; the hand covers at most about "
                   f"{spec.K['controller']['max_move_per_step']:.2f} per step, so it is still on its way.")
    final_stages = ("carry", "place", "reach", "push", "press", "slide", "turn")
    if stage in final_stages and len(traj) >= 3:
        mk, tn = mover_key(spec), target_name(spec)
        d = [_n(mover_pos(spec, r.state) - target_point(spec, r.state, traj[0].state)) for r in traj[-3:]]
        if d[-1] < d[0] - 0.01:
            out.append(f"Progress: {mk} got closer to {tn} ({d[0]:.2f} -> {d[-1]:.2f}).")
        elif d[-1] > d[0] + 0.01:
            out.append(f"{mk} moved AWAY from {tn} ({d[0]:.2f} -> {d[-1]:.2f}).")
        else:
            out.append(f"{mk} has not moved toward {tn} for 2 steps (distance {d[-1]:.2f}).")
    return out


# ---------------------------------------------------------------- 8. Main entry point
def make_feedback(task_spec, state, info, trajectory, level="action") -> str:
    spec, s = task_spec, state
    traj = trajectory or []
    mk, tn = mover_key(spec), target_name(spec)
    first = traj[0].state if traj else None
    T = target_point(spec, s, first)
    d_goal = tdist(spec, mover_pos(spec, s) - T)
    if info.get("success"):
        return f"Task complete: {mk} is {d_goal:.3f} from {tn} (success needs < {spec.K['success']['radius']:.2f})."
    stage, tgt, gact, x = decide(spec, s, traj)
    if traj:
        traj[-1].stage = stage
    names = STAGES[spec.family]
    lines = [f"Stage {names.index(stage) + 1}/{len(names)} - {stage}: {goal_text(spec, stage)}."]
    gk = spec.K["gripper"]
    g = grip_reading(spec, s, traj)
    gw = "open" if g >= gk["closed_below"] else "closed"
    if s.gripper is not None:
        grip = (f"gripper reading {s.gripper:.2f} = {gw} (actions: {_g(gk['open_value'])} opens, "
                f"{_g(gk['close_value'])} closes, 0 barely moves it)")
    else:
        grip = (f"gripper {gw} by your last action (no reading; actions: {_g(gk['open_value'])} opens, "
                f"{_g(gk['close_value'])} closes)")
    mp = mover_pos(spec, s)
    d_side, d_z = _xy(mp - T), mp[2] - T[2]
    held = held_obj(spec, s) if spec.family in ("grasp", "insert", "tool") else None
    hk = spec.cfg["tool"] if spec.family == "tool" else spec.cfg["obj"]
    thing = spec.cfg["tool"].replace("_pos", "") if spec.family == "tool" else spec.cfg["objname"]
    if stage == "reach":
        lines.append(f"hand_pos is {d_side:.2f} sideways from {target_ref(spec)} and {d_z:+.2f} from it in z; {grip}.")
    elif stage == "approach":
        lines.append(f"The hand is {_xy(s.hand - held):.2f} sideways from {hk}; {grip}.")
    elif stage == "grasp":
        lines.append(f"The open hand is over {hk}, {s.hand[2] - held[2]:.2f} above it; {grip}.")
    elif stage in ("carry", "place"):
        hs = "held" if x.get("hold") == "yes" else "closed on but not confirmed held (held if it moves with the hand)"
        lines.append(f"The {thing} is {hs}; {mk} is {d_side:.2f} sideways from {target_ref(spec)} and {d_z:+.2f} from it in z.")
    elif stage == "position":
        # R2: the contact point is defined relative to an observed key, so it can be found from the observation (as
        # a target point is); the hand's offset from it in the same 'sideways + z' form as the other stages
        eff = s.tool if spec.family == "tool" else s.hand
        P = x["P"]
        lines.append(f"{'The held ' + thing if spec.family == 'tool' else 'The hand'} is {_xy(eff - P):.2f} sideways "
                     f"from the contact point ({contact_def(P - s.obj, spec.cfg['obj'])}) and {eff[2] - P[2]:+.2f} "
                     f"from it in z; {mk} is {tdist(spec, mp - T):.2f} from {target_ref(spec)}; {grip}.")
    else:
        lines.append(f"{mk} is {d_side:.2f} sideways from {target_ref(spec)} and {d_z:+.2f} from it in z; {grip}.")
    if level in ("direction", "action"):
        dv = tgt - s.hand
        parts = [f"{ax} {d:+.2f}" for ax, d in zip("xyz", dv) if abs(d) >= 0.01]
        mv = "keep the hand where it is" if not parts else "move the hand by " + ", ".join(parts) + " from hand_pos"
        gw_next = "open the gripper" if gact == gk["open_value"] else "close the gripper"
        lines.append(f"Next: {mv}; {gw_next}.")
    if level == "action":
        lines.append(f"Suggested next action: {_fmt(np.clip(tgt, -1, 1))[:-1]}, {_g(gact)}]")
    notes = diagnostics(spec, stage, s, info, traj, T)
    if x.get("wall") and len(traj) >= 2 and _n(s.hand - traj[-2].state.hand) < 0.004:
        w = x["wall"]
        notes = [f"The hand did not move: it is stopped at {w['axis']} {s.hand[AXES.index(w['axis'])]:.2f}, z "
                 f"{s.hand[2]:.2f}, where past moves toward {w['dir']} got stuck."] + \
            [n for n in notes if not n.startswith("The hand stopped short")]
    for note in notes[:2]:
        lines.append("Note: " + note)
    lines.append(f"Steps left: {spec.max_steps - (len(traj) - 1)}.")
    return "\n".join(lines)
