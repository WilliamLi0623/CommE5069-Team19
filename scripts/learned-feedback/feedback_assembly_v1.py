"""
Feedback program v1 for llf-metaworld-assembly-v2: env dynamics LEARNED FROM PLAY, no expert policy.

Inputs at run time
  * observation['observation']   hand_pos, gripper, wrench_pos, peg_pos
  * info (full)                   success, in_place_reward, grasp_success, ... (meanings checked by the analyzer)
  * trajectory                    this episode's states, actions, rewards, info
  * knowledge/<env>.json          written by analyze_assembly.py from logged play (exploration, program-guided
                                  play and LLM runs; never the scripted expert nor the env's feedback text)
Never read: the scripted expert, observation['feedback'], observation['instruction'], env source constants.

Built-in task knowledge (the only prior): what the observation keys mean (wrench_pos = a point on the wrench,
peg_pos = the peg); an action is [x, y, z, g] with g in [-1, 1]; the job is to put the wrench onto the peg.
Where the wrench must be relative to the peg, heights, gripper values and thresholds all come from the knowledge
file.

Plan = generic pick-and-place reasoning with learned parameters, re-decided from the current state every step:
  approach -> grasp -> carry (lift + move the wrench to the learned placement point) -> place (lower it)
Same API as feedback_hand_insert_v3.py (make_spec, parse_state, infer_stage, Record, make_feedback,
make_instruction, supports).
"""
import ast
import json
import os
import pathlib
import re
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

ENV = "llf-metaworld-assembly-v2"


# ---------------------------------------------------------------- 1. Knowledge -> spec
def knowledge_path(env_name):
    d = os.environ.get("FEEDBACK_KNOWLEDGE_DIR")
    base = pathlib.Path(d) if d else pathlib.Path(__file__).resolve().parent / "knowledge"
    return base / f"{env_name}.json"


def _get(d, *path, default=None):
    for p in path:
        if not isinstance(d, dict) or d.get(p) is None:
            return default
        d = d[p]
    return d


@dataclass
class Spec:
    max_steps: int
    K: dict
    open_value: float = None
    close_value: float = None
    open_level: float = None
    closed_below: float = None
    hover_dz: float = None
    grasp_dz: float = None
    align_xy: float = None
    carry_z: float = None
    carry_step: float = None
    max_step: float = None
    hand_min_z: float = None
    place_off: np.ndarray = None
    place_tol: float = None
    place_z: float = None
    held_dz: float = None
    hold_reading: float = None
    close_dz: float = None
    held_table: dict = field(default_factory=dict)
    dz_edges: list = field(default_factory=list)
    dxy_edges: list = field(default_factory=list)


REQUIRED = {  # spec field -> knowledge path.  No defaults: a missing fact is an error, not a silent guess.
    "open_value": ("gripper", "open_value"), "close_value": ("gripper", "close_value"),
    "open_level": ("gripper", "open_level"), "closed_below": ("gripper", "closed_below"),
    "grasp_dz": ("grasp", "best_target_dz"), "carry_z": ("carry", "best_carry_z"),
    "carry_step": ("carry", "max_step_kept"), "max_step": ("controller", "max_step"),
    "hand_min_z": ("floor", "hand_min_z"), "place_off": ("place", "offset_xy"),
    "close_dz": ("grasp", "close_max_start_dz"),
}


def make_spec(env_name, max_steps):
    if env_name != ENV:
        raise RuntimeError(f"{__file__} supports only {ENV}")
    p = knowledge_path(env_name)
    if not p.exists():
        raise RuntimeError(f"No knowledge at {p}. Run collect_play.py --env_name {ENV} then analyze_assembly.py.")
    K = json.load(open(p))
    s = Spec(max_steps=max_steps, K=K)
    missing = []
    for f, path in REQUIRED.items():
        v = _get(K, *path)
        if v is None:
            missing.append(".".join(path))
        setattr(s, f, v)
    if missing:
        raise RuntimeError(f"Knowledge file lacks {missing}; collect more play and re-run the analyzer.")
    s.place_off = np.array(s.place_off, dtype=float)
    s.hover_dz = _get(K, "grasp", "hover_dz", default=None)
    s.align_xy = _get(K, "grasp", "align_xy", default=None)
    s.held_dz = (_get(K, "held_model", "held_dz") or [None, None, None])[1]
    r = _get(K, "place", "radius")
    s.place_tol = min(r, 0.015) if r else 0.01      # aim tighter than the success region
    sz = _get(K, "place", "success_hand_z")
    s.place_z = max(sz[0], s.hand_min_z) if sz else s.hand_min_z
    rh, rm = _get(K, "grasp", "reading_after_hold"), _get(K, "grasp", "reading_after_miss")
    s.hold_reading = (rh[1] + rm[1]) / 2 if rh and rm and rh[1] > rm[1] + 0.05 else None
    s.held_table = _get(K, "held_model", "table", default={})
    s.dz_edges = _get(K, "held_model", "dz_edges", default=[])
    s.dxy_edges = _get(K, "held_model", "dxy_edges", default=[])
    return s


def supports(env_name):
    return env_name == ENV


# ---------------------------------------------------------------- 2. State parsing
@dataclass
class State:
    hand: np.ndarray
    gripper: float
    obj: np.ndarray
    goal: np.ndarray


@dataclass
class Record:
    state: State
    info: dict
    action: Optional[np.ndarray] = None
    invalid: bool = False
    reward: Optional[float] = None
    stage: str = ""


_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?")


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
    return None


def parse_state(obs, spec=None) -> State:
    d = _find(obs)
    if d is None:
        raise ValueError(f"No hand_pos/gripper/wrench_pos/peg_pos in {str(obs)[:300]!r}")
    return State(_vec(d["hand_pos"]), float(_vec(d["gripper"])[0]), _vec(d["wrench_pos"]), _vec(d["peg_pos"]))


def _n(v):
    return float(np.linalg.norm(v))


def _xy(v):
    return float(np.linalg.norm(np.asarray(v)[:2]))


def _fmt(v):
    return "[" + ", ".join(f"{x:.2f}" for x in v) + "]"


def _g(v):
    return f"{v:g}"


# ---------------------------------------------------------------- 3. Holding: learned prior + this episode
def _bin(x, edges):
    for i in range(len(edges) - 1):
        if edges[i] <= x < edges[i + 1]:
            return i
    return None


def p_held_prior(spec, s):
    i, j = _bin(s.hand[2] - s.obj[2], spec.dz_edges), _bin(_xy(s.hand - s.obj), spec.dxy_edges)
    if i is None or j is None:
        return 0.0
    v = spec.held_table.get(f"{int(s.gripper < spec.closed_below)},{i},{j}")
    return v["rate"] if v and v["n"] >= 5 else 0.0


def held_evidence(traj, spec=None):
    """Did the wrench move with the hand on the last step?  Only counts if the gripper was ALREADY closed before
    the move (a move while the fingers close can shove the wrench without meaning it is not held)."""
    if len(traj) < 2:
        return None
    a, b = traj[-2].state, traj[-1].state
    if spec is not None and a.gripper >= spec.closed_below:
        return None
    dh, do = b.hand - a.hand, b.obj - a.obj
    if _n(dh) < 0.015:
        return None
    return _n(do - dh) < 0.35 * _n(dh)


def hold_status(spec, s, traj=None):
    if s.gripper >= spec.closed_below:
        return "no"
    prior = p_held_prior(spec, s)
    # learned: the reading stays higher when the fingers close on the wrench than on nothing
    in_fingers = spec.hold_reading is not None and s.gripper >= spec.hold_reading and _xy(s.hand - s.obj) < 0.04
    plausible = prior >= 0.15 or in_fingers
    ev = held_evidence(traj, spec) if traj else None
    if ev is True:
        return "yes" if plausible or (_xy(s.hand - s.obj) < 0.04 and 0 < s.hand[2] - s.obj[2] < 0.08) else "no"
    if ev is False:
        return "no"
    if prior >= 0.5:
        return "yes"
    return "unconfirmed" if plausible else "no"


# ---------------------------------------------------------------- 4. Stage + waypoint
STAGES = ["approach", "grasp", "carry", "place"]
GOAL_TEXT = {
    "approach": "open the gripper and bring the hand right above the wrench point (wrench_pos)",
    "grasp": "lower the open hand onto the wrench point and close the gripper",
    "carry": "lift the held wrench and move it so that wrench_pos sits at the placement point next to the peg",
    "place": "lower the held wrench straight down so it slides onto the peg",
}


def place_point(spec, s):
    """Where wrench_pos must be (x, y) for the wrench to sit on the peg (learned offset from peg_pos)."""
    return s.goal[:2] + spec.place_off


def _stage(spec, s, hold, prev_stage=None):
    if hold in ("yes", "unconfirmed"):
        d = _xy(s.obj[:2] - place_point(spec, s))
        # hysteresis: once placing, small drift is corrected in place instead of going back up
        tol = spec.place_tol * (2.5 if prev_stage == "place" else 1.0)
        return "place" if d < tol else "carry"
    if _xy(s.hand - s.obj) < spec.align_xy and s.gripper >= spec.closed_below:
        return "grasp"
    return "approach"


def infer_stage(spec, s, info):
    return _stage(spec, s, hold_status(spec, s))


def waypoint(spec, stage, s):
    if stage == "approach":
        z = max(s.obj[2] + max(spec.hover_dz or 0.0, 0.05), spec.hand_min_z + 0.02)
        tgt, g = np.array([s.obj[0], s.obj[1], z]), spec.open_value
    elif stage == "grasp":   # go down open; close only once the hand is low enough (learned)
        z = max(s.obj[2] + spec.grasp_dz, spec.hand_min_z)
        g = spec.close_value if s.hand[2] - s.obj[2] < spec.close_dz else spec.open_value
        tgt = np.array([s.obj[0], s.obj[1], z])
    elif stage == "carry":
        off = place_point(spec, s) - s.obj[:2]
        lifting = s.hand[2] < spec.carry_z - 0.05
        step = spec.carry_step * (0.5 if lifting else 1.0)      # rise first, then travel
        if _n(off) > step:
            off = off * step / _n(off)
        tgt, g = np.array([s.hand[0] + off[0], s.hand[1] + off[1], spec.carry_z]), spec.close_value
    else:   # lined up: go down; slightly off: re-centre at the current height first
        off = place_point(spec, s) - s.obj[:2]
        z = spec.place_z if _n(off) < spec.place_tol else s.hand[2]
        tgt, g = np.array([s.hand[0] + off[0], s.hand[1] + off[1], z]), spec.close_value
    return np.clip(tgt, -1, 1), g


# ---------------------------------------------------------------- 5. Diagnostics
def _grip_after(spec, g, from_closed=True):
    row = _get(spec.K, "gripper", "table", str(min([-1.0, -0.5, 0.0, 0.5, 1.0], key=lambda v: abs(v - g))),
               "from_closed" if from_closed else "from_open", default=None)
    return row["median_after"] if row else None


def diagnostics(spec, stage, s, info, traj: List[Record]):
    out = []
    if len(traj) < 2:
        return out
    last, prev = traj[-1], traj[-2]
    ps = prev.state
    if last.invalid:
        out.append("Your last reply was not a valid action; the hand was held in place. Reply ONLY like [x, y, z, g].")
        return out
    a = last.action
    if a is None:
        return out
    if prev.stage in ("carry", "place") and stage in ("approach", "grasp"):
        out.append("The wrench is no longer held: it did not move with the hand. Grasp it again.")
    if ps.gripper < spec.closed_below and spec.open_value < a[3] < 0.25 and s.gripper < spec.closed_below \
            and stage == "approach":
        after = _grip_after(spec, a[3])
        out.append(f"You sent gripper {_g(a[3])} but the gripper is still closed (reading {s.gripper:.2f}). In past "
                   f"play, {_g(a[3])} only reaches ~{after:.2f}; {_g(spec.open_value)} opens it fully in one step.")
    elif stage in ("grasp", "carry", "place") and a[3] < 0.25 and prev.stage in ("carry", "place"):
        out.append(f"Keep the gripper value at {_g(spec.close_value)} while holding the wrench; lower values let it go.")
    if stage == "approach" and prev.stage == "approach" and ps.gripper < spec.closed_below \
            and a[3] >= 0.4 and _xy(ps.hand - ps.obj) < 0.05:
        r_c = _get(spec.K, "grasp", "rate_if_closed_before")
        r_o = _get(spec.K, "grasp", "rate_if_open_before")
        if r_c is not None:
            out.append(f"Closing an already-closed gripper holds the wrench only {r_c:.0%} of the time in past play "
                       f"({r_o:.0%} if it was open first). Open it ({_g(spec.open_value)}) above the wrench first.")
    want = a[:3]
    if want[2] < spec.hand_min_z - 0.01 and abs(s.hand[2] - spec.hand_min_z) < 0.01:
        out.append(f"The hand cannot go below z~{spec.hand_min_z:.2f}.")
    elif _n(want - ps.hand) > spec.max_step + 0.05 and _n(want - s.hand) > 0.02:
        out.append(f"Your target was {_n(want - ps.hand):.2f} away; the hand covers about "
                   f"{_get(spec.K, 'controller', 'max_move_per_step', default=spec.max_step):.2f} per step at most, "
                   f"so it is still on its way.")
    # true progress toward the placement point (info['obj_to_target'] is constant in this env, per the analyzer)
    if stage in ("carry", "place") and len(traj) >= 3:
        d = [_xy(r.state.obj[:2] - place_point(spec, r.state)) for r in traj[-3:]]
        if d[-1] < d[0] - 0.01:
            out.append(f"Progress: the wrench point got closer to the placement point ({d[0]:.2f} -> {d[-1]:.2f}).")
        elif d[-1] > d[0] + 0.01:
            out.append(f"The wrench moved AWAY from the placement point ({d[0]:.2f} -> {d[-1]:.2f}).")
    if stage == "place" and len(traj) >= 3 and abs(traj[-3].state.obj[2] - s.obj[2]) < 0.005 \
            and s.hand[2] > spec.place_z + 0.03:
        out.append("The wrench is not going down: it may be resting on top of the peg. Re-centre it on the "
                   "placement point and lower again.")
    return out


# ---------------------------------------------------------------- 5b. Task instruction (replaces the env's)
def make_instruction(task_spec) -> str:
    """Written ONLY from the built-in task knowledge plus learned facts; the env's instruction is never read."""
    spec, K = task_spec, task_spec.K
    lines = [
        "Task: put the wrench onto the peg. Each observation gives hand_pos (robot hand x, y, z), gripper (how open "
        "the gripper is), wrench_pos (a point on the wrench, x, y, z) and peg_pos (the peg, x, y, z).",
        "An action is [x, y, z, g]: x, y, z is where to move the hand, g in [-1, 1] sets the gripper.",
    ]
    c = K.get("controller", {})
    if c.get("max_move_per_step"):
        lines.append(f"Learned from play: x, y, z is an absolute target position, not a change. The hand moves "
                     f"toward it by at most about {c['max_move_per_step']:.2f} per step and cannot go below "
                     f"z~{spec.hand_min_z:.2f}.")
    zero = _get(K, "gripper", "table", "0.0", "from_closed", "median_after")
    g = (f"Gripper: {_g(spec.open_value)} opens it fully (reading about {spec.open_level:.1f}); "
         f"{_g(spec.close_value)} closes it")
    if zero is not None and zero < spec.closed_below + 0.2:
        g += f"; 0 does NOT open a closed gripper (it only reaches about {zero:.2f})"
    rh = _get(K, "held_model", "reading_when_held")
    if rh:
        g += f". While it holds the wrench the reading stays around {rh[1]:.2f}"
    lines.append(g + ".")
    po = spec.place_off
    lines.append(f"Learned from play: wrench_pos is NOT the part that goes over the peg. The wrench is on the peg "
                 f"when wrench_pos - peg_pos is about ({po[0]:+.2f}, {po[1]:+.2f}) in x, y and the wrench is lowered "
                 f"below the top of the peg; carry it at hand z about {spec.carry_z:.2f} so it clears the peg, then "
                 f"lower the hand to about {spec.place_z:.2f}.")
    lines.append("Each step you also get feedback computed from the current state; it is the most reliable guide.")
    return "\n".join(lines)


# ---------------------------------------------------------------- 6. Main entry point
def make_feedback(task_spec, state, info, trajectory, level="action") -> str:
    spec, s = task_spec, state
    if info.get("success"):
        return "Task complete: the wrench is on the peg."
    hold = hold_status(spec, s, trajectory)
    stage = _stage(spec, s, hold, trajectory[-2].stage if len(trajectory) >= 2 else None)
    if trajectory:
        trajectory[-1].stage = stage
    lines = [f"Stage {STAGES.index(stage) + 1}/4 - {stage}: {GOAL_TEXT[stage]}."]
    gw = "open" if s.gripper >= spec.closed_below else "closed"
    grip = (f"gripper reading {s.gripper:.2f} = {gw} (actions: {_g(spec.open_value)} opens, "
            f"{_g(spec.close_value)} closes, 0 barely moves it)")
    pp = place_point(spec, s)
    d_place = _xy(s.obj[:2] - pp)
    if stage == "approach":
        lines.append(f"The hand is {_xy(s.hand - s.obj):.2f} sideways from the wrench point; {grip}.")
    elif stage == "grasp":
        if s.hand[2] - s.obj[2] < spec.close_dz:
            lines.append(f"The open hand is low over the wrench point ({s.hand[2] - s.obj[2]:.2f} above it): close "
                         f"the gripper now ({_g(spec.close_value)}).")
        else:
            lines.append(f"The open hand is over the wrench point but {s.hand[2] - s.obj[2]:.2f} above it; in past "
                         f"play closing worked only from less than {spec.close_dz:.2f} above. Go down first with the "
                         f"gripper open ({_g(spec.open_value)}), then close.")
    elif stage == "carry" and hold == "unconfirmed":
        lines.append(f"The gripper is closed at the wrench but the hold is not confirmed yet. Test it by lifting "
                     f"toward z {spec.carry_z:.2f}, gripper {_g(spec.close_value)}. If the wrench does not rise "
                     f"with the hand, open and grasp again.")
    elif stage == "carry":
        lines.append(f"The wrench is held. The placement point for wrench_pos is ({pp[0]:.2f}, {pp[1]:.2f}) = "
                     f"peg_pos + ({spec.place_off[0]:+.2f}, {spec.place_off[1]:+.2f}); wrench_pos is {d_place:.2f} "
                     f"away from it. Keep the hand high (z about {spec.carry_z:.2f}) so the wrench clears the peg.")
    elif d_place < spec.place_tol:
        lines.append(f"The held wrench is lined up with the peg ({d_place:.3f} from the placement point). Lower the "
                     f"hand to z about {spec.place_z:.2f} without moving sideways. Gripper {_g(spec.close_value)}.")
    else:
        lines.append(f"The held wrench drifted {d_place:.3f} off the placement point ({pp[0]:.2f}, {pp[1]:.2f}). "
                     f"Re-centre it at the current height before lowering further. Gripper {_g(spec.close_value)}.")
    tgt, g = waypoint(spec, stage, s)
    if level in ("direction", "action"):
        dv = tgt - s.hand
        parts = [f"{ax} {d:+.2f}" for ax, d in zip("xyz", dv) if abs(d) >= 0.01]
        mv = "keep the hand where it is" if not parts else "move the hand by " + ", ".join(parts)
        lines.append(f"Next: {mv}; gripper {_g(g)}.")
    if level == "action":
        lines.append(f"Suggested next action: {_fmt(tgt)[:-1]}, {_g(g)}]")
    for note in diagnostics(spec, stage, s, info, trajectory)[:2]:
        lines.append("Note: " + note)
    lines.append(f"Steps left: {spec.max_steps - (len(trajectory) - 1)}.")
    return "\n".join(lines)
