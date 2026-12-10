"""
Feedback program v1 for llf-metaworld-pick-place-v2: env dynamics LEARNED FROM PLAY, no expert policy.

Inputs at run time
  * observation['observation']   hand_pos, gripper_distance_apart, puck_pos, goal_pos
  * info (full)                   success, obj_to_target, near_object, grasp_success, rewards
  * trajectory                    this episode's states, actions, rewards, info
  * knowledge/<env>.json          written by analyze_pick_place.py from many logged episodes (scripted play only:
                                  exploration + noisy rounds of this program; neither the expert policy nor the
                                  env's feedback text is ever read)
                                  Every learned fact is required: a missing one raises an error (no defaults).
Never read: the scripted expert, observation['feedback'], env source constants.

Built-in task knowledge (the only prior): what the observation keys mean; an action is [x, y, z, g] with
g in [-1, 1]; the task is to get the puck (puck_pos) to goal_pos. Every height, threshold, gripper value,
success radius and the fact that the goal is a point in the air come from the knowledge file.

Plan = generic pick-and-place reasoning with learned parameters:
  approach -> grasp -> carry -> place ; each is re-decided from the current state every step.

Written from feedback_hand_insert_v4.py: the same plan, hold check, sentences and LEVELS; only the task parts
differ (observation keys, the goal is a point in the air instead of a hole, the last stage holds the puck at
goal_pos instead of pushing it down into a hole).

LEVELS (identical rule in feedback_assembly_v2.py, feedback_hand_insert_v4.py and feedback_pick_place_v1.py)
  facts     : stage + its goal (in words), the current state (distances, hold status, gripper reading), what happened
              (progress, drops, blocked moves) and what past play showed about the env. No commands and no number
              that gives a target, a height to go to or a move.
  direction : facts + "Next: move the hand by dx, dy, dz from hand_pos; open/close the gripper" (a relative move; never the
              absolute target, never the action's gripper value).
  action    : direction + "Suggested next action: [x, y, z, g]" (the absolute target).
  Diagnostic notes (what went wrong last step) are shown at every level and contain no target coordinates.
"""
import ast
import json
import os
import pathlib
import re
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

ENV = "llf-metaworld-pick-place-v2"


# ---------------------------------------------------------------- 1. Knowledge -> spec
def knowledge_path(env_name):
    d = os.environ.get("FEEDBACK_KNOWLEDGE_DIR")
    base = pathlib.Path(d) if d else pathlib.Path(__file__).resolve().parent / "knowledge"
    return base / f"{env_name}.json"


@dataclass
class Spec:
    max_steps: int
    K: dict
    open_value: float = None
    close_value: float = None
    open_level: float = None
    closed_level: float = None
    closed_below: float = None
    hover_dz: float = None
    grasp_dz: float = None
    align_xy: float = None
    carry_step: float = None
    table_z: float = None
    success_r: float = None
    held_rate: float = None
    goal_h: list = None
    max_step: float = None
    held_table: dict = field(default_factory=dict)
    dz_edges: list = field(default_factory=list)
    dxy_edges: list = field(default_factory=list)


def _get(d, *path, default=None):
    for p in path:
        if not isinstance(d, dict) or d.get(p) is None:
            return default
        d = d[p]
    return d


REQUIRED_K = [("controller", "max_move_per_step"), ("carry", "rate_closing"), ("carry", "rate_not_closing"),
              ("grasp", "reading_after_hold"), ("grasp", "reading_after_miss")]   # read straight from K
REQUIRED = {  # spec field -> knowledge path.  No defaults: a missing fact is an error, not a silent guess.
    "open_value": ("gripper", "open_value"), "close_value": ("gripper", "close_value"),
    "open_level": ("gripper", "open_level"), "closed_level": ("gripper", "closed_level"),
    "closed_below": ("gripper", "closed_below"),
    "hover_dz": ("grasp", "hover_dz"), "grasp_dz": ("grasp", "best_target_dz"), "align_xy": ("grasp", "align_xy"),
    "carry_step": ("carry", "max_step_kept"), "table_z": ("floor", "hand_min_z"),
    "success_r": ("success", "radius"), "held_rate": ("success", "held_rate"),
    "goal_h": ("success", "goal_height_above_rest"), "max_step": ("controller", "max_step"),
}


def make_spec(env_name, max_steps):
    if env_name != ENV:
        raise RuntimeError(f"{__file__} supports only {ENV}")
    p = knowledge_path(env_name)
    if not p.exists():
        raise RuntimeError(f"No knowledge at {p}. Run collect_play.py then analyze_pick_place.py first.")
    K = json.load(open(p))
    s = Spec(max_steps=max_steps, K=K)
    missing = []
    for f, path in REQUIRED.items():
        v = _get(K, *path)
        if v is None:
            missing.append(".".join(path))
        setattr(s, f, v)
    missing += [".".join(q) for q in REQUIRED_K if _get(K, *q) is None]
    if missing:
        raise RuntimeError(f"Knowledge file lacks {missing}; collect more play and re-run analyze_pick_place.py.")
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


def parse_state(obs, spec=None) -> State:
    d = _find(obs)
    if d is None:
        raise ValueError(f"No hand_pos/gripper_distance_apart/puck_pos/goal_pos in {str(obs)[:300]!r}")
    return State(_vec(d["hand_pos"]), float(_vec(d["gripper_distance_apart"])[0]), _vec(d["puck_pos"]),
                 _vec(d["goal_pos"]))


def _n(v):
    return float(np.linalg.norm(v))


def _xy(v):
    return float(np.linalg.norm(np.asarray(v)[:2]))


def _fmt(v):
    return "[" + ", ".join(f"{x:.2f}" for x in v) + "]"


def _g(v):
    return f"{v:g}"


# ---------------------------------------------------------------- 3. Learned held model + trajectory evidence
def _bin(x, edges):
    for i in range(len(edges) - 1):
        if edges[i] <= x < edges[i + 1]:
            return i
    return None


def p_held_prior(spec, s):
    """P(puck follows the hand) from the learned table; 0 if unknown / too few samples."""
    i, j = _bin(s.hand[2] - s.obj[2], spec.dz_edges), _bin(_xy(s.hand - s.obj), spec.dxy_edges)
    if i is None or j is None:
        return 0.0
    v = spec.held_table.get(f"{int(s.gripper < spec.closed_below)},{i},{j}")
    return v["rate"] if v and v["n"] >= 5 else 0.0


def held_evidence(traj):
    """From the last move in THIS episode: True (puck moved with the hand), False (hand moved away, puck
    stayed), None (no informative move)."""
    if len(traj) < 2:
        return None
    a, b = traj[-2].state, traj[-1].state
    dh, do = b.hand - a.hand, b.obj - a.obj
    if _n(dh) < 0.015:
        return None
    # only a pull or lift tells: a hand moving down or toward the puck can push it or press it on the table
    # (same rule as is_pull in analyze_play.py, which built the held model)
    if not (np.dot(dh[:2], (a.obj - a.hand)[:2]) <= 0 or dh[2] > 0.01):
        return None
    return _n(do - dh) < 0.35 * _n(dh)


def hold_status(spec, s, traj=None):
    """'yes' | 'no' | 'unconfirmed'.  Evidence from this episode beats the learned prior; a closed gripper in a
    plausible spot without evidence is 'unconfirmed' and gets tested by trying the carry move."""
    if s.gripper >= spec.closed_below:
        return "no"
    prior = p_held_prior(spec, s)
    plausible = prior >= 0.15
    ev = held_evidence(traj) if traj else None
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
    "approach": "open the gripper and bring the hand above puck_pos",
    "grasp": "lower the open hand onto puck_pos and close the gripper",
    "carry": "lift the held puck (gripper closed) and carry it toward goal_pos",
    "place": "bring the held puck onto goal_pos and keep it there",
}


def _stage(spec, s, hold):
    if hold in ("yes", "unconfirmed"):
        return "place" if _n(s.obj - s.goal) < spec.carry_step else "carry"
    if _xy(s.hand - s.obj) < spec.align_xy and s.gripper >= spec.closed_below:
        return "grasp"
    return "approach"


def infer_stage(spec, s, info):
    return _stage(spec, s, hold_status(spec, s))


def waypoint(spec, stage, s):
    if stage == "approach":
        tgt, g = np.array([s.obj[0], s.obj[1], s.obj[2] + max(spec.hover_dz, 0.05)]), spec.open_value
    elif stage == "grasp":
        tgt, g = np.array([s.obj[0], s.obj[1], s.obj[2] + spec.grasp_dz]), spec.close_value
    elif stage == "carry":   # move the held puck straight toward goal_pos, at most carry_step per step
        off = s.goal - s.obj
        if _n(off) > spec.carry_step:
            off = off * spec.carry_step / _n(off)
        tgt, g = s.hand + off, spec.close_value
    else:                    # put the puck on goal_pos: the hand goes to goal_pos + (hand - puck)
        tgt, g = s.goal + (s.hand - s.obj), spec.close_value
    return np.clip(tgt, -1, 1), g


# ---------------------------------------------------------------- 5. Diagnostics from this episode + knowledge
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
        out.append("The puck is no longer held: it did not move with the hand.")

    # gripper: compare what the agent sent with what that value does (learned)
    if ps.gripper < spec.closed_below and spec.open_value < a[3] < 0.25 and s.gripper < spec.closed_below \
            and stage == "approach":
        after = _grip_after(spec, a[3])
        out.append(f"You sent gripper {_g(a[3])} but the gripper is still closed (reading {s.gripper:.2f}). In past "
                   f"play, {_g(a[3])} only reaches ~{after:.2f}; {_g(spec.open_value)} opens it fully in one step.")
    elif stage in ("grasp", "carry", "place") and a[3] < 0.25 and prev.stage in ("carry", "place"):
        out.append(f"Gripper values below {_g(spec.close_value)} let a held puck go.")
    if stage == "approach" and prev.stage == "approach" and ps.gripper < spec.closed_below \
            and a[3] >= 0.4 and _xy(ps.hand - ps.obj) < 0.05:
        r_c = _get(spec.K, "grasp", "rate_if_closed_before", default=None)
        r_o = _get(spec.K, "grasp", "rate_if_open_before", default=None)
        if r_c is not None:
            out.append(f"Closing an already-closed gripper on the puck holds it only {r_c:.0%} of the time in past "
                       f"play ({r_o:.0%} if it was open first).")

    # hand: blocked by the table / far target
    want = a[:3]
    if want[2] < spec.table_z - 0.02 and s.hand[2] < spec.table_z + 0.01 and _xy(s.hand - want) < 0.03:
        out.append(f"The table stops the hand at z~{spec.table_z:.2f}.")
    elif _n(want - ps.hand) > spec.max_step + 0.05 and _n(want - s.hand) > 0.02:
        out.append(f"Your target was {_n(want - ps.hand):.2f} away; the hand covers at most about "
                   f"{spec.K['controller']['max_move_per_step']:.2f} per step, so it is still on its way.")

    # progress, same template as the other task programs; the goal is a 3-D point here, so 3-D in both stages
    if stage in ("carry", "place") and len(traj) >= 3:
        d = [_n(r.state.obj - r.state.goal) for r in traj[-3:]]
        tgt, how = "goal_pos", ""
        if d[-1] < d[0] - 0.01:
            out.append(f"Progress: puck_pos got closer to {tgt} ({how}{d[0]:.2f} -> {d[-1]:.2f}).")
        elif d[-1] > d[0] + 0.01:
            out.append(f"puck_pos moved AWAY from {tgt} ({how}{d[0]:.2f} -> {d[-1]:.2f}).")
        else:
            out.append(f"puck_pos has not moved toward {tgt} for 2 steps ({how}distance {d[-1]:.2f}).")
    return out


# ---------------------------------------------------------------- 5b. Task instruction (replaces the env's)
def make_instruction(task_spec) -> str:
    """Task instruction, the same at every level. Written ONLY from the built-in task knowledge plus learned facts
    (the env's instruction is never read). Same sentences as the other task's program; only the task line, the
    env limits and the success condition differ."""
    spec, K = task_spec, task_spec.K
    c, cr = K["controller"], K["carry"]
    zero = _get(K, "gripper", "table", "0.0", "from_closed", "median_after")
    rh, rm = _get(K, "grasp", "reading_after_hold"), _get(K, "grasp", "reading_after_miss")
    lines = ["Task: get the puck (puck_pos) to the goal (goal_pos). Each observation gives hand_pos (robot hand x, y, z), "
             "gripper_distance_apart (how open the gripper is), puck_pos (the puck's x, y, z) and goal_pos (the "
             "goal's x, y, z).",
             "An action is [x, y, z, g]: x, y, z is where to move the hand, g in [-1, 1] sets the gripper.",
             f"Learned from play: x, y, z is an absolute target position, not a change. The hand moves toward it by "
             f"at most about {c['max_move_per_step']:.2f} per step, so far targets take several steps."]
    g = (f"Gripper: {_g(spec.open_value)} opens it fully (reading about {spec.open_level:.1f}); "
         f"{_g(spec.close_value)} closes it (reading about {spec.closed_level:.2f})")
    if zero is not None and zero < spec.closed_below + 0.2:
        g += f"; 0 does NOT open a closed gripper (it only reaches about {zero:.2f})"
    g += "."
    if rh and rm:
        g += f" After a successful grasp the reading was about {rh[1]:.2f} (about {rm[1]:.2f} after a miss)."
    if cr.get("rate_closing") is not None and cr.get("rate_not_closing") is not None:
        g += (f" In past play a carried puck stayed held {cr['rate_closing']:.0%} of the time with the gripper "
              f"closed vs {cr['rate_not_closing']:.0%} without.")
    lines.append(g)
    lines.append(f"The table stops the hand at z about {spec.table_z:.2f}. goal_pos is a point in the air: in past "
                 f"play it was {spec.goal_h[0]:.2f} to {spec.goal_h[2]:.2f} above the resting puck, and the puck "
                 f"was held in the gripper at {spec.held_rate:.0%} of successes.")
    lines.append(f"Success: the puck within {spec.success_r:.2f} of goal_pos (distance in x, y and z).")
    lines.append("Each step you also get feedback computed from the current state; it is the most reliable guide.")
    return "\n".join(lines)


# ---------------------------------------------------------------- 6. Main entry point
def make_feedback(task_spec, state, info, trajectory, level="action") -> str:
    spec, s = task_spec, state
    d_goal = info.get("obj_to_target")
    d_goal = _n(s.obj - s.goal) if d_goal is None else float(d_goal)
    if info.get("success"):
        return f"Task complete: the puck is {d_goal:.3f} from the goal (success needs < {spec.success_r:.2f})."

    hold = hold_status(spec, s, trajectory)
    stage = _stage(spec, s, hold)
    if trajectory:
        trajectory[-1].stage = stage          # keep the recorded stage consistent with the evidence-based one
    lines = [f"Stage {STAGES.index(stage) + 1}/4 - {stage}: {GOAL_TEXT[stage]}."]

    gw = "open" if s.gripper >= spec.closed_below else "closed"
    grip = (f"gripper reading {s.gripper:.2f} = {gw} (actions: {_g(spec.open_value)} opens, "
            f"{_g(spec.close_value)} closes, 0 barely moves it)")
    pg = _xy(s.obj - s.goal)
    # Stage line: the SAME at every level. Facts only - current state and distances. No commands and no number
    # that gives a target, a height or a move (see LEVELS in the module docstring).
    d_side, d_z = pg, s.obj[2] - s.goal[2]
    if stage == "approach":
        lines.append(f"The hand is {_xy(s.hand - s.obj):.2f} sideways from puck_pos; {grip}.")
    elif stage == "grasp":
        lines.append(f"The open hand is over puck_pos, {s.hand[2] - s.obj[2]:.2f} above it; {grip}.")
    elif stage == "carry" and hold == "unconfirmed":
        lines.append(f"The gripper is closed at the puck but the hold is not confirmed yet: it is held if the "
                     f"puck moves with the hand. puck_pos is {d_side:.2f} sideways from goal_pos and "
                     f"{d_z:+.2f} from goal_pos in z.")
    elif stage == "carry":
        lines.append(f"The puck is held; puck_pos is {d_side:.2f} sideways from goal_pos and {d_z:+.2f} from "
                     f"goal_pos in z.")
    else:
        lines.append(f"The held puck is {d_side:.3f} sideways from goal_pos and {d_z:+.2f} from goal_pos in z.")
    tgt, g = waypoint(spec, stage, s)
    if level in ("direction", "action"):
        dv = tgt - s.hand
        parts = [f"{ax} {d:+.2f}" for ax, d in zip("xyz", dv) if abs(d) >= 0.01]
        mv = "keep the hand where it is" if not parts else "move the hand by " + ", ".join(parts) + " from hand_pos"
        gw_next = "open the gripper" if g == spec.open_value else "close the gripper"
        lines.append(f"Next: {mv}; {gw_next}.")
    if level == "action":
        lines.append(f"Suggested next action: {_fmt(tgt)[:-1]}, {_g(g)}]")
    for note in diagnostics(spec, stage, s, info, trajectory)[:2]:
        lines.append("Note: " + note)
    lines.append(f"Steps left: {spec.max_steps - (len(trajectory) - 1)}.")
    return "\n".join(lines)
