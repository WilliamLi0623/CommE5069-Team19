"""Gen-2 feedback program: Gen-1 (feedback_mw_gen1.py) with the sign direction of the signed gaps reversed.

Gen-1 writes every signed per-axis gap as "<mover> is <mover - reference> from <reference>", for example
"The hand is +0.07 in x, -0.01 in y, and +0.17 in z from stick_pos". Each sign is then the opposite of the way the
mover has to travel. On stick-push (facts level, seeds 101-130) the first move of Qwen3.5-9B went to the stick in
4/30 episodes under that line, against 18/30 under Gen-0's unsigned line, and success fell from 19/30 to 8/30.

Gen-2 states the same gap from the mover's side: "<reference> is <reference - mover> from <mover>", for example
"stick_pos is -0.07 in x, +0.01 in y, and -0.17 in z from hand_pos". The numbers are Gen-1's numbers negated, so
adding them to the mover's observed coordinates gives the reference, and each sign is the direction of travel.
Nothing else changes: the stage line, the contact point definition, the gripper text, the notes, the direction and
action lines and the planner are Gen-1's.

FLIP selects which state lines use the new direction:
  "approach"  only the approach line of the grasp / insert / tool plans      (feedback_mw_gen2a.py)
  "all"       every signed state line: reach, approach, carry, place,
              position and the final stage                                   (feedback_mw_gen2b.py)
The two files differ in the FLIP line only.

Level rule: unchanged from Gen-1. The facts level still has no action vector and no movement command, and it carries
the same information as Gen-1's facts level.
"""
import hashlib
import pathlib

import numpy as np

import feedback_mw_gen1 as _gen1
from feedback_mw_gen1 import *  # noqa: F401,F403
from mw_feedback.knowledge import AXES, STAGES
from mw_feedback.state import _fmt, _g, _n
from mw_feedback.target import mover_key, mover_pos, target_point
from mw_feedback.hold import grip_reading, held_obj
from mw_feedback.plan import decide
from mw_feedback.text import goal_text, target_name, target_ref, tdist

FLIP = "approach"

# Gen-2 is defined as a change to one frozen Gen-1 file; refuse to run on top of anything else.
GEN1_SHA256 = "5356fb6a3d514ad09079d01f20747ca5c1c7335f2eaec1eb4a066a111c726bc0"
if hashlib.sha256(pathlib.Path(_gen1.__file__).read_bytes()).hexdigest() != GEN1_SHA256:
    raise RuntimeError(f"{_gen1.__file__} is not the frozen Gen-1 program (sha256 {GEN1_SHA256[:12]}...)")
if FLIP not in ("approach", "all"):
    raise RuntimeError(f"FLIP must be 'approach' or 'all', not {FLIP!r}")

_axis_gap = _gen1._axis_gap
contact_def = _gen1.contact_def
diagnostics = _gen1.diagnostics


def _flip(stage) -> bool:
    return FLIP == "all" or stage == "approach"


def _cap(text) -> str:
    """Sentence start: 'the target point (...)' -> 'The target point (...)'; observation keys stay as written."""
    return text[0].upper() + text[1:] if text.startswith("the ") else text


def make_feedback(task_spec, state, info, trajectory, level="action") -> str:
    spec, s = task_spec, state
    traj = trajectory or []
    mk, tn = mover_key(spec), target_name(spec)
    first = traj[0].state if traj else None
    T = target_point(spec, s, first, traj)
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
    held = held_obj(spec, s) if spec.family in ("grasp", "insert", "tool") else None
    hk = spec.cfg["tool"] if spec.family == "tool" else spec.cfg["obj"]
    thing = spec.cfg["tool"].replace("_pos", "") if spec.family == "tool" else spec.cfg["objname"]
    flip = _flip(stage)
    P_pos = None
    if stage == "reach":
        if flip:
            lines.append(f"{_cap(target_ref(spec))} is {_axis_gap(T - mp)} from hand_pos; {grip}.")
        else:
            lines.append(f"hand_pos is {_axis_gap(mp - T)} from {target_ref(spec)}; {grip}.")
    elif stage == "approach":
        if flip:
            lines.append(f"{hk} is {_axis_gap(held - s.hand)} from hand_pos; {grip}.")
        else:
            lines.append(f"The hand is {_axis_gap(s.hand - held)} from {hk}; {grip}.")
    elif stage == "grasp":
        lines.append(f"The open hand is over {hk}, {s.hand[2] - held[2]:.2f} above it; {grip}.")
    elif stage in ("carry", "place"):
        hs = "held" if x.get("hold") == "yes" else "closed on but not confirmed held (held if it moves with the hand)"
        if flip:
            lines.append(f"The {thing} is {hs}; {target_ref(spec)} is {_axis_gap(T - mp)} from {mk}.")
        else:
            lines.append(f"The {thing} is {hs}; {mk} is {_axis_gap(mp - T)} from {target_ref(spec)}.")
    elif stage == "position":
        eff = s.tool if spec.family == "tool" else s.hand
        P_pos = x["P"]
        cdef = contact_def(P_pos - s.obj, spec.cfg["obj"])
        rest = f"{mk} is {tdist(spec, mp - T):.2f} from {target_ref(spec)}; {grip}."
        if flip:
            who_k = f"the held {thing} ({spec.cfg['tool']})" if spec.family == "tool" else "hand_pos"
            lines.append(f"The contact point ({cdef}) is {_axis_gap(P_pos - eff)} from {who_k}; {rest}")
        else:
            who_s = "The held " + thing if spec.family == "tool" else "The hand"
            lines.append(f"{who_s} is {_axis_gap(eff - P_pos)} from the contact point ({cdef}); {rest}")
    else:
        if flip:
            lines.append(f"{_cap(target_ref(spec))} is {_axis_gap(T - mp)} from {mk}; {grip}.")
        else:
            lines.append(f"{mk} is {_axis_gap(mp - T)} from {target_ref(spec)}; {grip}.")
    if level in ("direction", "action"):
        dv = tgt - s.hand
        parts = [f"{ax} {d:+.2f}" for ax, d in zip("xyz", dv) if abs(d) >= 0.01]
        mv = "keep the hand where it is" if not parts else "move the hand by " + ", ".join(parts) + " from hand_pos"
        gw_next = "open the gripper" if gact == gk["open_value"] else "close the gripper"
        lines.append(f"Next: {mv}; {gw_next}.")
    if level == "action":
        lines.append(f"Suggested next action: {_fmt(np.clip(tgt, -1, 1))[:-1]}, {_g(gact)}]")
    notes = diagnostics(spec, stage, s, info, traj, T, P=P_pos)
    if x.get("wall") and len(traj) >= 2 and _n(s.hand - traj[-2].state.hand) < 0.004:
        w = x["wall"]
        notes = [f"The hand did not move: it is stopped at {w['axis']} {s.hand[AXES.index(w['axis'])]:.2f}, z "
                 f"{s.hand[2]:.2f}, where past moves toward {w['dir']} got stuck."] + \
            [n for n in notes if not n.startswith("The hand stopped short")]
    if x.get("carry_floor") is not None:
        notes = [f"Earlier the held {thing} stopped moving sideways (caught on something below): carry it at z "
                 f"{x['carry_floor']:.2f} or higher until it is over {tn}."] + notes
    if x.get("backed_out"):
        notes = ["The hand could not rise here (something is above it): move it back out the way it came in first."] + notes
    if x.get("position_floor") is not None:
        notes = [f"Earlier the hand stopped moving sideways (caught on something): travel at z "
                 f"{x['position_floor']:.2f} or higher until it is above where it is going."] + notes
    for note in notes[:3]:
        lines.append("Note: " + note)
    lines.append(f"Steps left: {spec.max_steps - (len(traj) - 1)}.")
    return "\n".join(lines)
