"""Gen-1 learned-dynamics feedback program wrapper over mw_feedback.

Modifies only feedback text (`contact_def`, `diagnostics`, `make_feedback`) to fix
four `facts`-level failure mechanisms diagnosed from Gen-0 trajectories while leaving
the planner, dynamics model, knowledge files, and `direction`/`action` commands intact:
  1. Replace unsigned "X sideways" with signed per-axis offsets (dx, dy, dz).
  2. Format Stage-1 contact_def consistently with target_def (key + axis offsets).
  3. Add low-z obstacle clearance attribution when blocked below contact height.
  4. Add repeated-action stall diagnostic when identical actions yield <0.01 progress.
"""
from feedback_mw import *  # noqa: F401,F403
import numpy as np

from mw_feedback.knowledge import AXES, STAGES, _get
from mw_feedback.state import _fmt, _g, _n, _xy
from mw_feedback.target import mover_key, mover_pos, target_point
from mw_feedback.hold import grip_reading, held_obj
from mw_feedback.plan import decide
from mw_feedback.text import (
    _grip_after,
    goal_text,
    target_name,
    target_ref,
    tdist,
)


def _axis_gap(diff) -> str:
    return f"{diff[0]:+.2f} in x, {diff[1]:+.2f} in y, and {diff[2]:+.2f} in z"


def contact_def(rel, key):
    """Axis-aligned contact point offset matching target_def() phrasing."""
    parts = []
    for ax, v in zip("xyz", rel):
        if abs(v) >= 0.01:
            parts.append(f"{ax} = {key} {ax} {v:+.2f}")
        else:
            parts.append(f"{ax} = {key} {ax}")
    return ", ".join(parts)


def diagnostics(spec, stage, s, info, traj, T, P=None):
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
    elif stage == "position" and _n(s.hand - ps.hand) < 0.01 and _n(want - s.hand) > 0.02:
        off = s.hand - want
        if P is not None and s.hand[2] < P[2] - 0.03:
            out.append(f"The hand stopped short of your target while {P[2] - s.hand[2]:.2f} below the contact point "
                       f"height; an obstacle blocks lateral approach at this z.")
        else:
            words = [f"on its {'+' if v > 0 else '-'}{ax} side" for ax, v in zip("xy", off[:2]) if abs(v) >= 0.01]
            if abs(off[2]) >= 0.01:
                words.append("above it" if off[2] > 0 else "below it")
            out.append(f"The hand stopped short of your target: it moved less than 0.01 and is still {_n(off):.2f} from "
                       f"it, {' and '.join(words) or 'next to it'}; something is in the way there.")
    elif _n(want - ps.hand) > (spec.K["controller"].get("max_step") or 0.09) + 0.05 and _n(want - s.hand) > 0.02:
        out.append(f"Your target was {_n(want - ps.hand):.2f} away; the hand covers at most about "
                   f"{spec.K['controller']['max_move_per_step']:.2f} per step, so it is still on its way.")

    # Count consecutive identical rounded 4-D actions with negligible progress
    cur_cmd = tuple(round(float(v), 2) for v in a[:4])
    consec = 0
    for r in reversed(traj[1:]):
        if r.action is None:
            break
        cmd = tuple(round(float(v), 2) for v in r.action[:4])
        if cmd == cur_cmd:
            consec += 1
        else:
            break
    if consec >= 2:
        hand_stalled = _n(s.hand - ps.hand) < 0.01
        d_now = _n(mover_pos(spec, s) - T)
        d_prev = _n(mover_pos(spec, ps) - target_point(spec, ps, traj[0].state))
        if hand_stalled and d_now >= d_prev - 0.01:
            out.append(f"You repeated the same action for {consec} consecutive steps with less than 0.01 progress.")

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
    P_pos = None
    if stage == "reach":
        lines.append(f"hand_pos is {_axis_gap(mp - T)} from {target_ref(spec)}; {grip}.")
    elif stage == "approach":
        lines.append(f"The hand is {_axis_gap(s.hand - held)} from {hk}; {grip}.")
    elif stage == "grasp":
        lines.append(f"The open hand is over {hk}, {s.hand[2] - held[2]:.2f} above it; {grip}.")
    elif stage in ("carry", "place"):
        hs = "held" if x.get("hold") == "yes" else "closed on but not confirmed held (held if it moves with the hand)"
        lines.append(f"The {thing} is {hs}; {mk} is {_axis_gap(mp - T)} from {target_ref(spec)}.")
    elif stage == "position":
        eff = s.tool if spec.family == "tool" else s.hand
        P_pos = x["P"]
        who_s = "The held " + thing if spec.family == "tool" else "The hand"
        lines.append(
            f"{who_s} is {_axis_gap(eff - P_pos)} from the contact point ({contact_def(P_pos - s.obj, spec.cfg['obj'])}); "
            f"{mk} is {tdist(spec, mp - T):.2f} from {target_ref(spec)}; {grip}."
        )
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
