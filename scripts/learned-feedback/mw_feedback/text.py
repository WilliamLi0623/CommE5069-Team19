"""Feedback text: instruction, learned-fact sentences, stage goals, diagnostics and make_feedback (levels).

Moved unchanged from feedback_mw.py (refactor 2026-12-10); feedback_mw.py re-exports every name."""

from typing import List

import numpy as np

from .knowledge import AXES, CONTACT, MOVING, STAGES, _get
from .state import Record, _fmt, _g, _n, _xy
from .target import mover_key, mover_pos, obj_key, target_point
from .hold import grip_reading, held_obj
from .route import walls
from .plan import decide


def target_name(spec):
    """'goal_pos' when the learned target IS a goal key (all axes, offset < 1 cm), else 'the target point'."""
    ax = spec.K["target"]["axes"]
    g = spec.cfg["goal"]
    if len(g) == 1 and g[0][1] == "xyz" and all(a["anchor"] == "goal" and abs(a["offset"]) < 0.01 for a in ax.values()):
        return g[0][0]
    return "the target point"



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
    who = "the hand carrying the object" if w.get("kind") == "carry" else "the hand"
    return (f"In past play {who} got stuck moving toward {w['dir']} at {w['axis']} about {w['face']:.2f} (seen at "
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
    if x.get("carry_floor") is not None:
        notes = [f"Earlier the held {thing} stopped moving sideways (caught on something below): carry it at z "
                 f"{x['carry_floor']:.2f} or higher until it is over {tn}."] + notes
    if x.get("backed_out"):
        notes = ["The hand could not rise here (something is above it): move it back out the way it came in first."] + notes
    if x.get("position_floor") is not None:
        notes = [f"Earlier the hand stopped moving sideways (caught on something): travel at z "
                 f"{x['position_floor']:.2f} or higher until it is above where it is going."] + notes
    for note in notes[:2]:
        lines.append("Note: " + note)
    lines.append(f"Steps left: {spec.max_steps - (len(traj) - 1)}.")
    return "\n".join(lines)
