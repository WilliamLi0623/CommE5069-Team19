"""Stage + waypoint each step: the family plans (reach, grasp/insert, contact, tool) and their recoveries.

Moved unchanged from feedback_mw.py (refactor 2026-12-10); feedback_mw.py re-exports every name."""

from dataclasses import replace

import numpy as np

from .knowledge import AXES, CLEAR, STAGES
from .state import _n, _xy
from .target import target_point
from .hold import grasp_shift, grip_reading, held_obj, hold_status
from .contact import (contact_g, contact_point, decide_moving, in_window, place_stalled, push_cmd, pushing,
    short_press_failed, side_approach, stalled, start_tol)
from .route import UNDER_CLEAR, carry_floor, last_rise_block, position_floor, rise_blocked, route


def decide(spec, s, traj):
    """-> stage, waypoint (hand target), gripper action, extra facts dict; the waypoint routed over learned walls,
    and a carry kept above where the held object got caught earlier in the episode (carry_floor)."""
    stage, wp, g, x = decide_plan(spec, s, traj)
    if stage in ("carry", "place") and x.get("T") is not None and _xy(s.obj - x["T"]) > 0.04:
        fl = carry_floor(traj)
        if fl is not None:
            wp = np.array([s.hand[0], s.hand[1], fl]) if s.hand[2] < fl - 0.01 else \
                np.array([wp[0], wp[1], max(wp[2], fl)])
            x = dict(x, carry_floor=fl)
    if stage == "position" and x.get("P") is not None and _xy(wp - s.hand) > 0.04 and _n(wp - x["P"]) > 0.02:
        fl = position_floor(traj)                    # travelling (not moving in onto the contact point)
        if fl is not None and wp[2] < fl:
            wp = np.array([s.hand[0], s.hand[1], fl]) if s.hand[2] < fl - 0.01 else np.array([wp[0], wp[1], fl])
            x = dict(x, position_floor=fl)
    out = rise_blocked(traj)
    if out is not None and wp[2] > s.hand[2] + 0.03:
        wp = out                                         # under something: back out the way the hand came in
        x = dict(x, backed_out=True)
    else:
        # ... and keep backing out until clear of that place: rising again within UNDER_CLEAR of it hit the same
        # overhang every other step (plate-slide-back seed 11, -back-side seed 1: the random moves left the hand
        # under the cabinet; back out one step, straight up again, blocked again, for the rest of the episode)
        blk = last_rise_block(traj)
        if blk is not None and wp[2] > blk[0][2] + 0.03 and _xy(s.hand - blk[0]) < UNDER_CLEAR \
                and _xy(wp - blk[0]) < UNDER_CLEAR + 0.03:
            h, v = blk
            wp = np.array([s.hand[0] + 0.06 * v[0], s.hand[1] + 0.06 * v[1], min(s.hand[2], h[2])])
            x = dict(x, backed_out=True)
    wp2, w = route(spec, s, wp)
    if w is not None:
        x = dict(x, wall=w)
    cap = ((spec.K.get("carry") or {}).get("max_step_kept")) if stage in ("carry", "place") else None
    if cap and _n(wp2 - s.hand) > cap:
        # the carry floor / a wall raised the waypoint: still no step longer than the learned one that keeps hold
        # (basketball seed 73: a 0.27 step lifting over the floor flung the ball out of the hand)
        wp2 = s.hand + (wp2 - s.hand) * cap / _n(wp2 - s.hand)
    return stage, wp2, g, x



SETTLE = 0.005      # plan constant: an object moving more than this per step on its own is still rolling



DRAG_BACK = 0.02    # plan constant: how much further back the contact point goes each time the hand dragged the object



def drag_count(traj, T):
    """Seen in this episode (contact plan): positioning steps where the object moved more than 5 mm the same way as the
    hand (cosine > 0.8) and away from the target - the hand is on top of it, dragging it, two steps in a row (plate-slide-side seed 60:
    the hand landed on the plate's rim and pulled it 0.09 the wrong way in 9 steps). -> (number of such runs, whether
    the last step was one)."""
    n, run, last = 0, 0, False
    for a, b in zip(traj or [], (traj or [])[1:]):
        do, dh = b.state.obj - a.state.obj, b.state.hand - a.state.hand
        ok = (a.stage == "position" and _xy(do) > 0.005 and _xy(dh) > 0.005 and 0.03 < a.state.hand[2] - a.state.obj[2] < 0.07
              and np.dot(do[:2], dh[:2]) > 0.8 * _xy(do) * _xy(dh) and _n(b.state.obj - T) > _n(a.state.obj - T))
        run = run + 1 if ok else 0
        if run == 2:                      # two steps in a row (one step can be a nudge)
            n += 1
        last = run >= 2
    return n, last



def decide_plan(spec, s, traj):
    """-> stage, waypoint (hand target), gripper action, extra facts dict."""
    fam, K = spec.family, spec.K
    first = traj[0].state if traj else None
    T = target_point(spec, s, first, traj)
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
            if "z" in ((K.get("target") or {}).get("fixed_axes") or []):
                # learned: the object never leaves its support (z fixed) - hold it at the learned grasp height, not
                # wherever the hand drifted (plate-slide-back-side seed 15: hand 0.15 above the plate, dragging it)
                hz = mv[2] + K["grasp"]["best_target_dz"]
                s = replace(s, hand=np.array([s.hand[0], s.hand[1], hz]))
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
        if traj and len(traj) >= 3 and traj[-3].state.obj is not None:
            vel, v0 = s.obj - traj[-2].state.obj, traj[-2].state.obj - traj[-3].state.obj
            if _xy(vel) > 0.01 and _xy(v0) > 0.01 and abs(vel[2]) < 0.01 and np.dot(vel[:2], v0[:2]) > 0.7 * _xy(vel) * _xy(v0):
                # the object is sliding / rolling on its own: aim where it will be when the hand gets there (steps =
                # distance / the learned largest move per step, at most 5) (pick-place: a knocked puck rolled 0.04 a
                # step and the hand, aimed at where it was, never caught up)
                k = min(5.0, _xy(s.hand - o) / max(step_cap, 1e-3))
                o = o + np.array([vel[0], vel[1], 0.0]) * k
        sh = grasp_shift(spec, traj, T)
        if _n(sh) > 0:
            o = o + sh          # something above the object blocked the hand: grip the part sticking out toward the target
        if _xy(s.hand - o) < K["grasp"]["align_xy"] and g >= gk["closed_below"]:
            # go down open; close only once the hand is low enough (learned, as the task programs do)
            low = s.hand[2] - o[2] < K["grasp"]["close_max_start_dz"]
            if not low and traj and len(traj) >= 3 and traj[-2].stage == traj[-3].stage == "grasp" \
                    and traj[-3].state.hand[2] - s.hand[2] < 0.005 \
                    and s.hand[2] <= o[2] + max(K["grasp"]["hover_dz"], 0.05) + 0.02:     # not stopped by an overhang
                low = True     # the open hand stopped above the learned closing height (something under it): close there
            return "grasp", np.array([o[0], o[1], o[2] + K["grasp"]["best_target_dz"]]), \
                gk["close_value"] if low else gk["open_value"], dict(T=T, hold=hold)
        hover = o[2] + max(K["grasp"]["hover_dz"], 0.05)
        # learned (analyze_mw.learn_sweep): how high above the object an open hand passes sideways without moving it
        side = max(hover, o[2] + (K["grasp"].get("sweep_dz") or 0.0))
        if _xy(s.hand - o) > 0.04 and s.hand[2] < side + 0.5 * CLEAR:
            # a low hand moving sideways sweeps the object away: rise first, then move over it, then down
            return "approach", np.array([s.hand[0], s.hand[1], side + CLEAR]), gk["open_value"], dict(T=T, hold=hold)
        return "approach", np.array([o[0], o[1], hover if _xy(s.hand - o) < 0.04 else max(side, s.hand[2])]), \
            gk["open_value"], dict(T=T, hold=hold)
    if fam == "rotate":
        return decide_moving(spec, s, traj, T, contact_g(spec))
    # contact families and the tool once held: effector = hand or tool
    eff = s.tool if fam == "tool" else s.hand
    to_hand = s.hand - eff
    P, u = contact_point(spec, s, T, eff)
    nd, dragging = drag_count(traj, T)
    if nd:
        # the hand came down on the object, not behind it: aim the contact point further back
        P = P - u * min(DRAG_BACK * nd, 3 * DRAG_BACK)
        if dragging:
            return "position", np.array([eff[0], eff[1], P[2] + CLEAR]) + (s.hand - eff), \
                (gk["close_value"] if fam == "tool" else contact_g(spec)), dict(T=T, P=P)
    cg = gk["close_value"] if fam == "tool" else contact_g(spec)
    names = STAGES[fam]
    push_name = names[-1]
    near = _n(eff - P)
    if stalled(spec, traj, push_name, T):                       # not in contact: rise, then come down onto the point
        return "position", np.array([eff[0], eff[1], P[2] + CLEAR]) + to_hand, cg, dict(T=T, P=P)
    sg = K.get("strength") if fam in ("push", "tool") or short_press_failed(spec, traj, push_name, T) else None
    if sg and sg.get("best_cmd"):
        # push family with a learned push strength: push from anywhere within the learned contact tolerance; send the
        # hand the learned best distance past the contact point, or less when a smaller push covers what is left
        # start a push only from inside the learned height window; keep a push going that is moving the object
        # rolling off the push line (moved > SETTLE last step, more than 30 deg off it): a push started now adds to
        # that motion (soccer: the hand nudged the ball coming down beside it, then pushed it while it rolled
        # sideways - it went 45 deg off line and the hand chased it for the rest of the episode); wait until it settles
        vel = (s.obj - traj[-2].state.obj) if traj and len(traj) >= 2 else np.zeros(3)
        rolling = _xy(vel) > SETTLE and float(np.dot(vel[:2], u[:2])) < 0.87 * _xy(vel) * (_xy(u) + 1e-9)
        if not rolling and ((near < start_tol(spec, sg) and in_window(spec, s, eff, u))
                            or (pushing(spec, traj, T) and near < 0.08)):
            return push_name, P + u * push_cmd(sg, _n(T - s.obj)) + to_hand, cg, dict(T=T, P=P)
    elif near < 0.025 or (pushing(spec, traj, T) and near < 0.08):
        # aim at the contact point for where the object should be after one learned push step, so the hand stays
        # just behind the object instead of running past it
        # aim half the learned success radius short of the target: a press cannot be undone, and the object can run a
        # little past where the hand stops (handle-press seed 49: aimed exactly at the target, the handle ended 0.024
        # past it with a 0.02 radius); within two radii of it the whole remaining distance (button-press seed 5: aimed
        # 0.01 short with 0.021 to go, the hand stopped pressing before the button got there)
        d, r = _n(T - s.obj), (K["success"].get("radius") or 0.0)
        adv = min(d - 0.5 * r if d > 2 * r else d, K["contact"]["obj_step"])
        P_next = P + u * adv
        return push_name, P_next + to_hand, cg, dict(T=T, P=P)
    side = side_approach(spec, eff, P, traj)
    if side is not None:
        tgt = side
    elif _xy(eff - P) > 0.02:
        if eff[2] < P[2] + 0.5 * CLEAR:
            tgt = np.array([eff[0], eff[1], P[2] + CLEAR])            # rise first
        else:
            tgt = np.array([P[0], P[1], max(P[2] + CLEAR, eff[2])])     # move over the contact point
    else:
        tgt = P                                                         # go down onto it
    return "position", tgt + to_hand, cg, dict(T=T, P=P)



def infer_stage(spec, s, info):
    return decide(spec, s, None)[0]
