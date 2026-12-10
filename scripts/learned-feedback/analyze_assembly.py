"""
analyze_assembly.py - learn env dynamics for assembly from logged play. Uses NO expert policy and NO env feedback.

Task knowledge assumed (the only prior): hand_pos = hand, gripper = gripper reading, wrench_pos = a point on the
wrench, peg_pos = the peg; action = [x, y, z, g], g in [-1, 1]; the job is to put the wrench onto the peg.
Everything else is learned here, including WHERE the wrench must be relative to the peg (wrench_pos is not the
part that goes over the peg; the offset is found from info['success'] and info['in_place_reward']).

Inputs : play_data/<env>/*.jsonl (collect_play.py --env_name llf-metaworld-assembly-v2) and optionally LLM run
         folders (only observation, action, reward, info are read; never the feedback fields).
Output : knowledge/<env>.json and knowledge/<env>_report.txt

    python analyze_assembly.py [--runs runs_asm_v1 ...]
"""
import argparse
import glob
import json
import pathlib
import re

import numpy as np

from analyze_play import (bin_of, best_bin, follows, grip_test, is_pull, nxy, rate_table, tab_json,
                          transitions)

ENV = "llf-metaworld-assembly-v2"
_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?")
KEYS = (("hand", "hand_pos"), ("gripper", "gripper"), ("obj", "wrench_pos"), ("goal", "peg_pos"))
DZ_EDGES = [-0.03, 0.0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.12]
DXY_EDGES = [0.0, 0.01, 0.02, 0.03, 0.045, 0.07]
G_VALUES = [-1.0, -0.5, 0.0, 0.5, 1.0]


# ---------------------------------------------------------------- loading
def state_from_text(text):
    out = {}
    for k, key in KEYS:
        m = re.search(key + r'\\*"\s*:\s*\\*"?(\[[^\]]*\]|[-\d.eE+]+)', text)
        if not m:
            return None
        v = [float(x) for x in _NUM.findall(m.group(1))]
        out[k] = v[0] if k == "gripper" else v
    return out


def load_play(path):
    eps = {}
    for line in open(path):
        r = json.loads(line)
        eps.setdefault(r["episode"], []).append(dict(t=r["t"], state=r["state"], action=r["action"],
                                                     reward=r["reward"], info=r["info"]))
    return eps


def load_llm_runs(root):
    eps = {}
    for f in glob.glob(str(pathlib.Path(root) / "**" / "steps.jsonl"), recursive=True):
        if ENV not in f:
            continue
        steps = []
        for line in open(f):
            r = json.loads(line)
            st = state_from_text(str(r.get("observation")))
            if st is None:
                continue
            act = r.get("action")
            if isinstance(act, str):
                act = [float(x) for x in _NUM.findall(act)][:4]
            info = {k: float(v) for k, v in (r.get("info") or {}).items() if isinstance(v, (int, float, bool))}
            steps.append(dict(t=r["t"], state=st, action=act, reward=r.get("reward"), info=info))
        if steps:
            eps[f"llm:{f}"] = steps
    return eps


def pct(v, q):
    return [round(float(x), 3) for x in np.percentile(v, q)] if len(v) else None


# ---------------------------------------------------------------- analysis
def analyze(T, eps):
    K, rep = {}, []

    # 0. resting height of the wrench point (t=0 states)
    rest = [rs[0]["state"]["obj"][2] for rs in eps.values() if rs and rs[0]["t"] == 0]
    rest_z = float(np.median(rest)) if rest else float(np.percentile([t["o"][2] for t in T], 20))
    K["object"] = dict(rest_z=round(rest_z, 3), n=len(rest))

    # 1. controller
    DIST = [0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.2, 0.3, 1.0]
    free = [t for t in T if t["a"][2] > 0.15]
    dtab = rate_table(free, lambda t: bin_of(np.linalg.norm(t["a"][:3] - t["h"]), DIST),
                      lambda t: np.linalg.norm(t["h2"] - t["a"][:3]) < 0.01)
    max_step = None
    for i in range(len(DIST) - 1):
        v = dtab.get(i)
        if v and v[0] >= 20 and v[1] / v[0] >= 0.5:
            max_step = DIST[i + 1]
    moved = [np.linalg.norm(t["h2"] - t["h"]) for t in free]
    K["controller"] = dict(n=len(free), dist_edges=DIST, reach_by_dist=tab_json(dtab), max_step=max_step,
                           max_move_per_step=round(float(np.percentile(moved, 95)), 3))
    rep.append(f"controller: targets are absolute; a target up to {max_step} away is reached in one step >=50% of "
               f"the time; the hand moves at most ~{K['controller']['max_move_per_step']} per step (n={len(free)})")

    # 2. lowest hand height (pressing down with xy reached)
    blk = [t for t in T if t["a"][2] < t["h2"][2] - 0.02 and nxy(t["a"][:3] - t["h2"]) < 0.015]
    # open gripper, away from the wrench: nothing but the hand's own limit / the table stops it
    blk_o = [t for t in blk if t["g2"] > 0.9 and nxy(t["h2"] - t["o2"]) > 0.05]
    hand_min = float(np.median([t["h2"][2] for t in blk_o])) if len(blk_o) >= 10 else None
    blk_c = [t for t in blk if t["g2"] < 0.5 and nxy(t["h2"] - t["o2"]) < 0.02]
    on_obj = float(np.median([t["h2"][2] - t["o2"][2] for t in blk_c])) if len(blk_c) >= 10 else None
    K["floor"] = dict(n=len(blk_o), hand_min_z=round(hand_min, 3) if hand_min else None,
                      closed_on_wrench_dz=round(on_obj, 3) if on_obj else None, n_closed_on_wrench=len(blk_c))
    rep.append(f"floor: the open hand cannot go below z~{hand_min} (n={len(blk_o)}); a CLOSED hand pressing on the "
               f"wrench point stops {on_obj} above it (n={len(blk_c)})")

    # 3. gripper response
    gt = {}
    for gv in G_VALUES:
        row = {}
        for nm, cond in (("from_closed", lambda x: x < 0.5), ("from_open", lambda x: x > 0.9)):
            v = [t["g2"] for t in T if abs(t["a"][3] - gv) < 0.13 and cond(t["g"])]
            if v:
                row[nm] = dict(n=len(v), median_after=round(float(np.median(v)), 3),
                               p_open_after=round(float(np.mean(np.array(v) > 0.9)), 3))
        gt[str(gv)] = row
    open_v = max(G_VALUES, key=lambda g: gt[str(g)].get("from_closed", {}).get("p_open_after", -1))
    close_v = min(G_VALUES, key=lambda g: gt[str(g)].get("from_open", {}).get("median_after", 9))
    open_level = float(np.median([t["g2"] for t in T if t["a"][3] <= -0.9 and t["g"] > 0.9]))
    closed_level = float(np.median([t["g2"] for t in T if t["a"][3] >= 0.9 and t["g"] < 0.5]))
    K["gripper"] = dict(table=gt, open_value=open_v, close_value=close_v, open_level=round(open_level, 3),
                        closed_level=round(closed_level, 3), closed_below=round((open_level + closed_level) / 2, 3))
    rep.append(f"gripper: reading ~{open_level:.2f} open, ~{closed_level:.2f} closed. From closed, action "
               + ", ".join(f"{g:+g} -> {gt[str(g)]['from_closed']['median_after']:.2f}" for g in G_VALUES
                           if 'from_closed' in gt[str(g)])
               + f". Best open value {open_v:+g}, close value {close_v:+g}.")
    cb = K["gripper"]["closed_below"]

    # 4. held model on pull/lift moves
    pulls = [t for t in T if is_pull(t)]

    def hkey(t):
        i = bin_of(t["h"][2] - t["o"][2], DZ_EDGES)
        j = bin_of(nxy(t["h"] - t["o"]), DXY_EDGES)
        return None if i is None or j is None else (int(t["g2"] < cb), i, j)
    htab = rate_table(pulls, hkey, follows)
    K["held_model"] = dict(dz_edges=DZ_EDGES, dxy_edges=DXY_EDGES, n=len(pulls),
                           table={f"{c},{i},{j}": dict(n=v[0], rate=round(v[1] / v[0], 3))
                                  for (c, i, j), v in htab.items()})
    best = sorted(((v[1] / v[0], v[0], k) for k, v in htab.items() if v[0] >= 15), reverse=True)[:3]
    rep.append("held: the wrench follows a pull/lift move most reliably at " + "; ".join(
        f"{'closed' if k[0] else 'open'}, hand-wrench dz {DZ_EDGES[k[1]]:.2f}-{DZ_EDGES[k[1] + 1]:.2f}, "
        f"dxy<{DXY_EDGES[k[2] + 1]:.3f} ({r:.0%}, n={n})" for r, n, k in best))

    def p_held(h, o, g):
        k = hkey(dict(h=h, o=o, g2=g))
        v = htab.get(k) if k else None
        return v[1] / v[0] if v and v[0] >= 5 else 0.0
    # held = learned prior OR evidence in the same episode (the previous step was a closed-gripper follow)
    for i, t in enumerate(T):
        t["held1"] = p_held(t["h2"], t["o2"], t["g2"]) >= 0.5 or (t["g2"] < cb and is_pull(t) and follows(t))
        prev = T[i - 1] if i > 0 and T[i - 1]["ep"] == t["ep"] else None
        t["held0"] = p_held(t["h"], t["o"], t["g"]) >= 0.5 or bool(prev and prev["held1"] and t["g"] < cb)
    held_dz = [t["h2"][2] - t["o2"][2] for t in T if t["held1"] and t["o2"][2] > rest_z + 0.02]
    K["held_model"]["held_dz"] = pct(held_dz, [10, 50, 90])
    held_rd = [t["g2"] for t in T if t["held1"]]
    K["held_model"]["reading_when_held"] = pct(held_rd, [10, 50, 90])

    # 5. grasp
    TZ = [-0.1, -0.02, 0.0, 0.02, 0.04, 0.06, 0.1, 0.2]
    att = [t for t in T if not t["held0"] and t["a"][3] >= 0.4 and nxy(t["h"] - t["o"]) < 0.05
           and nxy(t["a"][:3] - t["o"]) < 0.03]
    for t in att:
        t["grip_ok"] = grip_test(t)
    att = [t for t in att if t["grip_ok"] is not None]
    gtab = {k: v for k, v in rate_table(att, lambda t: (int(t["g"] > 0.8), bin_of(t["a"][2] - t["o"][2], TZ)),
                                        lambda t: t["grip_ok"]).items() if k[1] is not None}
    pre = {o: [sum(v[0] for k, v in gtab.items() if k[0] == o), sum(v[1] for k, v in gtab.items() if k[0] == o)]
           for o in (0, 1)}
    kb = best_bin(gtab, lambda k: k[0] == 1) or best_bin(gtab, lambda k: k[0] == 1, min_n=4) \
        or best_bin(gtab, lambda k: True)
    best_tz = round((TZ[kb[1]] + TZ[kb[1] + 1]) / 2, 3) if kb else None
    # where the hand already is when the gripper closes (hand z - wrench z before the step)
    SZ = [-0.02, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1, 0.2]
    stab = {k: v for k, v in rate_table(att, lambda t: (int(t["g"] > 0.8), bin_of(t["h"][2] - t["o"][2], SZ)),
                                        lambda t: t["grip_ok"]).items() if k[1] is not None}
    ks = best_bin(stab, lambda k: k[0] == 1, min_n=4) or best_bin(stab, lambda k: True, min_n=4)
    best_rate = stab[ks][1] / stab[ks][0] if ks else 0
    close_max_dz = None
    if ks:   # highest start height whose rate is still >= 75% of the best rate (contiguous from the best bin up)
        close_max_dz = SZ[ks[1] + 1]
        for i in range(ks[1] + 1, len(SZ) - 1):
            v = stab.get((ks[0], i))
            if v and v[0] >= 4 and v[1] / v[0] >= 0.75 * best_rate:
                close_max_dz = SZ[i + 1]
            else:
                break
    ok_open = [t for t in att if t["grip_ok"] and t["g"] > 0.8]
    K["grasp"] = dict(target_dz_edges=TZ, n=len(att),
                      table={f"{o},{i}": dict(n=v[0], rate=round(v[1] / v[0], 3)) for (o, i), v in gtab.items()},
                      rate_if_open_before=round(pre[1][1] / max(pre[1][0], 1), 3), n_open_before=pre[1][0],
                      rate_if_closed_before=round(pre[0][1] / max(pre[0][0], 1), 3), n_closed_before=pre[0][0],
                      best_target_dz=best_tz, start_dz_edges=SZ, close_max_start_dz=close_max_dz,
                      table_by_start_dz={f"{o},{i}": dict(n=v[0], rate=round(v[1] / v[0], 3))
                                         for (o, i), v in stab.items()},
                      hover_dz=round(float(np.median([t["h"][2] - t["o"][2] for t in ok_open])), 3)
                      if len(ok_open) >= 10 else None,
                      align_xy=round(float(np.percentile([nxy(t["h"] - t["o"]) for t in ok_open], 80)), 3)
                      if len(ok_open) >= 10 else None,
                      reading_after_hold=pct([t["g2"] for t in att if t["grip_ok"]], [10, 50, 90]),
                      reading_after_miss=pct([t["g2"] for t in att if not t["grip_ok"]], [10, 50, 90]))
    rep.append(f"grasp: closing near the wrench point holds it {K['grasp']['rate_if_open_before']:.0%} of the time "
               f"if the gripper was open before (n={pre[1][0]}) vs {K['grasp']['rate_if_closed_before']:.0%} if "
               f"already closed (n={pre[0][0]}). Close only once the hand is < {close_max_dz} above the wrench point. "
               f"Best target z: wrench z {best_tz}; hand within "
               f"{K['grasp']['align_xy']} in xy. Gripper reading after a hold {K['grasp']['reading_after_hold']} vs "
               f"after a miss {K['grasp']['reading_after_miss']}.")

    # 6. carry: held, sideways move commanded
    CZ = [0.0, 0.06, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.5]
    car = [t for t in T if t["held0"] and nxy(t["a"][:3] - t["h"]) > 0.03]
    ctab = {k: v for k, v in rate_table(car, lambda t: (int(t["a"][3] >= 0.4), bin_of(t["a"][2], CZ)),
                                        lambda t: follows(t) and t["held1"]).items() if k[1] is not None}
    # lowest carry height whose keep-rate is within 3 points of the best (higher costs steps when lowering)
    ok_bins = [(v[1] / v[0], i) for (g, i), v in ctab.items() if g == 1 and v[0] >= 30]
    best_rate = max(r for r, _ in ok_bins) if ok_bins else None
    kb = (1, min(i for r, i in ok_bins if r >= best_rate - 0.03)) if ok_bins else None
    best_cz = round((CZ[kb[1]] + CZ[kb[1] + 1]) / 2, 3) if kb else None
    gk = {g: [sum(v[0] for k, v in ctab.items() if k[0] == g), sum(v[1] for k, v in ctab.items() if k[0] == g)]
          for g in (0, 1)}
    dist_ok = [nxy(t["a"][:3] - t["h"]) for t in car if t["a"][3] >= 0.4 and follows(t) and t["held1"]]
    K["carry"] = dict(z_edges=CZ, n=len(car), best_carry_z=best_cz,
                      table={f"{g},{i}": dict(n=v[0], rate=round(v[1] / v[0], 3)) for (g, i), v in ctab.items()},
                      rate_closing=round(gk[1][1] / max(gk[1][0], 1), 3), n_closing=gk[1][0],
                      rate_not_closing=round(gk[0][1] / max(gk[0][0], 1), 3), n_not_closing=gk[0][0],
                      max_step_kept=round(float(np.percentile(dist_ok, 90)), 3) if dist_ok else None)
    rep.append(f"carry: a held wrench keeps following {K['carry']['rate_closing']:.0%} of moves with the gripper "
               f"closing (n={gk[1][0]}) vs {K['carry']['rate_not_closing']:.0%} otherwise (n={gk[0][0]}). Best "
               f"carry target z ~{best_cz}.")

    # 7. placement: where must wrench_pos be relative to peg_pos?
    succ = [t for t in T if t["info"].get("success", 0) > 0.5]
    off_s = np.array([(t["o2"] - t["goal"])[:2] for t in succ]) if succ else np.zeros((0, 2))
    # (a) from in_place_reward: offset cell where the reward peaks (lifted wrench only)
    lifted = [t for t in T if t["o2"][2] > rest_z + 0.01 and "in_place_reward" in t["info"]]
    best_cell, cells = None, []
    if lifted:
        rel = np.array([(t["o2"] - t["goal"])[:2] for t in lifted])
        ipr = np.array([t["info"]["in_place_reward"] for t in lifted])
        for x in np.arange(-0.25, 0.2501, 0.01):
            for y in np.arange(-0.25, 0.2501, 0.01):
                m = np.linalg.norm(rel - [x, y], axis=1) < 0.015
                if m.sum() >= 8:
                    cells.append((float(np.percentile(ipr[m], 90)), int(m.sum()), round(x, 2), round(y, 2)))
        if cells:
            best_cell = max(cells)
    # (b) from successes
    if len(succ) >= 5:
        c = np.median(off_s, axis=0)
        r = float(np.percentile(np.linalg.norm(off_s - c, axis=1), 95))
        source = "success"
    elif best_cell:
        c, r, source = np.array(best_cell[2:]), None, "in_place_reward"
    else:
        c, r, source = None, None, None
    dz_s = [t["o2"][2] - t["goal"][2] for t in succ]
    hz_s = [t["h2"][2] for t in succ]
    # lowering outcome near the offset: success by wrench z - peg z
    ZB = [-0.1, -0.06, -0.04, -0.02, 0.0, 0.02, 0.05, 0.1, 0.3]
    near = [t for t in T if c is not None and np.linalg.norm((t["o2"] - t["goal"])[:2] - c) < 0.02]
    ztab = rate_table(near, lambda t: bin_of(t["o2"][2] - t["goal"][2], ZB), lambda t: t["info"].get("success", 0) > 0.5)
    first_succ_z = []
    for t in succ:
        if True:
            first_succ_z.append(t["a"][2])
    K["place"] = dict(source=source, offset_xy=[round(float(x), 3) for x in c] if c is not None else None,
                      radius=round(r, 3) if r else None, n_success=len(succ),
                      in_place_peak=dict(offset_xy=list(best_cell[2:]), p90=round(best_cell[0], 3),
                                         n=best_cell[1]) if best_cell else None,
                      success_obj_dz=pct(dz_s, [5, 50, 95]), success_hand_z=pct(hz_s, [5, 50, 95]),
                      success_target_z=pct(first_succ_z, [5, 50, 95]),
                      z_edges=ZB, success_by_obj_dz=tab_json(ztab))
    if c is not None:
        rep.append(f"place: success happens when wrench_pos - peg_pos (x, y) ~ ({c[0]:+.3f}, {c[1]:+.3f}) "
                   f"[from {source}; n_success={len(succ)}; radius {K['place']['radius']}] and the wrench point is "
                   f"{K['place']['success_obj_dz']} relative to peg z (5/50/95%). Hand z at success "
                   f"{K['place']['success_hand_z']}. in_place_reward peaks at offset "
                   f"{K['place']['in_place_peak']['offset_xy'] if best_cell else None}.")

    # 8. info semantics
    info_keys = sorted({k for t in T for k in t["info"]})
    sem = {}
    for k in info_keys:
        v = np.array([t["info"].get(k, np.nan) for t in T], dtype=float)
        v = v[~np.isnan(v)]
        sem[k] = dict(n=len(v), constant=bool(len(v) and np.ptp(v) < 1e-9), mean=round(float(np.mean(v)), 3))
    if "obj_to_target" in sem:
        m = np.mean([abs(t["info"]["obj_to_target"] - np.linalg.norm(t["o2"] - t["goal"])) < 0.01
                     for t in T if "obj_to_target" in t["info"]])
        sem["obj_to_target"]["equals_obs_distance"] = round(float(m), 3)
    held = [t for t in T if t["held1"]]
    if held and "grasp_success" in sem:
        sem["grasp_success"]["rate_when_held"] = round(float(np.mean([t["info"].get("grasp_success", 0) > 0.5
                                                                      for t in held])), 3)
        sem["grasp_success"]["rate_when_not_held"] = round(float(np.mean(
            [t["info"].get("grasp_success", 0) > 0.5 for t in T if not t["held1"]])), 3)
    if "near_object" in sem:
        d = np.array([np.linalg.norm(t["h2"] - t["o2"]) for t in T])
        v = np.array([t["info"].get("near_object", 0) for t in T])
        sem["near_object"]["corr_with_hand_obj_dist"] = round(float(np.corrcoef(d, v)[0, 1]), 3)
    if "in_place_reward" in sem and c is not None:
        d = np.array([np.linalg.norm((t["o2"] - t["goal"])[:2] - c) for t in T])
        v = np.array([t["info"].get("in_place_reward", 0) for t in T])
        sem["in_place_reward"]["corr_with_dist_to_place"] = round(float(np.corrcoef(d, v)[0, 1]), 3)
    K["info"] = sem
    notes = []
    for k, s in sem.items():
        if s["constant"]:
            notes.append(f"{k} is constant ({s['mean']}) - useless")
    if "grasp_success" in sem and "rate_when_held" in sem["grasp_success"]:
        notes.append(f"grasp_success is 1 in {sem['grasp_success']['rate_when_held']:.0%} of held states and "
                     f"{sem['grasp_success']['rate_when_not_held']:.0%} of others")
    if "near_object" in sem:
        notes.append(f"near_object correlates {sem['near_object']['corr_with_hand_obj_dist']:+.2f} with hand-wrench "
                     f"distance (near 0 = it is not a proximity signal)")
    if "in_place_reward" in sem and "corr_with_dist_to_place" in sem["in_place_reward"]:
        notes.append(f"in_place_reward correlates {sem['in_place_reward']['corr_with_dist_to_place']:+.2f} with the "
                     f"distance to the learned placement point")
    rep.append("info: " + "; ".join(notes))
    # how often the object was held in the gripper at the success steps (a fact the instruction states)
    succ = [t for t in T if t["info"].get("success", 0) > 0.5]
    K["success_held"] = dict(n=len(succ), rate=round(float(np.mean([t["held1"] for t in succ])), 3) if succ else None)
    rep.append(f"success_held: the object was held in the gripper at {K['success_held']['rate']} of success steps (n={len(succ)})")
    return K, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--play", nargs="*", default=None)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--out", default="knowledge")
    a = ap.parse_args()
    eps = {}
    for p in (a.play if a.play is not None else glob.glob(f"play_data/{ENV}/*.jsonl")):
        eps.update(load_play(p))
    for r in a.runs:
        eps.update(load_llm_runs(r))
    T = transitions(eps)
    K, rep = analyze(T, eps)
    K.update(env=ENV, n_episodes=len(eps), n_transitions=len(T))
    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    json.dump(K, open(out / f"{ENV}.json", "w"), indent=1)
    text = f"{ENV}: {len(eps)} episodes, {len(T)} transitions\n" + "\n".join("- " + r for r in rep)
    open(out / f"{ENV}_report.txt", "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
