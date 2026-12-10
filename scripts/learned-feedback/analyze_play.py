"""
analyze_play.py - learn env dynamics for hand-insert from logged play. Uses NO expert policy and NO env feedback.

Inputs : play_data/<env>/*.jsonl (collect_play.py) and, optionally, LLM run folders written by
         agent_meta.py / optimize_meta.py (…/<env>/run_*/steps.jsonl): only observation, action, reward
         and info are read from them, never the 'feedback' fields.
Output : knowledge/<env>.json  (every learned quantity carries its sample count)
         knowledge/<env>_report.txt (human-readable)

Learned (all from transitions s --a--> s'):
  controller    how often the hand reaches the commanded absolute target
  floor         how low the hand can go: on the table vs near the goal (the hole), as a radius around goal xy
  gripper       reading after each gripper action value, from closed / from open
  held_model    P(puck follows a pull/lift move | hand-puck dz, dxy, gripper closed?)  - pushes excluded
  grasp         P(held after a closing action | gripper open before?, target z relative to puck)
  carry         P(puck still held and following | carry target z)
  insert        P(success next step | puck-goal xy distance, held?, target z)
  success       success radius from info['obj_to_target']
  info          what the info keys actually track (e.g. grasp_success vs holding)

    python analyze_play.py [--runs runs_v2 runs_follow_action ...]
"""
import argparse
import collections
import glob
import json
import pathlib
import re

import numpy as np

ENV = "llf-metaworld-hand-insert-v2"
_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?")

DZ_EDGES = [-0.03, 0.0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.12]
DXY_EDGES = [0.0, 0.01, 0.02, 0.03, 0.045, 0.07]
G_VALUES = [-1.0, -0.5, 0.0, 0.5, 1.0]


# ---------------------------------------------------------------- loading
def state_from_text(text):
    """Find hand_pos / gripper / obj_pos / goal_pos in any (possibly escaped, nested) JSON text."""
    out = {}
    for k, key in (("hand", "hand_pos"), ("gripper", "gripper"), ("obj", "obj_pos"), ("goal", "goal_pos")):
        m = re.search(key + r'\\*"\s*:\s*\\*"?(\[[^\]]*\]|[-\d.eE+]+)', text)
        if not m:
            return None
        v = [float(x) for x in _NUM.findall(m.group(1))]
        out[k] = v[0] if k == "gripper" else v
    return out


def load_play(path):
    eps = collections.defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        eps[r["episode"]].append(dict(t=r["t"], state=r["state"], action=r["action"], reward=r["reward"],
                                      info=r["info"]))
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
            info = {k: float(v) for k, v in (r.get("info") or {}).items()
                    if isinstance(v, (int, float, bool))}
            steps.append(dict(t=r["t"], state=st, action=act, reward=r.get("reward"), info=info))
        if steps:
            eps[f"llm:{f}"] = steps
    return eps


def transitions(eps):
    T = []
    for e, rs in eps.items():
        rs = sorted(rs, key=lambda r: r["t"])
        first = len(T)
        for a, b in zip(rs, rs[1:]):
            if b["action"] is None or len(b["action"]) < 4:
                continue
            s, s2 = a["state"], b["state"]
            T.append(dict(ep=e, h=np.array(s["hand"]), o=np.array(s["obj"]), g=s["gripper"],
                          goal=np.array(s["goal"]), h2=np.array(s2["hand"]), o2=np.array(s2["obj"]),
                          g2=s2["gripper"], a=np.array(b["action"], dtype=float), info=b["info"],
                          r=b["reward"]))
        for i in range(first, len(T)):
            T[i]["next"] = T[i + 1:min(i + 4, len(T))]
    return T


def grip_test(t):
    """Ground-truth label for 'the puck is held after t': the first later move (<=3 steps) that keeps the gripper
    closing and pulls/lifts the hand >1.5 cm: did the puck move with it?  None if no such move."""
    for u in t["next"]:
        if u["a"][3] < 0.4:
            return None
        if is_pull(u):                     # pushes are uninformative: a push moves an unheld puck too
            return follows(u)
    return None


# ---------------------------------------------------------------- helpers
def nxy(v):
    return float(np.linalg.norm(np.asarray(v)[:2]))


def bin_of(x, edges):
    for i in range(len(edges) - 1):
        if edges[i] <= x < edges[i + 1]:
            return i
    return None


def rate_table(rows, key_fn, ok_fn):
    """rows -> {key: [n, n_ok]}"""
    tab = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        k = key_fn(r)
        if k is None:
            continue
        tab[k][0] += 1
        tab[k][1] += int(bool(ok_fn(r)))
    return tab


def tab_json(tab, min_n=1):
    return {str(k): {"n": v[0], "rate": round(v[1] / v[0], 3)} for k, v in sorted(tab.items()) if v[0] >= min_n}


def wilson_lb(k, n, z=1.0):
    """Lower confidence bound of a success rate: picks well-supported options over lucky small bins."""
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / d


def best_bin(tab, keep, min_n=10):
    """Key with the highest Wilson lower bound among keys passing keep(key)."""
    c = [(wilson_lb(v[1], v[0]), k) for k, v in tab.items() if keep(k) and v[0] >= min_n]
    return max(c)[1] if c else None


def follows(t):
    dh, do = t["h2"] - t["h"], t["o2"] - t["o"]
    return np.linalg.norm(dh) > 0.015 and np.linalg.norm(do - dh) < 0.35 * np.linalg.norm(dh)


def is_pull(t):
    """A move a push cannot explain: hand moves away from the puck side in xy, or upward."""
    dh = t["h2"] - t["h"]
    return np.linalg.norm(dh) > 0.015 and (np.dot(dh[:2], (t["o"] - t["h"])[:2]) <= 0 or dh[2] > 0.01)


# ---------------------------------------------------------------- analysis
def analyze(T):
    K, rep = {}, []

    # 1. controller
    err = np.array([np.linalg.norm(t["h2"] - t["a"][:3]) for t in T])
    K["controller"] = dict(n=len(T), reach_rate=round(float(np.mean(err < 0.01)), 3),
                           note="actions are absolute hand targets if reach_rate is high")
    DIST = [0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.2, 0.3, 1.0]
    free = [t for t in T if t["a"][2] > 0.12]          # targets well above the table: nothing blocks them
    dtab = rate_table(free, lambda t: bin_of(np.linalg.norm(t["a"][:3] - t["h"]), DIST),
                      lambda t: np.linalg.norm(t["h2"] - t["a"][:3]) < 0.01)
    max_step = None
    for i in range(len(DIST) - 1):
        v = dtab.get(i)
        if v and v[0] >= 20 and v[1] / v[0] >= 0.5:
            max_step = DIST[i + 1]
    moved = [np.linalg.norm(t["h2"] - t["h"]) for t in free]
    K["controller"].update(dist_edges=DIST, reach_by_dist=tab_json(dtab), max_step=max_step,
                           max_move_per_step=round(float(np.percentile(moved, 95)), 3))
    rep.append(f"controller: targets are ABSOLUTE; a target up to {max_step} away is reached in one step >=50% of "
               f"the time; the hand moves at most ~{K['controller']['max_move_per_step']} per step, so farther "
               f"targets take several steps (n={len(free)})")

    # 2. floor: target well below where the hand stopped, xy reached
    blk = [t for t in T if t["a"][2] < t["h2"][2] - 0.02 and nxy(t["a"][:3] - t["h2"]) < 0.015]
    d_goal = np.array([nxy(t["h2"] - t["goal"]) for t in blk])
    z = np.array([t["h2"][2] for t in blk])
    far = z[d_goal > 0.08]
    table_z = float(np.median(far)) if len(far) else None
    low = d_goal[z < (table_z - 0.02)] if table_z else np.array([])
    hole_r = float(np.percentile(low, 95)) if len(low) >= 5 else None
    hole_floor = float(np.median(z[z < table_z - 0.02])) if table_z and np.any(z < table_z - 0.02) else None
    K["floor"] = dict(n=len(blk), table_z=table_z, hole_radius_xy=hole_r, hole_floor_z=hole_floor,
                      n_hole=int(len(low)))
    rep.append(f"floor: pressing down, the hand stops at z={table_z:.3f} on the table (n={len(far)}); within "
               f"{hole_r:.3f} of goal xy it goes down to z={hole_floor:.3f} (n={len(low)}): the goal is a hole")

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
                        closed_level=round(closed_level, 3),
                        closed_below=round((open_level + closed_level) / 2, 3))
    rep.append(f"gripper: reading ~{open_level:.2f} open, ~{closed_level:.2f} closed. From closed, action "
               + ", ".join(f"{g:+g} -> {gt[str(g)]['from_closed']['median_after']:.2f}" for g in G_VALUES
                           if 'from_closed' in gt[str(g)])
               + f". Best open value {open_v:+g}, close value {close_v:+g}.")
    cb = K["gripper"]["closed_below"]

    # 4. held model: P(puck follows | geometry, gripper closed) on pull/lift moves only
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
    rep.append("held: puck follows a pull/lift move most reliably at " + "; ".join(
        f"{'closed' if k[0] else 'open'}, dz {DZ_EDGES[k[1]]:.2f}-{DZ_EDGES[k[1] + 1]:.2f}, dxy<{DXY_EDGES[k[2] + 1]:.3f}"
        f" ({r:.0%}, n={n})" for r, n, k in best))

    def p_held(h, o, g):
        k = hkey(dict(h=h, o=o, g2=g))
        if k is None:
            return 0.0
        v = htab.get(k)
        return v[1] / v[0] if v and v[0] >= 5 else 0.0

    held_thr = 0.5
    for t in T:
        t["held0"] = p_held(t["h"], t["o"], t["g"]) >= held_thr
        t["held1"] = p_held(t["h2"], t["o2"], t["g2"]) >= held_thr

    # 5. grasp: closing attempts from a not-held state with the hand near the puck
    TZ = [-0.1, -0.02, 0.0, 0.02, 0.04, 0.06, 0.1, 0.2]
    att = [t for t in T if not t["held0"] and t["a"][3] >= 0.4 and nxy(t["h"] - t["o"]) < 0.05
           and nxy(t["a"][:3] - t["o"]) < 0.03]
    for t in att:
        t["grip_ok"] = grip_test(t)
    att = [t for t in att if t["grip_ok"] is not None]
    gtab = rate_table(att, lambda t: (int(t["g"] > 0.8),
                                      bin_of(t["a"][2] - t["o"][2], TZ)), lambda t: t["grip_ok"])
    gtab = {k: v for k, v in gtab.items() if k[1] is not None}
    pre = {o: [sum(v[0] for k, v in gtab.items() if k[0] == o), sum(v[1] for k, v in gtab.items() if k[0] == o)]
           for o in (0, 1)}
    kb = best_bin(gtab, lambda k: k[0] == 1)
    best_tz = round((TZ[kb[1]] + TZ[kb[1] + 1]) / 2, 3) if kb else None
    hov = [t["h"][2] - t["o"][2] for t in att if t["grip_ok"] and t["g"] > 0.8]
    ali = [nxy(t["h"] - t["o"]) for t in att if t["grip_ok"] and t["g"] > 0.8]
    rd_ok = [t["g2"] for t in att if t["grip_ok"]]
    rd_bad = [t["g2"] for t in att if not t["grip_ok"]]
    K["grasp"] = dict(target_dz_edges=TZ, n=len(att),
                      table={f"{o},{i}": dict(n=v[0], rate=round(v[1] / v[0], 3)) for (o, i), v in gtab.items()},
                      rate_if_open_before=round(pre[1][1] / max(pre[1][0], 1), 3), n_open_before=pre[1][0],
                      rate_if_closed_before=round(pre[0][1] / max(pre[0][0], 1), 3), n_closed_before=pre[0][0],
                      best_target_dz=best_tz,
                      hover_dz=round(float(np.median(hov)), 3) if len(hov) >= 10 else None,
                      reading_after_hold=[round(float(x), 3) for x in np.percentile(rd_ok, [10, 50, 90])] if rd_ok else None,
                      reading_after_miss=[round(float(x), 3) for x in np.percentile(rd_bad, [10, 50, 90])] if rd_bad else None,
                      dz_after_hold=[round(float(x), 3) for x in np.percentile(
                          [t["h2"][2] - t["o2"][2] for t in att if t["grip_ok"]], [5, 50, 95])] if rd_ok else None,
                      align_xy=round(float(np.percentile(ali, 80)), 3) if len(ali) >= 10 else None)
    rep.append(f"grasp: closing near the puck gives a hold {K['grasp']['rate_if_open_before']:.0%} of the time if "
               f"the gripper was open before (n={pre[1][0]}) vs {K['grasp']['rate_if_closed_before']:.0%} if it was "
               f"already closed (n={pre[0][0]}) - judged by whether the puck follows the next move. Best target: "
               f"puck z {best_tz:+.2f}; hand within {K['grasp']['align_xy']} of the puck in xy; gripper reading "
               f"after a hold {K['grasp']['reading_after_hold']} vs after a miss {K['grasp']['reading_after_miss']}.")

    # 6. carry: held puck, sideways move commanded
    CZ = [0.0, 0.06, 0.09, 0.11, 0.13, 0.16, 0.2, 0.3]
    car = [t for t in T if t["held0"] and nxy(t["a"][:3] - t["h"]) > 0.03]
    ctab = rate_table(car, lambda t: (int(t["a"][3] >= 0.4), bin_of(t["a"][2], CZ)),
                      lambda t: follows(t) and t["held1"])
    ctab = {k: v for k, v in ctab.items() if k[1] is not None}
    kb = best_bin(ctab, lambda k: k[0] == 1)
    best_cz = round((CZ[kb[1]] + CZ[kb[1] + 1]) / 2, 3) if kb else None
    gk = {g: [sum(v[0] for k, v in ctab.items() if k[0] == g), sum(v[1] for k, v in ctab.items() if k[0] == g)]
          for g in (0, 1)}
    dist_ok = [nxy(t["a"][:3] - t["h"]) for t in car if t["a"][3] >= 0.4 and follows(t) and t["held1"]]
    K["carry"] = dict(z_edges=CZ, n=len(car),
                      table={f"{g},{i}": dict(n=v[0], rate=round(v[1] / v[0], 3)) for (g, i), v in ctab.items()},
                      best_carry_z=best_cz,
                      rate_closing=round(gk[1][1] / max(gk[1][0], 1), 3), n_closing=gk[1][0],
                      rate_not_closing=round(gk[0][1] / max(gk[0][0], 1), 3), n_not_closing=gk[0][0],
                      max_step_kept=round(float(np.percentile(dist_ok, 90)), 3) if dist_ok else None)
    rep.append(f"carry: a held puck keeps following {K['carry']['rate_closing']:.0%} of moves if the gripper "
               f"action stays closing (n={gk[1][0]}) vs {K['carry']['rate_not_closing']:.0%} if not "
               f"(n={gk[0][0]}). Best carry target z ~{best_cz}.")

    # 7. insert: puck near goal xy, outcome = success next step
    XY = [0.0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08]
    # pressing down with the hand over the puck, puck near the goal (held or merely pushed)
    ins = [t for t in T if nxy(t["o"] - t["goal"]) < 0.08 and table_z and t["a"][2] < table_z - 0.03
           and nxy(t["h"] - t["o"]) < 0.03 and nxy(t["a"][:3] - t["h"]) < 0.04]
    itab = rate_table(ins, lambda t: (int(t["g"] < cb), bin_of(nxy(t["o"] - t["goal"]), XY)),
                      lambda t: t["info"].get("success", 0) > 0.5)
    itab = {k: v for k, v in itab.items() if k[1] is not None}
    tol = None
    for i in range(len(XY) - 1):     # largest xy bin whose success rate (either gripper state) is >= 50 %
        n = sum(itab.get((c, i), [0, 0])[0] for c in (0, 1))
        k = sum(itab.get((c, i), [0, 0])[1] for c in (0, 1))
        if n >= 5 and k / n >= 0.5:
            tol = XY[i + 1]
    tz_ok = [t["a"][2] for t in ins if t["info"].get("success", 0) > 0.5]
    K["insert"] = dict(xy_edges=XY, n=len(ins), xy_tol=tol,
                       table={f"{h},{i}": dict(n=v[0], rate=round(v[1] / v[0], 3)) for (h, i), v in itab.items()},
                       target_z=round(float(np.median(tz_ok)), 3) if tz_ok else None)
    rep.append(f"insert: with the hand over the puck, pressing down (target below the table) succeeds >=50% of the "
               f"time when the puck is within {tol} of the goal in xy (n={len(ins)}); median successful target z "
               f"{K['insert']['target_z']}.")

    # 8. success + info semantics
    o2t_s = [t["info"]["obj_to_target"] for t in T if t["info"].get("success", 0) > 0.5 and "obj_to_target" in t["info"]]
    o2t_f = [t["info"]["obj_to_target"] for t in T if t["info"].get("success", 1) < 0.5 and "obj_to_target" in t["info"]]
    radius = round((max(o2t_s) + min(o2t_f)) / 2, 4) if o2t_s and o2t_f else None
    held = [t for t in T if t["held1"]]
    gs = np.mean([t["info"].get("grasp_success", 0) > 0.5 for t in held]) if held else None
    gs_any = [t for t in T if t["info"].get("grasp_success", 0) > 0.5]
    lifted = np.mean([t["o2"][2] > 0.09 for t in gs_any]) if gs_any else None
    o2t_match = np.mean([abs(t["info"]["obj_to_target"] - np.linalg.norm(t["o2"] - t["goal"])) < 0.01
                         for t in T if "obj_to_target" in t["info"]])
    near = [(t["info"].get("near_object", 0) > 0.5, np.linalg.norm(t["h2"] - t["o2"])) for t in T]
    near_d = [d for f, d in near if f]
    K["success"] = dict(radius=radius, n=len(o2t_s))
    K["info"] = dict(grasp_success_when_held=round(float(gs), 3) if gs is not None else None,
                     puck_lifted_when_grasp_success=round(float(lifted), 3) if lifted is not None else None,
                     obj_to_target_equals_obs_distance=round(float(o2t_match), 3),
                     near_object_max_hand_dist=round(float(np.percentile(near_d, 95)), 3) if near_d else None)
    rep.append(f"success: info success <=> obj_to_target < {radius} (n={len(o2t_s)}).")
    verdict = "it is NOT a reliable holding signal" if gs is not None and gs < 0.6 else "it tracks holding"
    rep.append(f"info: grasp_success is 1 in only {gs:.0%} of held states ({verdict}); when it is 1 the puck is "
               f"lifted (z>0.09) {lifted:.0%} of the time. obj_to_target equals |obj_pos-goal_pos| in "
               f"{o2t_match:.0%} of steps.")
    # how often the object was held in the gripper at the success steps (a fact the instruction states)
    succ = [t for t in T if t["info"].get("success", 0) > 0.5]
    K["success_held"] = dict(n=len(succ), rate=round(float(np.mean([t["held1"] for t in succ])), 3) if succ else None)
    rep.append(f"success_held: the object was held in the gripper at {K['success_held']['rate']} of success steps (n={len(succ)})")
    return K, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--play", nargs="*", default=None, help="play jsonl files (default: play_data/<env>/*.jsonl)")
    ap.add_argument("--runs", nargs="*", default=[], help="LLM run roots to include (feedback fields ignored)")
    ap.add_argument("--out", default="knowledge")
    a = ap.parse_args()
    eps = {}
    for p in (a.play if a.play is not None else glob.glob(f"play_data/{ENV}/*.jsonl")):
        eps.update(load_play(p))
    for r in a.runs:
        eps.update(load_llm_runs(r))
    T = transitions(eps)
    K, rep = analyze(T)
    K["env"] = ENV
    K["n_episodes"] = len(eps)
    K["n_transitions"] = len(T)
    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    json.dump(K, open(out / f"{ENV}.json", "w"), indent=1)
    text = f"{ENV}: {len(eps)} episodes, {len(T)} transitions\n" + "\n".join("- " + r for r in rep)
    open(out / f"{ENV}_report.txt", "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
