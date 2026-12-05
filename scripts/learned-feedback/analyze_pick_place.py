"""
analyze_pick_place.py - learn env dynamics for pick-place from logged play. Uses NO expert policy and NO env feedback.

Task knowledge assumed (the only prior): hand_pos = hand, gripper_distance_apart = gripper reading, puck_pos = the
puck, goal_pos = where the puck must go; action = [x, y, z, g], g in [-1, 1]; the job is to get the puck to goal_pos.
Everything else is learned here.

The generic parts (controller, floor, gripper, held model, grasp, carry, placement offset, info keys) are the same
analysis as analyze_assembly.py and are reused from it. Added here:
  success   the success radius from info['obj_to_target'] (and whether that distance is 3-D or sideways only),
            whether the puck was held at success, and how high goal_pos is above the table
  table     the hand's lowest z when pressing down (the table)

Inputs : play_data/<env>/*.jsonl (collect_play.py --env_name llf-metaworld-pick-place-v2)
Output : knowledge/<env>.json and knowledge/<env>_report.txt

    python analyze_pick_place.py
"""
import argparse
import glob
import json
import pathlib

import numpy as np

import analyze_assembly as AA
from analyze_play import transitions

ENV = "llf-metaworld-pick-place-v2"


def analyze(T, eps):
    K, rep = AA.analyze(T, eps)
    # analyze_assembly's report sentences name the wrench and the peg; here they are the puck and the goal
    rep = [r.replace("wrench point", "puck").replace("wrench_pos", "puck_pos").replace("peg_pos", "goal_pos")
           .replace("wrench", "puck").replace("peg", "goal") for r in rep]
    rep = [r for r in rep if not r.startswith("place:")]

    # success: radius from obj_to_target, 3-D vs sideways, held at success, goal height
    o2t = [(t["info"]["obj_to_target"], t["info"].get("success", 0) > 0.5, t) for t in T if "obj_to_target" in t["info"]]
    s_d = [d for d, s, _ in o2t if s]
    f_d = [d for d, s, _ in o2t if not s]
    radius = round((max(s_d) + min(d for d in f_d if d > max(s_d) - 1e-9)) / 2, 4) if s_d and f_d else None
    m3 = np.mean([abs(d - np.linalg.norm(t["o2"] - t["goal"])) < 0.01 for d, _, t in o2t]) if o2t else None
    mxy = np.mean([abs(d - AA.nxy(t["o2"] - t["goal"])) < 0.01 for d, _, t in o2t]) if o2t else None
    succ = [t for _, s, t in o2t if s]
    held_at = np.mean([t["held1"] for t in succ]) if succ else None
    rest_z = K["object"]["rest_z"]
    goal_h = [t["goal"][2] - rest_z for t in T]
    lifted_at = np.mean([t["o2"][2] > rest_z + 0.02 for t in succ]) if succ else None
    K["success"] = dict(radius=radius, n=len(succ), distance_is_3d=round(float(m3), 3) if m3 is not None else None,
                        distance_is_xy=round(float(mxy), 3) if mxy is not None else None,
                        held_rate=round(float(held_at), 3) if held_at is not None else None,
                        lifted_rate=round(float(lifted_at), 3) if lifted_at is not None else None,
                        goal_height_above_rest=AA.pct(goal_h, [5, 50, 95]))
    pc = lambda v: "?" if v is None else f"{v:.0%}"
    rep.append(f"success: info success <=> obj_to_target < {radius} (n={len(succ)}); obj_to_target equals the 3-D "
               f"puck-goal distance in {pc(m3)} of steps (sideways only: {pc(mxy)}). At success the puck was held "
               f"{pc(held_at)} and lifted off the table {pc(lifted_at)} of the time. goal_pos is "
               f"{K['success']['goal_height_above_rest']} above the puck's resting height (5/50/95%).")
    # where the hand ends up relative to the puck while holding it (used to state the held geometry)
    rep.append(f"held geometry: hand z - puck z while held {K['held_model'].get('held_dz')}; "
               f"gripper reading while held {K['held_model'].get('reading_when_held')}.")
    return K, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--play", nargs="*", default=None)
    ap.add_argument("--out", default="knowledge")
    a = ap.parse_args()
    eps = {}
    for p in (a.play if a.play is not None else glob.glob(f"play_data/{ENV}/*.jsonl")):
        eps.update(AA.load_play(p))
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
