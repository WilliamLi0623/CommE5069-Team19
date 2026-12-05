"""
eval_env_feedback_recovery.py - does LLF-Bench's own feedback guide an agent back after it deviates?

Compares two perfect followers after the SAME deviation:
  env : executes the target in the env's 'fp' feedback ("Consider going to [...]") = MW scripted expert target
  v2  : executes "Suggested next action" from feedback_hand_insert_v3.py
Deviations: Gaussian noise + gripper flips every step, or one scripted mistake, then exact following.
Also measures how often the env's hp/hn text ("getting closer" / "moving away") is correct.

    python eval_env_feedback_recovery.py --seeds 1-50
"""
import argparse
import importlib.util
import json
import re
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import llfbench as gym  # noqa: E402
from llfbench.envs.metaworld.wrapper import MetaworldWrapper  # noqa: E402

ENV = "llf-metaworld-hand-insert-v2"


def load(path):
    s = importlib.util.spec_from_file_location("fb", path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def mw(env):
    e = env
    while not isinstance(e, MetaworldWrapper):
        e = e.env
    return e


def obs_d(o):
    return json.loads(o["observation"])


def vec(s):
    return np.array([float(x) for x in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", s)])


# ---- deviations: f(t, state_dict, suggested_action, rng) -> action actually executed
def dev_none(t, d, a, rng):
    return a


def dev_noise(sigma):
    def f(t, d, a, rng):
        a = a.copy()
        a[:3] += rng.normal(0, sigma, 3)
        if rng.random() < 0.1:
            a[3] = 1.0 if a[3] < 0.5 else 0.0
        return a
    return f


def dev_close_early(t, d, a, rng):      # closes the gripper at step 1 (hovering), then follows
    return np.array([*vec(d["hand_pos"]), 1.0]) if t == 1 else a


def dev_release_once(t, d, a, rng):     # opens (sends 0) for one step while carrying
    return np.array([*a[:3], 0.0]) if t == 3 else a


def dev_lift(t, d, a, rng):             # lifts the held puck high for one step
    return np.array([*vec(d["hand_pos"])[:2], 0.25, 1.0]) if t == 3 else a


def dev_offset(t, d, a, rng):           # moves 4 cm sideways once after grasping
    h = vec(d["hand_pos"])
    return np.array([h[0] + 0.04, h[1], h[2], 1.0]) if t == 3 else a


DEVS = {"none": dev_none, "noise0.02": dev_noise(0.02), "noise0.04": dev_noise(0.04),
        "close_early": dev_close_early, "release_once": dev_release_once, "lift": dev_lift,
        "offset_4cm": dev_offset}


def run(env, follower, prog, seed, dev, rng, max_steps=30, stats=None):
    o, info = env.reset(seed=seed)
    w = mw(env)
    if prog:
        spec = prog.make_spec(ENV, max_steps)
        st = prog.parse_state(o["observation"], spec)
        traj = [prog.Record(state=st, info=info, stage=prog.infer_stage(spec, st, info))]
        fb = prog.make_feedback(spec, st, info, traj)
    for t in range(1, max_steps + 1):
        d = obs_d(o)
        if follower == "env":
            sugg = w.expert_action.copy()          # exactly what fp prints (before rounding)
        else:
            sugg = np.array([float(x) for x in re.search(r"Suggested next action:\s*\[([^\]]*)\]", fb)
                             .group(1).split(",")])
        a = np.clip(dev(t, d, sugg, rng), -1, 1)
        h_before = vec(d["hand_pos"])
        o, r, term, trunc, info = env.step(str([round(float(x), 3) for x in a]))
        if stats is not None and follower == "env":
            # was the hp/hn verdict right?  Ground truth: did the step reduce obj_to_target, or (before the
            # puck moves) bring the hand closer to the puck?  Compare with the env's text.
            text = str(o["feedback"])
            said_closer = any(k in text.lower() for k in ("closer", "good", "right direction", "progress"))
            said_away = any(k in text.lower() for k in ("away", "wrong", "not the right", "further"))
            stats["n"] += 1
            stats["closer"] += said_closer
            stats["away"] += said_away
            stats["followed_but_away"] += said_away and dev is dev_none
        if prog:
            st = prog.parse_state(o["observation"], spec)
            traj.append(prog.Record(state=st, info=info, action=a, reward=r, stage=prog.infer_stage(spec, st, info)))
            fb = prog.make_feedback(spec, st, info, traj)
        if info.get("success"):
            return True, t
        if term or trunc:
            break
    return False, max_steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1-50")
    ap.add_argument("--program", default="feedback_hand_insert_v3.py")
    ap.add_argument("--env_name", default="llf-metaworld-hand-insert-v2")
    a = ap.parse_args()
    globals()["ENV"] = a.env_name
    lo, hi = (int(x) for x in a.seeds.split("-"))
    seeds = range(lo, hi + 1)
    env = gym.envs.env_wrappers.TextWrapper(gym.make(ENV, visual=False))
    prog = load(a.program)
    print(f"{'deviation':14s} {'env fp follower':>22s} {'program follower':>22s}")
    for name, dev in DEVS.items():
        row = []
        for follower in ("env", "v2"):
            rng = np.random.default_rng(0)
            res = [run(env, follower, prog if follower == "v2" else None, s, dev, rng) for s in seeds]
            ok = [r for r in res if r[0]]
            row.append(f"{len(ok)}/{len(res)} ({np.mean([r[1] for r in ok]) if ok else float('nan'):.1f} st)")
        print(f"{name:14s} {row[0]:>22s} {row[1]:>22s}")
    env.close()


if __name__ == "__main__":
    main()
