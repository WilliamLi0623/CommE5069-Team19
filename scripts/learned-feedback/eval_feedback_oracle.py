"""
eval_feedback_oracle.py - test a feedback program WITHOUT an LLM.

A perfect follower executes the program's "Suggested next action" every step. If that does not solve the
task, the feedback is wrong, and no LLM will be able to use it either. Also runs the env's scripted expert
(the target behind LLF-Bench's own 'fp' feedback) as a reference, and optionally a noisy follower
(Gaussian noise on the target, random gripper flips) to check the feedback recovers from mistakes.

    python eval_feedback_oracle.py --program feedback_hand_insert_v3.py --seeds 1-50 [--noise 0.02] [--verbose 3]
"""
import argparse
import importlib.util
import json
import pathlib
import re
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import llfbench as gym  # noqa: E402


def load(path):
    spec = importlib.util.spec_from_file_location(pathlib.Path(path).stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def suggested_action(fb):
    m = re.search(r"Suggested next action:\s*\[([^\]]*)\]", fb)
    if not m:
        return None
    return np.array([float(x) for x in m.group(1).split(",")], dtype=float)


def run(env, prog, env_name, seed, max_steps, policy, noise, rng, verbose):
    obs, info = env.reset(seed=seed)
    spec = prog.make_spec(env_name, max_steps) if prog else None
    if prog:
        st = prog.parse_state(obs["observation"], spec)
        traj = [prog.Record(state=st, info=info, stage=prog.infer_stage(spec, st, info))]
        fb = prog.make_feedback(spec, st, info, traj, level="action")
    for t in range(1, max_steps + 1):
        if policy == "expert":
            a = env.unwrapped.expert_action.copy() if hasattr(env.unwrapped, "expert_action") else None
            if a is None:  # walk wrappers
                e = env
                while not hasattr(e, "expert_action"):
                    e = e.env
                a = e.expert_action.copy()
        else:
            a = suggested_action(fb)
            if a is None:
                raise RuntimeError(f"No suggested action in feedback:\n{fb}")
        if noise > 0:
            a[:3] += rng.normal(0, noise, 3)
            if rng.random() < 0.1:
                a[3] = 1 - round(a[3])
        a = np.clip(a, -1, 1)
        obs, r, term, trunc, info = env.step(str([round(float(x), 3) for x in a]))
        if prog:
            st = prog.parse_state(obs["observation"], spec)
            traj.append(prog.Record(state=st, info=info, action=a, reward=r,
                                    stage=prog.infer_stage(spec, st, info)))
            fb = prog.make_feedback(spec, st, info, traj, level="action")
        if verbose:
            o = json.loads(obs["observation"]) if isinstance(obs["observation"], str) else obs["observation"]
            objk = "obj_pos" if "obj_pos" in o else next(k for k in o if k not in ("hand_pos", "gripper", "gripper_distance_apart"))
            print(f"  t={t:2d} a={np.round(a, 3).tolist()} hand={o['hand_pos']} grip={o.get('gripper', o.get('gripper_distance_apart'))} "
                  f"{objk}={o[objk]} grasp={info.get('grasp_success')} succ={info.get('success')}")
            if prog:
                print("     FB:", fb.replace("\n", " || "))
        if info.get("success"):
            return True, t
        if term or trunc:
            break
    return False, max_steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program", default=None, help="feedback program; omit to run only the expert")
    ap.add_argument("--env_name", default="llf-metaworld-hand-insert-v2")
    ap.add_argument("--seeds", default="1-30")
    ap.add_argument("--max_steps", type=int, default=30)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--verbose", type=int, default=0, help="print traces for the first N seeds")
    ap.add_argument("--no_expert", action="store_true", help="skip the expert reference run")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    env = __import__("mw_env").make(a.env_name)
    prog = load(a.program) if a.program else None
    rng = np.random.default_rng(0)
    policies = ([] if a.no_expert and prog else ["expert"]) + (["program"] if prog else [])
    for pol in policies:
        res = []
        for k, s in enumerate(seeds):
            v = k < a.verbose and pol == "program"
            if v:
                print(f"--- {pol} seed {s}")
            res.append(run(env, prog if pol == "program" else None, a.env_name, s, a.max_steps,
                           pol, a.noise if pol == "program" else 0.0, rng, v))
        ok = [r for r in res if r[0]]
        fails = [s for s, r in zip(seeds, res) if not r[0]]
        print(f"{pol:8s}: success {len(ok)}/{len(res)}  mean steps(success) "
              f"{np.mean([r[1] for r in ok]) if ok else float('nan'):.1f}  failed seeds: {fails[:15]}")
    env.close()


if __name__ == "__main__":
    main()
