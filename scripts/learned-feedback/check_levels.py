"""
check_levels.py - check that a feedback program's levels are strict, without an LLM.

Follows the program's own suggested action (noise 0.02, 10% random gripper flips) on tuning seeds and, at every
step, renders all three levels and checks:
  * facts and direction contain no coordinate pair (a target or a point written as numbers)
  * facts contains no command words (Next:, set z, lower the, ...)
  * direction == facts + the 'Next:' line, action == direction + the 'Suggested next action' line
Prints one summary line; with --show <level>, one sample text per stage of that level.

    python check_levels.py --program feedback_mw.py --env_name llf-metaworld-drawer-open-v2 --seeds 31-50
"""
import argparse
import collections
import re

import numpy as np

import eval_feedback_oracle as E

COORD = re.compile(r"\(\s*-?\d\.\d+,\s*-?\d\.\d+|\[\s*-?\d\.\d+,\s*-?\d\.\d+")
IMPER = re.compile(r"\b(z about|sent to|lowered to|pushed down to|carried at|Keep it|Next:|close the gripper now|Aim|"
                   r"Lower the|Re-centre|set z|Test it|Keep the|Move sideways|Go down|Open it|Grasp it again)\b")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program", required=True)
    ap.add_argument("--env_name", required=True)
    ap.add_argument("--seeds", default="31-50")
    ap.add_argument("--show", default=None, choices=[None, "facts", "direction", "action"])
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    if lo <= 30:
        raise SystemExit("use tuning seeds (> 30); 1-30 are the evaluation seeds")
    prog = E.load(a.program)
    env = __import__("mw_env").make(a.env_name)
    rng = np.random.default_rng(0)
    bad, samples, n, succ = collections.Counter(), {}, 0, 0
    for seed in range(lo, hi + 1):
        obs, info = env.reset(seed=seed)
        spec = prog.make_spec(a.env_name, 30)
        st = prog.parse_state(obs["observation"], spec)
        traj = [prog.Record(state=st, info=info, stage=prog.infer_stage(spec, st, info))]
        for t in range(30):
            fbs = {L: prog.make_feedback(spec, st, info, traj, level=L) for L in ("facts", "direction", "action")}
            n += 1
            for L in ("facts", "direction"):
                if COORD.search(fbs[L]):
                    bad[L + " coordinates"] += 1
                    samples.setdefault("coord", fbs[L])
            if IMPER.search(fbs["facts"]):
                bad["facts command words"] += 1
                samples.setdefault("imper", fbs["facts"])
            fl, dl, al = (fbs[L].split("\n") for L in ("facts", "direction", "action"))
            if not fbs["facts"].startswith("Task complete"):
                if [x for x in dl if not x.startswith("Next:")] != fl:
                    bad["direction != facts + Next"] += 1
                if [x for x in al if not x.startswith("Suggested")] != dl:
                    bad["action != direction + Suggested"] += 1
                m = re.search(r"Stage \d+/\d+ - (\w+)", fbs["facts"])
                if m:
                    samples.setdefault(m.group(1), fbs[a.show] if a.show else "")
            act = E.suggested_action(fbs["action"])
            if act is None:
                break
            act = act.copy()
            act[:3] += rng.normal(0, 0.02, 3)
            if rng.random() < 0.1:
                act[3] = 1 - round(act[3])
            act = np.clip(act, -1, 1)
            obs, r, term, trunc, info = env.step(str([round(float(x), 3) for x in act]))
            st = prog.parse_state(obs["observation"], spec)
            traj.append(prog.Record(state=st, info=info, action=act, reward=r, stage=prog.infer_stage(spec, st, info)))
            if info.get("success"):
                succ += 1
                break
    print(f"{a.env_name}: {n} steps, noisy follower success {succ}/{hi - lo + 1}, problems: {dict(bad) or 'none'}")
    if a.show:
        for k, v in samples.items():
            print(f"  [{k}] " + v.replace("\n", " || "))
    elif bad:
        for k in ("coord", "imper"):
            if k in samples:
                print(f"  [{k}] " + samples[k].replace("\n", " || "))


if __name__ == "__main__":
    main()
