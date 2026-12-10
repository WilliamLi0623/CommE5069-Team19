"""
check_frozen.py - does a code / knowledge change alter the feedback a task's LLM runs were given?

For each task it plays the program's own suggested actions (no noise) on fixed seeds and records the feedback text
at all three levels (facts, direction, action) step by step. `--save` writes it to mw_results/frozen/<task>.txt;
without it the current text is compared with the saved one and the first difference is printed.
Unchanged text = earlier LLM results on that task still describe the current program.

  python check_frozen.py --save reach pick-place ...     # snapshot (when a task's LLM runs start)
  python check_frozen.py                                 # compare every saved task
"""
import argparse
import difflib
import pathlib
import sys

import numpy as np

import mw_env
from eval_feedback_oracle import load, suggested_action

OUT = pathlib.Path("mw_results/frozen")
SEEDS = [31, 47, 63, 79, 95]


def trace(prog, task, steps=30):
    env_name = f"llf-metaworld-{task}-v2"
    env = mw_env.make(env_name)
    lines = []
    for seed in SEEDS:
        obs, info = env.reset(seed=seed)
        spec = prog.make_spec(env_name, steps)
        st = prog.parse_state(obs["observation"], spec)
        traj = [prog.Record(state=st, info=info, stage=prog.infer_stage(spec, st, info))]
        lines.append(f"=== seed {seed}")
        for t in range(steps):
            fbs = {lv: prog.make_feedback(spec, st, info, [r for r in traj], level=lv)
                   for lv in ("facts", "direction", "action")}
            for lv, fb in fbs.items():
                lines.append(f"--- t={t} {lv}\n{fb}")
            if info.get("success"):
                break
            a = np.clip(suggested_action(fbs["action"]), -1, 1)
            obs, r, term, trunc, info = env.step(str([round(float(x), 3) for x in a]))
            st = prog.parse_state(obs["observation"], spec)
            traj.append(prog.Record(state=st, info=info, action=a, reward=r, stage=prog.infer_stage(spec, st, info)))
            if term or trunc:
                break
    env.close()
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--program", default="feedback_mw.py")
    ap.add_argument("tasks", nargs="*")
    a = ap.parse_args()
    prog = load(a.program)
    tasks = a.tasks or sorted(p.stem for p in OUT.glob("*.txt"))
    OUT.mkdir(parents=True, exist_ok=True)
    changed = 0
    for task in tasks:
        cur = trace(prog, task)
        p = OUT / f"{task}.txt"
        if a.save:
            p.write_text(cur)
            print(f"{task:22s} saved ({cur.count('=== seed')} seeds, {len(cur.splitlines())} lines)")
            continue
        old = p.read_text()
        if old == cur:
            print(f"{task:22s} unchanged")
            continue
        changed += 1
        diff = list(difflib.unified_diff(old.splitlines(), cur.splitlines(), lineterm="", n=1))
        print(f"{task:22s} CHANGED ({sum(1 for d in diff if d[:1] in '+-')} lines)")
        print("\n".join(diff[:12]))
    sys.exit(1 if changed else 0)


if __name__ == "__main__":
    main()
