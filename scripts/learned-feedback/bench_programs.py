"""
bench_programs.py - every feedback program on every task it covers, WITHOUT an LLM (tuning seeds 31-100). Gate before
any LLM experiment (clean + perturbed): the program must know the environment, so it should succeed almost always:
  clean      follow the program's suggested action exactly                                   (gate >= 99/100)
  perturbed  first 4 steps are random moves within 0.12 of the object with a random gripper value (an LLM-like
             start the program would never choose, e.g. a hand stuck in front of a handle), then follow. Gated on
             the episodes where those moves left the object within 0.05 of its start and within 0.02 of its
             start height - not dropped more than 0.02 (>= 90% of them; 95% until 2026-12-09); episodes
             where the object was knocked away are reported as 'knocked k/n' (some cannot be solved at all)
  noise      Gaussian 0.02 on every move + 10% gripper flips, as eval_feedback_oracle --noise: reported, not gated
             (0.02 per axis is about the whole grasp tolerance, so it measures precision, not mechanics)
    python bench_programs.py                    # all
    python bench_programs.py push door-open     # some
    python bench_programs.py --trace push clean 40 57   # one line per step for these seeds (stage, hand, object)
    BENCH_SEEDS=101-130 python bench_programs.py <tasks>   # other seeds (clean gate scales: 99% of them)
Writes mw_results/bench.txt (all tasks only).
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

# the task-specific programs (hand-insert v5, assembly v3, pick-place v1) are kept as a record only; every task now
# uses the generic program (user decision 2026-12-07)
PROGS = {"hand-insert": "feedback_mw.py", "assembly": "feedback_mw.py", "reach": "feedback_mw.py", "pick-place": "feedback_mw.py",
         "push": "feedback_mw.py", "button-press-topdown": "feedback_mw.py", "drawer-open": "feedback_mw.py",
         "door-open": "feedback_mw.py", "peg-insert-side": "feedback_mw.py", "stick-push": "feedback_mw.py"}
# held-out tasks (never tuned on; 12-07): benched with `python bench_programs.py <task> ...`, not in the default list
HELD_OUT = ["reach-wall", "basketball", "push-back", "button-press", "drawer-close", "door-close", "disassemble", "stick-pull"]
PROGS.update({t: "feedback_mw.py" for t in HELD_OUT})
DEFAULT = [t for t in PROGS if t not in HELD_OUT]
GATE = {"clean": 99, "perturbed": 0.90, "noise": 90}   # perturbed 0.95 -> 0.90 (user, 2026-12-09)


SEEDS = range(1, 101)   # program-development seeds (LLM evaluation uses seeds > 100)
if os.environ.get("BENCH_SEEDS"):   # e.g. BENCH_SEEDS=101-130: check only, never tune on seeds > 100
    _a, _b = os.environ["BENCH_SEEDS"].split("-")
    SEEDS = range(int(_a), int(_b) + 1)


def run(job, seeds=SEEDS, trace=False):
    import warnings
    warnings.filterwarnings("ignore")
    import eval_feedback_oracle as E
    task, mode = job
    prog = E.load(os.environ.get("BENCH_PROGRAM") or PROGS.get(task, "feedback_mw.py"))   # BENCH_PROGRAM: try a variant
    env = f"llf-metaworld-{task.replace('-v1', '')}-v2"
    e = __import__("mw_env").make(env)
    ok, steps, fails, knocked = 0, [], [], [0, 0]
    errors = []
    for seed in seeds:
      rng = np.random.default_rng(seed)           # per seed, so one seed can be replayed with --trace
      try:
        obs, info = __import__("mw_env").reset(e, seed)          # clears physics state left by the previous episode
        sp = prog.make_spec(env, 30)
        st = prog.parse_state(obs["observation"], sp)
        traj = [prog.Record(state=st, info=info, stage=prog.infer_stage(sp, st, info))]
        kn = True   # perturbed: solved by the random moves before step 3 counts as disturbed, not as the program's
        for t in range(30):
            fb = prog.make_feedback(sp, st, info, traj, level="action")
            a = E.suggested_action(fb).copy()
            if mode == "perturbed" and t < 4:
                o = np.asarray(getattr(st, "obj"), dtype=float)
                a = np.array([*(o + rng.uniform(-0.12, 0.12, 3) * [1, 1, 0.5] + [0, 0, 0.04]), rng.choice([-1.0, 1.0])])
            if mode == "noise":
                a[:3] += rng.normal(0, 0.02, 3)
                if rng.random() < 0.1:
                    a[3] = 1 - round(a[3])
            a = np.clip(a, -1, 1)
            obs, r, _, _, info = e.step(str([round(float(x), 3) for x in a]))
            if mode == "perturbed" and t == 3:
                o3, o0 = np.asarray(prog.parse_state(obs["observation"], sp).obj), np.asarray(traj[0].state.obj)
                # knocked: moved > 0.05, or fell / was tipped off its support (height changed > 0.02; hand-insert
                # seeds 41, 99: the puck fell from its start spot to where the open hand cannot reach it)
                kn = np.linalg.norm(o3 - o0) > 0.05 or o3[2] < o0[2] - 0.02
            st = prog.parse_state(obs["observation"], sp)
            traj.append(prog.Record(state=st, info=info, action=a, reward=r, stage=prog.infer_stage(sp, st, info)))
            if trace:
                h, o = np.asarray(st.hand), np.asarray(st.obj)
                print(f"  {seed} t{t:2d} {traj[-2].stage:10s} a={np.round(a, 3).tolist()} hand={np.round(h, 3).tolist()} "
                      f"obj={np.round(o, 3).tolist()} grip={getattr(st, 'gripper', None)} "
                      f"{fb.splitlines()[0][:60]}")
            if info.get("success"):
                break
        if trace:
            print(f"  {seed} -> {'success' if info.get('success') else 'FAIL'}")
        if mode == "perturbed" and kn:
            knocked[0] += bool(info.get("success"))
            knocked[1] += 1                      # knocked failures are not listed in 'fails'

        elif info.get("success"):
            ok += 1
            steps.append(t + 1)
        else:
            fails.append(seed)
      except Exception as ex:                      # a program error is a failure, reported with the seed
        fails.append(seed)
        errors.append(f"{task} {mode} seed {seed}: {type(ex).__name__}: {ex}")
    for x in errors[:3]:
        print("ERROR", x, flush=True)
    return task, mode, (ok, knocked) if mode == "perturbed" else ok, float(np.mean(steps)) if steps else None, fails


def main():
    if sys.argv[1:2] == ["--trace"]:
        task, mode, *seeds = sys.argv[2:]
        run((task, mode), [int(x) for x in seeds], trace=True)
        return
    tasks = sys.argv[1:] or DEFAULT
    jobs = [(t, m) for t in tasks for m in GATE]
    with ProcessPoolExecutor(4) as ex:
        res = {(t, m): (ok, st, f) for t, m, ok, st, f in ex.map(run, jobs)}
    lines = [f"{'task':22s} {'program':28s} " + "  ".join(f"{m:>15s}" for m in ("clean", "perturbed (undisturbed; knocked)", "noise")) + "  gate"]
    for t in tasks:
        cells, passed = [], True
        for m in GATE:
            ok, st, _ = res[(t, m)]
            if m == "perturbed":
                (ok, kn), n = ok, len(SEEDS) - ok[1][1]
                passed &= ok >= GATE[m] * n
                cells.append(f"{ok:2d}/{n} ({st or 0:4.1f}) knocked {kn[0]}/{kn[1]}")
                continue
            passed &= m != "clean" or ok >= GATE[m] / 100 * len(SEEDS)
            cells.append(f"{ok:2d}/{len(SEEDS)} ({st:4.1f})" if st else f"{ok:2d}/{len(SEEDS)} (  - )")
        lines.append(f"{t:22s} {PROGS.get(t, 'feedback_mw.py'):28s} " + "  ".join(f"{c:>15s}" for c in cells) + ("  pass" if passed else "  FAIL"))
    lines.append("failed seeds (clean / perturbed undisturbed / noise): " + "; ".join(
        f"{t}: {res[(t, 'clean')][2]} / {res[(t, 'perturbed')][2]} / {len(res[(t, 'noise')][2])} seeds" for t in tasks))
    print("\n".join(lines))
    if not sys.argv[1:]:
        open("mw_results/bench.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
