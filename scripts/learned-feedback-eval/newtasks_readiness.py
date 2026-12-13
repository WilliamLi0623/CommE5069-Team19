"""newtasks_readiness.py - blocking readiness check of results/learned-feedback-eval/gen2/EXTENSION-NEWTASKS.md.

Runs on the cluster, in the working directory that holds bench_programs.py, check_levels.py, eval_feedback_oracle.py,
mw_env.py, mw_tasks.py, knowledge_mw/ and the two program files. It needs no GPU and no LLM.

    python newtasks_readiness.py [--programs feedback_mw.py,feedback_mw_gen1.py] [--tasks a,b,c] [--workers 4]

For every program and every bed task, on the 20 bed seeds:
  * bench_programs.run((task, "clean"), BED_SEEDS): the planner follows its own suggested action; the number of
    solved seeds is counted, and every exception that run() catches (it prints "ERROR ..." and counts a failure) is
    counted as an exception;
  * the same follow, step by step, rendering the facts, direction and action texts at every step and checking the
    invariants of check_levels.py (no coordinate pair in facts and direction, no command word in facts,
    direction = facts + Next, action = direction + Suggested next action). The patterns COORD and IMPER and the
    module eval_feedback_oracle are those of check_levels.py, imported from it; if check_levels does not offer them
    (or --cli is given), check_levels.py is called per seed as a command line instead (its follower then adds the
    noise of check_levels: 0.02 per axis and 10% gripper flips).
A task is removed from the bed for all arms if, under either program, any exception or invariant break occurs, or the
planner solves fewer than --min-solved (18) of the 20 seeds. The planner is shared by the two programs, so the solved
counts should agree; a difference is printed.
Exit code 1 if an error occurred that this script cannot classify (import failure, missing file, pool failure).
"""
import argparse
import collections
import contextlib
import io
import os
import re
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor

from newtasks_bed import BED_SEEDS, BED_TASKS

PROGRAMS = ["feedback_mw.py", "feedback_mw_gen1.py"]
MIN_SOLVED = 18


def solve(program, task, seeds):
    """(solved, failed seeds, exception lines) from bench_programs.run, clean mode, for the given program file."""
    os.environ["BENCH_PROGRAM"] = program
    import bench_programs as B
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _, _, ok, _, fails = B.run((task, "clean"), list(seeds))
    errors = [x for x in buf.getvalue().splitlines() if x.startswith("ERROR")]
    return ok, fails, errors


def check_in_process(program, task, seeds):
    """Follow the planner without noise and check the invariants at every step. Returns (solved, steps, breaks, errors)."""
    import warnings
    warnings.filterwarnings("ignore")
    import check_levels as C
    import numpy as np
    E, mw_env = C.E, __import__("mw_env")
    prog = E.load(program)
    env_name = f"llf-metaworld-{task}-v2"
    env = mw_env.make(env_name)
    breaks, errors, steps, solved = collections.Counter(), [], 0, 0
    for seed in seeds:
        try:
            obs, info = mw_env.reset(env, seed)
            spec = prog.make_spec(env_name, 30)
            st = prog.parse_state(obs["observation"], spec)
            traj = [prog.Record(state=st, info=info, stage=prog.infer_stage(spec, st, info))]
            for _ in range(30):
                fbs = {L: prog.make_feedback(spec, st, info, traj, level=L) for L in ("facts", "direction", "action")}
                steps += 1
                for L in ("facts", "direction"):
                    if C.COORD.search(fbs[L]):
                        breaks[L + " coordinates"] += 1
                if C.IMPER.search(fbs["facts"]):
                    breaks["facts command words"] += 1
                fl, dl, al = (fbs[L].split("\n") for L in ("facts", "direction", "action"))
                if not fbs["facts"].startswith("Task complete"):
                    if [x for x in dl if not x.startswith("Next:")] != fl:
                        breaks["direction != facts + Next"] += 1
                    if [x for x in al if not x.startswith("Suggested")] != dl:
                        breaks["action != direction + Suggested"] += 1
                act = E.suggested_action(fbs["action"])
                if act is None:
                    break
                act = np.clip(act.copy(), -1, 1)
                obs, r, _, _, info = env.step(str([round(float(x), 3) for x in act]))
                st = prog.parse_state(obs["observation"], spec)
                traj.append(prog.Record(state=st, info=info, action=act, reward=r,
                                        stage=prog.infer_stage(spec, st, info)))
                if info.get("success"):
                    break
            solved += bool(info.get("success"))
        except Exception as ex:   # classified: this task has an exception under this program
            errors.append(f"seed {seed}: {type(ex).__name__}: {str(ex)[:120]}")
    env.close()
    return solved, steps, dict(breaks), errors


def check_cli(program, task, seeds):
    """check_levels.py as a command line, once per seed (its own noisy follower). Returns (solved, steps, breaks, errors)."""
    solved = steps = 0
    breaks, errors = collections.Counter(), []
    for seed in seeds:
        r = subprocess.run([sys.executable, "check_levels.py", "--program", program, "--env_name",
                            f"llf-metaworld-{task}-v2", "--seeds", f"{seed}-{seed}"], capture_output=True, text=True)
        m = re.search(r": (\d+) steps, noisy follower success (\d+)/1, problems: (.*)", r.stdout)
        if r.returncode or not m:
            errors.append(f"seed {seed}: exit {r.returncode}: {(r.stderr.strip().splitlines() or ['no summary line'])[-1][:120]}")
            continue
        steps += int(m.group(1))
        solved += int(m.group(2))
        if m.group(3).strip() != "none":
            breaks[m.group(3).strip()[:120]] += 1
    return solved, steps, dict(breaks), errors


def work(job):
    program, task, seeds, force_cli = job
    out = dict(program=program, task=task, unclassified=None)
    try:
        ok, fails, errors = solve(program, task, seeds)
        out.update(solved=ok, failed=fails, bench_errors=errors)
        try:
            import check_levels as C
            have = hasattr(C, "COORD") and hasattr(C, "IMPER") and hasattr(C, "E") and not force_cli
        except ImportError:
            have = False
        out["mode"] = "in-process" if have else "cli"
        s2, steps, breaks, errs = (check_in_process if have else check_cli)(program, task, seeds)
        out.update(own_solved=s2, steps=steps, breaks=breaks, check_errors=errs)
    except Exception as ex:   # import failure, missing file, environment: not classifiable
        out["unclassified"] = f"{type(ex).__name__}: {ex}\n{traceback.format_exc(limit=3)}"
    return out


def decide(results, tasks, programs, min_solved, n_seeds=len(BED_SEEDS)):
    """(stay, removed {task: [reasons]}, lines) from the per-(program, task) results."""
    by = {(r["program"], r["task"]): r for r in results}
    stay, removed, lines = [], {}, []
    for task in tasks:
        reasons = []
        for prog in programs:
            r = by.get((prog, task))
            if r is None or r["unclassified"]:
                continue
            n_exc = len(r["bench_errors"]) + len(r["check_errors"])
            n_brk = sum(r["breaks"].values())
            lines.append(f"{prog:22s} {task:26s} solved {r['solved']:2d}/{n_seeds}  exceptions {n_exc}  "
                         f"invariant breaks {n_brk}  [{r['mode']}; own follow solved {r['own_solved']}/{n_seeds}, "
                         f"{r['steps']} steps]" + (f"  failed seeds {r['failed']}" if r["failed"] else ""))
            for x in (r["bench_errors"] + r["check_errors"])[:2]:
                lines.append(f"    {x}")
            if n_exc:
                reasons.append(f"{n_exc} exception(s) under {prog}")
            if n_brk:
                reasons.append(f"invariant break under {prog}: {r['breaks']}")
            if r["solved"] < min_solved:
                reasons.append(f"planner solved {r['solved']}/{n_seeds} under {prog}")
        solved = {by[(p, task)]["solved"] for p in programs if (p, task) in by and not by[(p, task)]["unclassified"]}
        if len(solved) > 1:
            lines.append(f"  NOTE {task}: the solved counts differ between the programs ({sorted(solved)}); the planner "
                         "should be shared")
        (removed.__setitem__(task, reasons) if reasons else stay.append(task))
    return stay, removed, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--programs", default=",".join(PROGRAMS))
    ap.add_argument("--tasks", default="+".join(BED_TASKS), help="'+' or ',' separated; default the registered bed")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-solved", type=int, default=MIN_SOLVED)
    ap.add_argument("--cli", action="store_true", help="always call check_levels.py as a command line")
    a = ap.parse_args()
    programs, tasks = a.programs.split(","), re.split(r"[+,]", a.tasks)
    unknown = [t for t in tasks if t not in BED_TASKS]
    if unknown:
        sys.exit(f"--tasks: not in the registered bed: {unknown}")
    missing = [p for p in programs + ["bench_programs.py", "check_levels.py"] if not os.path.isfile(p)]
    if missing:
        sys.exit(f"missing in {os.getcwd()}: {missing}")
    print(f"readiness: {len(programs)} programs x {len(tasks)} tasks x {len(BED_SEEDS)} seeds "
          f"({'+'.join(str(s) for s in BED_SEEDS)}), no LLM, no GPU", flush=True)
    jobs = [(p, t, BED_SEEDS, a.cli) for p in programs for t in tasks]
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(work, jobs))
    bad = [r for r in results if r["unclassified"]]
    stay, removed, lines = decide([r for r in results if not r["unclassified"]], tasks, programs, a.min_solved)
    print("\n".join(lines))
    for r in bad:
        print(f"UNCLASSIFIED {r['program']} {r['task']}: {r['unclassified']}")
    unfinished = {r["task"] for r in bad}
    stay = [t for t in stay if t not in unfinished]
    print(f"\nSTAY ({len(stay)}): {'+'.join(stay)}")
    print(f"REMOVED ({len(removed)}): " + ("; ".join(f"{t}: {', '.join(rs)}" for t, rs in removed.items()) or "none"))
    if unfinished:
        print(f"NOT CHECKED ({len(unfinished)}): {'+'.join(sorted(unfinished))}")
    print("fewer than 20 tasks remain: the extension is reported descriptively, with no tests" if len(stay) < 20
          else "20 or more tasks remain")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
