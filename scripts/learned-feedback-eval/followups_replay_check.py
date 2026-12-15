"""followups_replay_check.py - check a per-family program (feedback_mw_gen4_*.py) against recorded episodes.

No LLM and no simulator: the observations and actions stored in steps.jsonl are replayed through Gen-1, Gen-3 and
the candidate, with the replay function of replay_feedback.py. At every recorded step the candidate text must be

    the Gen-3 text  when the task's plan family is one of the candidate's FAMILIES,
    the Gen-1 text  otherwise,

and on records written by Gen-1 (--runs-gen1) or Gen-3 (--runs-gen3) the replay of that program must reproduce the
recorded feedback exactly. The tasks on which the candidate text differs from Gen-1 at any step must be exactly
--expect-changed, and the candidate's facts text may hold no coordinate pair and no command words.

    python followups_replay_check.py --candidate feedback_mw_gen4_q9b.py --families push press linear \
        --runs-gen1 runs_newtasks/qwen3.5-9b-gen1/facts --runs-gen3 runs_newtasks/qwen3.5-9b-gen3/facts \
        --expect-changed plate-slide plate-slide-side coffee-push ...

Reads steps.jsonl only (never summary.json), prints no success count, and exits 1 on any failed check.
"""
import argparse
import collections
import json
import pathlib

from replay_feedback import COORD, IMPER, load, replay


def short(env_name):
    return env_name[len("llf-metaworld-"):-len("-v2")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--families", nargs="+", required=True, help="the candidate's FAMILIES, as registered")
    ap.add_argument("--gen1", default="feedback_mw_gen1.py")
    ap.add_argument("--gen3", default="feedback_mw_gen3.py")
    ap.add_argument("--runs-gen1", nargs="*", default=[], help="<runs>/<level> directories recorded with Gen-1")
    ap.add_argument("--runs-gen3", nargs="*", default=[], help="<runs>/<level> directories recorded with Gen-3")
    ap.add_argument("--expect-changed", nargs="*", default=[], help="tasks whose text must differ from Gen-1")
    ap.add_argument("--level", default="facts")
    ap.add_argument("--max_steps", type=int, default=30)
    a = ap.parse_args(argv)

    gen1, gen3, cand = load(a.gen1), load(a.gen3), load(a.candidate)
    bad, first_bad = collections.Counter(), {}

    def fail(kind, detail):
        bad[kind] += 1
        first_bad.setdefault(kind, detail)

    if sorted(cand.FAMILIES) != sorted(a.families):
        fail("FAMILIES of the candidate is not --families", f"{sorted(cand.FAMILIES)} vs {sorted(a.families)}")
    episodes = n_steps = 0
    changed_steps, seen_tasks, families = collections.Counter(), set(), {}
    for recorded_by, roots in (("gen1", a.runs_gen1), ("gen3", a.runs_gen3)):
        for root in roots:
            run_dirs = sorted(pathlib.Path(root).glob("*/run_*"))
            if not run_dirs:
                fail("no episodes under a run root", str(root))
            for run_dir in run_dirs:
                env_name = run_dir.parent.name
                task = short(env_name)
                steps = [json.loads(line) for line in open(run_dir / "steps.jsonl", encoding="utf-8") if line.strip()]
                if not steps:
                    fail("empty steps.jsonl", str(run_dir))
                    continue
                family = gen1.make_spec(env_name, a.max_steps).family
                cand_family = cand.make_spec(env_name, a.max_steps).family
                if cand_family != family:
                    fail("candidate make_spec family != gen1", f"{env_name}: {cand_family!r} vs {family!r}")
                families[task] = family
                t1 = replay(gen1, env_name, steps, a.level, a.max_steps)
                t3 = replay(gen3, env_name, steps, a.level, a.max_steps)
                tc = replay(cand, env_name, steps, a.level, a.max_steps)
                want = t3 if family in a.families else t1
                source = t1 if recorded_by == "gen1" else t3
                episodes += 1
                seen_tasks.add(task)
                for st, x1, xc, xw, xs in zip(steps, t1, tc, want, source):
                    n_steps += 1
                    where = f"{run_dir} t={st['t']}"
                    if xs != st["feedback"]:
                        fail(f"replay of {recorded_by} != record", f"{where}: {xs!r} vs {st['feedback']!r}")
                    if xc != xw:
                        fail("candidate != the program its family selects", f"{where}: {xc!r} vs {xw!r}")
                    if COORD.search(xc):
                        fail("candidate has a coordinate pair", f"{where}: {xc!r}")
                    if a.level == "facts" and IMPER.search(xc):
                        fail("candidate has command words", f"{where}: {xc!r}")
                    if xc != x1:
                        changed_steps[task] += 1
    if episodes == 0 or n_steps == 0:
        fail("no steps replayed", f"episodes={episodes} n_steps={n_steps}")
    changed = sorted(changed_steps)
    if changed != sorted(a.expect_changed):
        fail("tasks with a changed text are not --expect-changed",
             f"only in the replay: {sorted(set(changed) - set(a.expect_changed))}; "
             f"only expected: {sorted(set(a.expect_changed) - set(changed))}")
    print(f"{episodes} episodes, {n_steps} steps replayed on {len(seen_tasks)} tasks; candidate "
          f"{pathlib.Path(a.candidate).name} FAMILIES {sorted(cand.FAMILIES)}")
    for task in sorted(seen_tasks):
        print(f"  {task:28s} family {families[task]:7s} steps with a text other than Gen-1: {changed_steps[task]:6d}")
    if bad:
        print("FAILED checks:")
        for kind, n in bad.items():
            print(f"  {kind}: {n}\n    first: {first_bad[kind][:600]}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
