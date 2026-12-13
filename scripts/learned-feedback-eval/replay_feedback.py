"""replay_feedback.py - check a feedback program against recorded episodes, without an LLM and without the simulator.

Replays the observations and actions stored in runs/<model>/<level>/<env>/run_*/steps.jsonl through two programs:
the reference (the program that produced the record) and a candidate that is meant to change only the sign direction
of the signed gaps. It checks, at every recorded step:

  1. the reference reproduces the recorded feedback text exactly (so the replay is faithful);
  2. the candidate differs from the reference in the state line only (line 2), never in the stage line, the notes
     or the step counter;
  3. where the state line differs, its signed triple is the reference's triple negated, the two names around it
     have swapped places ("A is d from B" -> "B is -d from A") and the rest of the line is unchanged;
  4. the candidate's facts text holds no coordinate pair and no command words (the rules of check_levels.py);
  5. the state line changed on exactly the stages named by --expect (all: every stage with a signed gap;
     approach: the approach stage only; position: the position stage only; none: nowhere).

    python replay_feedback.py --reference feedback_mw_gen1.py --candidate feedback_mw_gen2b.py \
        --expect all --runs runs/qwen3.5-9b-gen1/facts runs/gemma-4-e4b-gen1/facts

Prints one line per stage with how many state lines changed, and exits 1 on any failed check.
"""
import argparse
import collections
import importlib.util
import json
import pathlib
import re
import sys

import numpy as np

TRIPLE = re.compile(r"([+-]\d+\.\d+) in x, ([+-]\d+\.\d+) in y, and ([+-]\d+\.\d+) in z")
STAGE = re.compile(r"Stage \d+/\d+ - (\w+):")
# the two patterns of check_levels.py
COORD = re.compile(r"\(\s*-?\d\.\d+,\s*-?\d\.\d+|\[\s*-?\d\.\d+,\s*-?\d\.\d+")
IMPER = re.compile(r"\b(z about|sent to|lowered to|pushed down to|carried at|Keep it|Next:|close the gripper now|Aim|"
                   r"Lower the|Re-centre|set z|Test it|Keep the|Move sideways|Go down|Open it|Grasp it again)\b")


def frame(line):
    """Split a state line 'prefix; A is <triple> from B; rest' into (prefix, A, B, rest), names normalised so that
    the two directions can be compared: 'The hand' = 'hand_pos', 'The held stick' = 'the held stick (stick_pos)'."""
    m = TRIPLE.search(line)
    left, right = line[:m.start()], line[m.end():]
    if not left.endswith(" is ") or not right.startswith(" from "):
        return None
    left, right = left[:-len(" is ")], right[len(" from "):]
    prefix, _, subj = left.rpartition("; ")
    ref, sep, rest = right.partition(";")
    if not sep:
        ref, rest = right[:-1], right[-1:]
    return prefix, norm_name(subj), norm_name(ref), sep + rest


def norm_name(name):
    name = name.strip()
    if name == "The hand":
        return "hand_pos"
    m = re.fullmatch(r"The held (\w+)", name)
    if m:
        return f"the held {m.group(1)} ({m.group(1)}_pos)"
    return name[0].lower() + name[1:] if name.startswith("The ") else name


def load(path):
    path = pathlib.Path(path).resolve()
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def replay(prog, env_name, steps, level, max_steps):
    """The feedback text the program writes at each recorded step, built exactly as run_vllm_meta.py builds it."""
    spec = prog.make_spec(env_name, max_steps)
    traj, out = [], []
    for st in steps:
        state = prog.parse_state(st["observation"], spec)
        if st["action"] is None:
            rec = prog.Record(state=state, info=st["info"], stage=prog.infer_stage(spec, state, st["info"]))
        else:
            action = st["action"] if isinstance(st["action"], list) else json.loads(st["action"])
            rec = prog.Record(state=state, info=st["info"], action=np.array(action, dtype=float),
                              invalid=st["invalid"], reward=st["reward"],
                              stage=prog.infer_stage(spec, state, st["info"]))
        traj.append(rec)
        out.append(prog.make_feedback(spec, state, st["info"], traj, level=level))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, help="the program that produced the recorded runs")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="one or more runs/<model>/<level> directories")
    ap.add_argument("--level", default="facts")
    ap.add_argument("--max_steps", type=int, default=30)
    ap.add_argument("--show", type=int, default=1, help="example changed lines to print per stage")
    ap.add_argument("--expect", choices=["all", "approach", "position", "none"], required=True,
                    help="which stages must show a changed state line (check 5)")
    a = ap.parse_args()
    ref, cand = load(a.reference), load(a.candidate)
    bad = collections.Counter()
    changed, same, shown = collections.Counter(), collections.Counter(), collections.Counter()
    first_bad = {}
    episodes = n_steps = 0
    for root in a.runs:
        for run_dir in sorted(pathlib.Path(root).glob("*/run_*")):
            env_name = run_dir.parent.name
            steps = [json.loads(line) for line in open(run_dir / "steps.jsonl", encoding="utf-8")]
            ref_txt = replay(ref, env_name, steps, a.level, a.max_steps)
            cand_txt = replay(cand, env_name, steps, a.level, a.max_steps)
            episodes += 1
            for st, r, c in zip(steps, ref_txt, cand_txt):
                n_steps += 1
                where = f"{run_dir} t={st['t']}"

                def fail(kind, detail):
                    bad[kind] += 1
                    first_bad.setdefault(kind, f"{where}: {detail}")

                if r != st["feedback"]:
                    fail("reference != record", f"{r!r} vs {st['feedback']!r}")
                if COORD.search(c):
                    fail("candidate has a coordinate pair", c)
                if a.level == "facts" and IMPER.search(c):
                    fail("candidate has command words", c)
                rl, cl = r.split("\n"), c.split("\n")
                m = STAGE.match(rl[0])
                stage = m.group(1) if m else "complete"
                if r == c:
                    same[stage] += 1
                    continue
                if len(rl) != len(cl) or [i for i, (x, y) in enumerate(zip(rl, cl)) if x != y] != [1]:
                    fail("differs outside the state line", f"{r!r} vs {c!r}")
                    continue
                tr, tc = TRIPLE.findall(rl[1]), TRIPLE.findall(cl[1])
                if len(tr) != 1 or len(tc) != 1 or any(abs(float(x) + float(y)) > 1e-9 for x, y in zip(tr[0], tc[0])):
                    fail("triple is not the negated reference triple", f"{rl[1]!r} vs {cl[1]!r}")
                    continue
                fr, fc = frame(rl[1]), frame(cl[1])
                if not fr or not fc or (fc[0], fc[1], fc[2], fc[3]) != (fr[0], fr[2], fr[1], fr[3]):
                    fail("names did not swap places around the triple", f"{rl[1]!r} vs {cl[1]!r}")
                    continue
                changed[stage] += 1
                if shown[stage] < a.show:
                    shown[stage] += 1
                    print(f"[{stage}] {env_name}\n    reference: {rl[1]}\n    candidate: {cl[1]}")
    print(f"\n{episodes} episodes, {n_steps} steps replayed; candidate {pathlib.Path(a.candidate).name} "
          f"vs reference {pathlib.Path(a.reference).name}")
    for stage in sorted(set(changed) | set(same)):
        print(f"  {stage:9s} state line changed on {changed[stage]:6d} steps, text identical on {same[stage]:6d}")
    if a.expect:
        gap_stages = {s for s in set(changed) | set(same) if s not in ("grasp", "complete")}
        must = {"all": gap_stages, "approach": gap_stages & {"approach"}, "position": gap_stages & {"position"},
                "none": set()}[a.expect]
        for stage in sorted(set(changed) | set(same)):
            wrong = same[stage] if stage in must else changed[stage]
            if wrong:
                bad[f"--expect {a.expect}: stage {stage} has {wrong} steps "
                    f"{'unchanged' if stage in must else 'changed'}"] += 1
                first_bad.setdefault(next(reversed(bad)), "see the table above")
        if a.expect != "none" and not sum(changed.values()):
            bad[f"--expect {a.expect}: nothing changed"] += 1
            first_bad.setdefault(next(reversed(bad)), "see the table above")
    if bad:
        print("FAILED checks:")
        for kind, n in bad.items():
            print(f"  {kind}: {n}\n    first: {first_bad[kind][:600]}")
        raise SystemExit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
