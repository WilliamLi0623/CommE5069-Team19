"""
check_consistency.py - check that every feedback program states the same KINDS of facts by the same rules, so the
levels (facts / direction / action) mean the same thing for every task and family. No LLM; tuning seeds only.

Rules (a program passes when every rule holds on its instruction and on the texts of a noisy follower run):
  T  templates  stage line 'Stage i/N - name: goal.', notes 'Note: ...', last line 'Steps left: n.';
                direction adds exactly one 'Next: move the hand by dx, dy, dz from hand_pos; open/close the gripper.'
                (or 'keep the hand where it is'); action adds exactly one 'Suggested next action: [x, y, z, g]'.
                The instruction has the task line, the observation keys, the action format, the controller fact,
                the gripper line, the table line, the success line and the closing line.
  R1 table      the instruction's 'The table stops the hand at z about F' matches the lowest hand height in play
                more than 0.20 from the goal (1st percentile, within 0.02).
  R2 target     a state line never names an undefined target: it names an observation key, or says
                'the target point (...)' / 'the placement point (...)' / 'the contact point (...)' with the learned
                definition (relative to an observation key, so it can be found from the observation).
  R3 readings   'After a successful grasp the reading was about A (about B after a miss)' only if |A - B| >= 0.05.
  R4 carry      grasp/insert/tool tasks state the hold rate by carry height exactly when the carry table shows a
                gap of >= 10 points (feedback_mw.carry_height_fact).
  R5 held       grasp/insert tasks state how often the object was held in the gripper at success.
  R7 place      grasp/insert tasks state the learned rim (feedback_mw.place_fact), release heights
                (feedback_mw.release_fact) and required approach side (feedback_mw.approach_fact) exactly when play
                showed them (analyze_mw.learn_place / learn_release / learn_approach).
  R6 tolerance  contact families (press, linear, rotate, push, tool) state how often a move toward the target moved
                the object, by distance from the contact point (feedback_mw.tolerance_fact), and the learned push /
                pull strength (feedback_mw.strength_fact).
The level rule itself (no coordinates / commands in facts, exact nesting) is check_levels.py.

    python check_consistency.py                      # the 8 representatives + hand-insert, assembly (generic program)
    python check_consistency.py --mw_all             # + every task with knowledge in knowledge_mw/
"""
import argparse
import glob
import re

import numpy as np

import eval_feedback_oracle as E

STAGE = re.compile(r"^Stage \d+/\d+ - \w+: .+\.$")
NEXT = re.compile(r"^Next: (move the hand by [xyz] [-+]\d\.\d\d(, [xyz] [-+]\d\.\d\d)* from hand_pos|keep the hand "
                  r"where it is); (open|close) the gripper\.$")
SUGG = re.compile(r"^Suggested next action: \[-?\d\.\d+, -?\d\.\d+, -?\d\.\d+, -?\d(\.\d+)?\]$")
INSTR = [("task line", r"^Task: "), ("observation keys", r"Each observation gives hand_pos"),
         ("action format", r"^An action is \[x, y, z, g\]"), ("controller", r"absolute target position, not a change"),
         ("gripper", r"^(Gripper:|The observation has no gripper reading)"), ("table", r"The table stops the hand at z about"),
         ("success", r"(^Success|Success \()"), ("closing line", r"^Each step you also get feedback")]
UNDEF = re.compile(r"(target|placement|contact) point(?! \()")


def play_floor(env):
    """Lowest hand height in play more than 0.20 (x, y) from the learned target (1st percentile; all play if fewer than
    100 such moves): a hole or fixture at the target is a fact of its own (feedback_mw states it next to the table
    line). play_data-only programs (none left in the check) measure from the goal key."""
    import analyze_mw as M
    from analyze_play import transitions
    import analyze_assembly as AA
    files = glob.glob(f"play_data/{env}/*.jsonl")
    if files:
        eps = {}
        for p in files:
            eps.update(AA.load_play(p))
        T = transitions(eps)
        z = [t["h2"][2] for t in T if t.get("goal") is None or np.any(np.isnan(t["goal"]))
             or np.linalg.norm(t["h2"][:2] - t["goal"][:2]) > 0.20]
        return float(np.percentile(z, 1))
    import json
    T = M.transitions(M.load(env))
    tm = json.load(open(f"knowledge_mw/{env}.json"))["target"]
    d = [np.linalg.norm(t["h2"][:2] - M.target_of(tm, t)[:2]) if tm.get("axes") else np.inf for t in T]
    z = [t["h2"][2] for t, di in zip(T, d) if not di <= 0.20]
    if len(z) < 100:
        z = [t["h2"][2] for t in T]
    return float(np.percentile(z, 1))


def texts(prog, env, seeds, rng):
    env_ = __import__("mw_env").make(env)
    out = []
    for seed in seeds:
        obs, info = env_.reset(seed=seed)
        spec = prog.make_spec(env, 30)
        st = prog.parse_state(obs["observation"], spec)
        traj = [prog.Record(state=st, info=info, stage=prog.infer_stage(spec, st, info))]
        for _ in range(30):
            fb = {L: prog.make_feedback(spec, st, info, traj, level=L) for L in ("facts", "direction", "action")}
            out.append(fb)
            act = E.suggested_action(fb["action"])
            if act is None or info.get("success"):
                break
            act = act.copy()
            act[:3] += rng.normal(0, 0.02, 3)
            if rng.random() < 0.1:
                act[3] = 1 - round(act[3])
            act = np.clip(act, -1, 1)
            obs, r, term, trunc, info = env_.step(str([round(float(x), 3) for x in act]))
            st = prog.parse_state(obs["observation"], spec)
            traj.append(prog.Record(state=st, info=info, action=act, reward=r, stage=prog.infer_stage(spec, st, info)))
            if info.get("success"):
                break
    return out


def check(program, env, family, seeds):
    import feedback_mw as MW
    prog = E.load(program)
    spec = prog.make_spec(env, 30)
    family = getattr(spec, "family", None) or family     # the plan the program uses (a push task may hold: learned)
    K = spec.K
    instr = prog.make_instruction(spec)
    il = instr.split("\n")
    bad = []
    # T: instruction parts
    for name, pat in INSTR:
        if not any(re.search(pat, l) for l in il):
            bad.append(f"T instruction lacks the {name}")
    # R1
    m = re.search(r"The table stops the hand at z about (\d\.\d+)", instr)
    if m:
        f = play_floor(env)
        if abs(float(m.group(1)) - f) > 0.02:
            bad.append(f"R1 table z {m.group(1)} but the lowest hand height in play is {f:.3f}")
    # R3
    for a, b in re.findall(r"After a successful grasp the reading was about (\d\.\d+) \(about (\d\.\d+) after a miss\)", instr):
        if abs(float(a) - float(b)) < 0.05:
            bad.append(f"R3 hold/miss readings {a} vs {b} are not distinguishable")
    # R4 / R5
    if family in ("grasp", "insert", "tool"):
        has = re.search(r"stayed held \d+% of moves with the hand at z", instr) is not None
        want = MW.carry_height_fact(K, "x") is not None
        if has != want:
            bad.append(f"R4 carry-height fact {'stated' if has else 'missing'} but the carry table says "
                       f"{'it applies' if want else 'it does not apply'}")
    if family in ("grasp", "insert"):
        if not re.search(r"held in the gripper at \d+% of successes", instr):
            bad.append("R5 held-at-success fact missing")
    if family in ("grasp", "insert"):
        for name, fn, pat in (("rim", MW.place_fact, r"went down \d+% of the time when it was within \d\.\d\d of the target"),
                              ("release", MW.release_fact, r"opening the gripper got it in \d+% of the time"),
                              ("approach side", MW.approach_fact, r"got onto the target only from its [+-][xyz] side")):
            has, want = re.search(pat, instr) is not None, fn(K, "x") is not None
            if has != want:
                bad.append(f"R7 {name} fact {'stated' if has else 'missing'} but play {'showed' if want else 'did not show'} it")
    if family in ("press", "linear", "rotate", "push", "tool"):
        if not re.search(r"a move toward the target moved \S+ \d+% of the time with .+ within \d\.\d\d of the contact point", instr):
            bad.append("R6 contact tolerance fact missing")
        if not re.search(r"moved farthest over many steps when .+ was moved about \d\.\d\d past the contact point", instr):
            bad.append("R6 strength fact missing")
    # T + R2 on the step texts
    rng = np.random.default_rng(0)
    n = 0
    for fb in texts(prog, env, seeds, rng):
        if fb["facts"].startswith("Task complete"):
            continue
        n += 1
        fl, dl, al = (fb[L].split("\n") for L in ("facts", "direction", "action"))
        if not STAGE.match(fl[0]):
            bad.append("T stage line: " + fl[0])
        if not fl[-1].startswith("Steps left:"):
            bad.append("T last line: " + fl[-1])
        if any(not l.startswith("Note: ") for l in fl[2:-1]):
            bad.append("T note without 'Note: '")
        extra_d = [l for l in dl if l not in fl]
        extra_a = [l for l in al if l not in dl]
        if len(extra_d) != 1 or not NEXT.match(extra_d[0]):
            bad.append(f"T direction line: {extra_d}")
        if len(extra_a) != 1 or not SUGG.match(extra_a[0]):
            bad.append(f"T action line: {extra_a}")
        if UNDEF.search(fl[1]):
            bad.append("R2 undefined target in: " + fl[1])
    uniq = list(dict.fromkeys(bad))
    return n, uniq


def main():
    import mw_tasks
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="31-40")
    ap.add_argument("--mw_all", action="store_true")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    if lo <= 30:
        raise SystemExit("use tuning seeds (> 30); 1-30 are the evaluation seeds")
    seeds = range(lo, hi + 1)
    # the task-specific programs (hand-insert v5, assembly v3, pick-place v1) are a record only (2026-12-07)
    jobs = []
    names = [e for e, c in mw_tasks.TASKS.items() if c["representative"]] + [mw_tasks.full(t) for t in ("hand-insert", "assembly")]
    if a.mw_all:
        names = sorted({f.split("/")[-1][:-5] for f in glob.glob("knowledge_mw/llf-metaworld-*-v2.json")} & set(mw_tasks.TASKS))
    jobs += [("feedback_mw.py", e, mw_tasks.TASKS[e]["family"]) for e in names]
    total = 0
    for p, e, fam in jobs:
        try:
            n, bad = check(p, e, fam, seeds)
        except RuntimeError as ex:                     # no usable knowledge yet (e.g. contact pose not learned)
            print(f"{p:28s} {mw_tasks.short(e):22s} {fam:7s}    - steps  skipped: {str(ex)[:90]}")
            continue
        total += len(bad)
        print(f"{p:28s} {mw_tasks.short(e):22s} {fam:7s} {n:4d} steps  " + ("ok" if not bad else f"{len(bad)} problem(s)"))
        for b in bad[:6]:
            print("    - " + b[:220])
    print("ALL CONSISTENT" if total == 0 else f"{total} problem(s)")


if __name__ == "__main__":
    main()
