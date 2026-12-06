# G2: G1 plus one rule about the hand being beyond the object

G2 is the feedback program of the "G2 batch" experiment on LLF-Bench MetaWorld Push
(results: [../../results/g2-batch/README.md](../../results/g2-batch/README.md)). The files here are
byte-identical copies of the frozen experiment code; nothing was edited.

Frozen source commit (experiment code repository): `13d5ed537aa5e6c447d343438963f9bb6fc60ef7`.

G2 is [G1](../g1/README.md) with one extra rule. G1 itself, and the system-prompt hint, are unchanged from
the G1 batch and are not copied again: `llf_eval/g1.py` and `llf_eval/texts/hint_v1.txt` of the frozen commit
have the same sha256 as [../g1/g1.py](../g1/g1.py) and [../g1/texts/hint_v1.txt](../g1/texts/hint_v1.txt)
(checked, see the table below). The two files are used from there.

## Inputs

The same as G1: the agent's own text observation (`hand_pos`, `puck_pos`, `goal_pos` for Push), the agent's
last action and the step count. Nothing else: no expert policy, no environment object or `info`, no reward or
success flag, no LLF-Bench native feedback, no task name. After every step G2 returns zero to three short
factual English sentences; an empty string means the agent sees no feedback line.

## The one new rule (BEYOND)

- **Activation.** The rule is evaluated after every action, from the observation that action produced. It is
  active only when the observation has no gripper reading (neither `gripper_distance_apart` nor `gripper`
  gives exactly one number), which is the same condition under which G1 says its Push sentence. In the logged
  tasks that means Push yes, Pick-place never; on Pick-place G2 returns exactly what G1 returns. It also
  needs all three positions (hand, object, goal) to be readable. It does not depend on the agent's action, so
  it also runs on a step where the system executed a random fallback action. It is never evaluated on the
  start observation.
- **Geometric condition.** Work in the horizontal plane (x, y) only; z is read and ignored. Let u be the
  vector from the object to the goal and v the vector from the object to the hand. The rule is silent when
  the object is closer than 0.010 to the goal. Otherwise it fires if and only if the component of v along u,
  `d = (u . v) / |u|`, is at least 0.040 (equality included). In general `d` is negative when the hand is
  behind the object; the rule fires only for `d >= 0.040`, so when it fires `d` is positive. All
  positions are first rounded to integer thousandths, as G1 does, and the test is done with integers only
  (`p >= 0 and p*p >= 1600 * L2`, with `p = u . v` and `L2 = u . u` in thousandths), so there is no
  floating-point decision. The hand's sideways offset from the object-to-goal line and its height are never
  used.
- **Printed value.** `d` rounded to the nearest thousandth (an integer computation), written with three
  decimals. A hand at 0.0399 is silent even though the number would print as 0.040, so the printed number is
  never below 0.040.
- **Sentence.** Fixed text, no variation:
  `Measured along the straight line from the object to the goal in (x, y), the hand is <d> beyond the object, on the goal's side.`
  It states a number and nothing else. It never advises and never names a position to go to.
- **Where it is placed.** It has no state: it is shown at every step at which the rule fires, not once and
  not every k steps. The sentences of a step are collected in this order: the gripper sentence or the Push
  sentence, then BEYOND, then the object sentences, then the hand-versus-requested-position sentences, then
  the hand-versus-object sentence.
- **Limits.** As in G1: at most 3 sentences per step and at most 110 tokens by G1's token measure; the first
  three sentences are kept, and while the joined text is over 110 the last sentence is removed. BEYOND counts
  like any other sentence, so it can push a later G1 sentence out. A sentence that is pushed out changes no
  state, so it may be produced again at the next step. After the first step at which BEYOND is shown, G2's
  state can therefore differ from G1's on the same inputs, and later outputs can differ even where BEYOND is
  silent.

## What it never uses

The environment object, `info`, rewards, success flags, the expert policy, LLF-Bench's own feedback text
(its output must be identical if that text is replaced by any other text), the task name, and any sentence
from an earlier episode.

## The full specification

[G2-SPEC.md](G2-SPEC.md) is the single definition of G2. Its Part I (sections G2-1 to G2-13) defines the
one new rule and everything that differs from G1; its Part II is the G1 specification (revision 4) copied
byte for byte, the same text as [../g1/G1-SPEC.md](../g1/G1-SPEC.md). The summary above is written from it
and from [g2.py](g2.py); where they differ, the specification is right.

`G2-SPEC.md` is an unmodified frozen copy, so it is kept byte-identical. Its line 1183, inside the embedded
G1 specification (line 398 there), quotes the original Chinese proposal ("at least 0.005 lower than the
hand"); the rule it describes is `hz_t - rz >= 5`. The specification names planning and review documents by
their path in the author's work folder; those are unpublished internal documents, not in this repository.

## Texts used by each condition

All conditions use the same hint ([../g1/texts/hint_v1.txt](../g1/texts/hint_v1.txt)). The fixed reminder of
condition R is [texts/reminder_g2_45.txt](texts/reminder_g2_45.txt), chosen by the length rule after the
pilot (see the results README); the other four lengths were prepared before the pilot and never used in a
formal job.

| Label | Added to the agent (after the hint) |
|---|---|
| B | nothing |
| R | the sentence of `reminder_g2_45.txt` after every step |
| C1 | G1 sentences ([../g1/g1.py](../g1/g1.py)) |
| C2 | G2 sentences ([g2.py](g2.py)) |

## How to run it

`g2.py` imports G1 as `from . import g1`, so both files must be in one package, as they are in the
experiment code (`llf_eval/g1.py` and `llf_eval/g2.py`). Here they live in two directories, so the snippet
below builds the package in memory. Run it from the repository root. `G2_ROW` is the path of one raw record
file, which is not in git (raw logs stay out of git); here it is the first row of condition C2 of the job
with make seed 64040 (job 8322), instance seed 64040.

```bash
G2_ROW=<g2-batch>/f1-27b-push-8322/cells/27b/push/C2/g1.jsonl python - <<'PY'
import json, os, sys, types
pkg = types.ModuleType("llf_eval")
pkg.__path__ = ["feedback/g1", "feedback/g2"]   # g1.py and g2.py in one package
sys.modules["llf_eval"] = pkg
from llf_eval.g2 import G2
row = json.loads(open(os.environ["G2_ROW"], encoding="utf-8").readline())
g = G2()
g.reset(row["first_observation"])
for s in row["steps"]:
    out = g.step(s["observation"], s["action"] if s["action_valid"] else None)
    if s["t"] in (1, 2, 3, 5, 6, 7):
        print(s["t"], repr(out), "equals shown_feedback:", out == s["shown_feedback"])
PY
```

Output (steps 1 to 3 and 5 to 7 of 1 episode of 12 steps):

```
1 'The hand is 0.014 away from the position you sent.' equals shown_feedback: True
2 'The object moved 0.009 since the start; its distance to the goal went from 0.281 to 0.288.' equals shown_feedback: True
3 'The object moved 0.022 with the last action; its distance to the goal went from 0.288 to 0.267.' equals shown_feedback: True
5 'The object moved 0.064 with the last action; its distance to the goal went from 0.195 to 0.137. The hand is 0.013 away from the position you sent.' equals shown_feedback: True
6 "Measured along the straight line from the object to the goal in (x, y), the hand is 0.087 beyond the object, on the goal's side. The hand is 0.021 away from the position you sent." equals shown_feedback: True
7 "Measured along the straight line from the object to the goal in (x, y), the hand is 0.049 beyond the object, on the goal's side. The object moved 0.026 over the last 2 actions; its distance to the goal went from 0.137 to 0.163. The hand is 0.029 away from the position you sent." equals shown_feedback: True
```

(Checked on all 12 steps of that episode: all 12 equal. Steps 1 to 5 do not contain the BEYOND sentence;
steps 6 and 7 do. A step with a random fallback action is passed as `None`.)

## Files and sha256

All files are LF, UTF-8, no BOM. Each copy was compared with the blob of the frozen commit.

| File | Bytes | sha256 |
|---|---|---|
| `g2.py` (from `llf_eval/g2.py`) | 4351 | `92befa81d5d2d7df75b34b03746d608e5f67f23af1dc22c466f42ea489e66b45` |
| `G2-SPEC.md` | 84439 | `d45f9018cce90ea9de9326700fa5c2fffe5918be6a412737106f7fe41457cbc2` |
| `texts/reminder_g2_27.txt` | 84 | `29958e8945de3696ecefdfbee565e495db0d0533e8dc1585083bbbf44b382d8b` |
| `texts/reminder_g2_35.txt` | 106 | `1b50fdf10541b67cf4c5050da795fe01a6ce4b44c3a4b9509d3622175bebfedb` |
| `texts/reminder_g2_45.txt` (used by R) | 143 | `04f8d47a5b7539da93dcb289cc395a75fe068323056670f22fc3eca61770d4cf` |
| `texts/reminder_g2_58.txt` | 174 | `7ba91634ee4f3765f7aa561fe7d5f3201ee8a5e6ae58650f5b8631541a2021fc` |
| `texts/reminder_g2_74.txt` | 221 | `65a039a7e5af2cffeea06dcc59e60dc2d964325905b7bc4d67d4649daffafb78` |
| `../g1/g1.py` (same in the frozen commit) | 16016 | `5ee40c7bd74e67ff2d53105e0d19fbc4c988c76c43c041f6d003e17215c86b00` |
| `../g1/texts/hint_v1.txt` (same in the frozen commit) | 1242 | `1ca71eab0c46466b96a3e515a31f3f41a7a910cb49671ab7839a775132ccc72f` |

The experiment's `DEVIATIONS.md` is not copied: it is specific to the cluster the jobs ran on and is not in
English.

## Status

G2 is a hand-designed factual program, not an LLM-synthesised one; its 0.040 threshold was set looking at
failures of the earlier G1-batch instances (make seeds 14040 and 44040). In the formal stage (100 instances,
Qwen3.8-27B-FP8, Push) no improvement of G2 over the hint alone was detected (difference -0.010, 95% interval [-0.096, +0.076]). This is not evidence that G2
has no effect. See [../../results/g2-batch/README.md](../../results/g2-batch/README.md) for the numbers with
their n and interval. G2 is built for Push; on Pick-place it equals G1.
