# G1: a factual per-step feedback program

G1 is the feedback program of the "G1 batch" experiment on LLF-Bench MetaWorld Pick-place and Push
(results: [../../results/g1-batch/README.md](../../results/g1-batch/README.md)). The files here are
byte-identical copies of the frozen experiment code; nothing was edited.

Frozen source commit (experiment code repository): `30853272daf994505695c1d30831be27e454e8fb`.

## What it is

- **Inputs:** the agent's own text observation (the JSON text it is shown), the agent's last action, and the step
  count (used for the "still" and "moving" spans). On a step where the system executed a random fallback action,
  G1 receives no action and says at most a gripper-reading change. Nothing else: no expert policy, no environment
  object or `info`, no reward or success flag, no LLF-Bench native feedback, no task name.
- **Output:** after every step, zero to three short factual English sentences (an empty string means the
  agent sees no feedback line). Each step's text is limited to 110 tokens by the spec's token measure
  (G1-SPEC section 7). The sentences never advise ("you should"), never give a coordinate to go to.
- The exact rules, templates and thresholds are in [G1-SPEC.md](G1-SPEC.md) (spec revision 4);
  [g1.py](g1.py) implements it. All decisions use integer thousandths, so there is no floating point.

## The four rule families

(Thresholds are in G1-SPEC.md sections 5 and 6; this is only a summary.)

1. **Gripper (rule 1, plus PUSH).** Compares the gripper reading with the last action's gripper value and
   with the previous reading, and says whether the fingers are closed on nothing, closed on something,
   still open after a closing command, or open; otherwise it reports a change of the reading of at least 0.010.
   A judgement sentence is said only when it differs from the last one said (the "closed with nothing" one is
   repeated at most every 3 steps).
   On Push (no reading) it says once that the last action sent a closing value.
2. **Object (rule 2).** When the object has moved at least 0.005 from its reference position, it says how far
   it moved and how its distance to the goal changed; when it has stayed within 0.005 for a multiple of 3
   steps, it says it is still.
3. **Hand versus requested position (rule 3).** Says how far the hand is from the position the action
   requested (only when that distance is more than 0.010; 3-D, or horizontal only if the hand height has stalled
   above the requested height), and, for a stalled hand, that its height has stopped above the requested z.
4. **Hand versus object (rule 4).** Only together with the "object is still" sentence: says whether the
   hand is above, below or level with the object and how far from it horizontally.

## Minimal usage (run from the repository root)

`G1_ROW` is the path of one raw record file, which is not in git (raw logs stay out of git). Here it is the
first row of stage-2 Pick-place condition C, job 8293, 27b, instance seed 44040.

```bash
G1_ROW=<g1-batch>/s2-27b-pp-8293/cells/27b/pick-place/C/g1.jsonl python - <<'PY'
import json, os, sys
sys.path.insert(0, "feedback/g1")
from g1 import G1
row = json.loads(open(os.environ["G1_ROW"], encoding="utf-8").readline())
g = G1()
g.reset(row["first_observation"])
for s in row["steps"][:2]:
    out = g.step(s["observation"], s["action"])
    print(s["t"], repr(out), "equals shown_feedback:", out == s["shown_feedback"])
PY
```

Output (n = 2 steps of 1 episode):

```
1 '' equals shown_feedback: True
2 'The fingers are closed with nothing between them (gripper reading 0.289).' equals shown_feedback: True
```

(Checked on the first 5 steps of that episode: all 5 equal.)

## Texts used by each condition

All texts are in [texts/](texts/). Conditions: A = nothing added (called A2 in stage 1), B = hint,
R = hint + fixed reminder after every step, C = hint + G1.

| Condition | Stage 1 (pilot, seed 14040) | Stage 2 (confirmatory, seed 44040) |
|---|---|---|
| A (A2 in stage 1) | nothing | nothing |
| B | `hint_v1.txt` | `hint_v1.txt` |
| R | `hint_v1.txt` + `reminder_v1-short.txt` | `hint_v1.txt` + `reminder_v1-mid.txt` |
| C | `hint_v1.txt` + G1 | `hint_v1.txt` + G1 |

R was run only on Pick-place (the stage-1 Push job and the stage-2 Push and 1.7B jobs have no R cell).
`reminder_v1.txt` (the long reminder) was prepared but no job used it; it is kept because the reminder
length rule chose between it and the shorter versions. The reminders were length-matched to the mean tokens
per step of G1 (stage-2 `reminder_v1-mid` was written by hand after stage 1).

## Files and sha256

| File | Bytes | sha256 |
|---|---|---|
| `g1.py` (from `llf_eval/g1.py`) | 16016 | `5ee40c7bd74e67ff2d53105e0d19fbc4c988c76c43c041f6d003e17215c86b00` |
| `G1-SPEC.md` | 25159 | `e30401510c635428a2276ee2307b7cddaa15022d8b9d4a065fc50e1e3033f783` |
| `texts/hint_v1.txt` | 1242 | `1ca71eab0c46466b96a3e515a31f3f41a7a910cb49671ab7839a775132ccc72f` |
| `texts/reminder_v1.txt` | 211 | `1890f2150b7351c2bd60cea28cc17c89b35660a3f4277a2de96718925f9cedda` |
| `texts/reminder_v1-short.txt` | 89 | `1c57f29375a831220c64611f5582a0f74ba2037bf5a27df646bc5da48f5dc682` |
| `texts/reminder_v1-mid.txt` | 122 | `28e23a98cdad9e3fef86a43bd5a444a232e718890b4be415ad479c7b60e28626` |

All files are LF, UTF-8, no BOM. The experiment's `DEVIATIONS.md` is not copied: it is
specific to the cluster the jobs ran on and is not in English. The two deviations that matter for G1 are the
per-step limit lowered from 120 to 110 tokens (recorded in G1-SPEC.md section 13) and the hand-written
`reminder_v1-mid` (recorded here and in the results write-up).

## Status

G1 is a hand-designed factual program, not an LLM-synthesised one. In the confirmatory stage (stage 2, 50 instances
per task, Qwen3.8-27B-FP8) the effect of G1's per-step sentences could not be separated from the hint's:
Pick-place is at the ceiling (hint alone 49/50, n = 50), and on Push C vs B (34/50 vs 30/50, n = 50) shows no
detectable difference at the power available. This is neither evidence for nor against an effect of the per-step
text. See [../../results/g1-batch/README.md](../../results/g1-batch/README.md) for the numbers with their n.
G1 version 1 is built for Pick-place and Push only; its gripper thresholds were measured on Pick-place
(G1-SPEC section 12).

`G1-SPEC.md` is an unmodified frozen copy, so it is kept byte-identical. Its line 398 quotes the original
Chinese proposal ("at least 0.005 lower than the hand"); the rule it describes is `hz_t - rz >= 5`.
