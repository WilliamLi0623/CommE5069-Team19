# G1-SPEC: feedback program G1, version 1

Status: spec revision 4 (after review rounds 1 and 2 and the length-rule fix of section 13, `next-batch/evidence/G1-SPEC-REVIEW-1.txt`
and `next-batch/evidence/BUILD-1.txt`, entry "specreview2"), for
the stage-1 build of the next batch (proposal `next-batch/PROPOSAL-2026-12-03.md`, version 8,
section 4). This file is the single definition of G1. The production G1 (`llf_eval/g1.py`) and
the independent checker (`checker/g1_check.py`) are both written from this file alone, and both
are frozen together with it. Where this file and the proposal differ, fix this file first (with
the owner's approval rules in proposal section 5), then both programs. Section 11 lists every
place where the proposal is silent and this file chooses; section 12 lists the known limits.

## 1. What G1 is

G1 is a per-step feedback function. Before the first action it does nothing (the fixed
"briefing" lives in the system prompt and is not part of G1). After every action it returns a
string of zero to three English sentences, joined by single spaces. An empty string means the
agent is shown no feedback line for that step.

G1 reads only:

- the observation text shown to the agent at step 0 (the start observation) and at every later
  step;
- the agent's own executed actions (the action the agent itself sent; nothing for a step on
  which the system executed a random fallback action);
- the step number.

G1 never reads the environment object, `info`, rewards, success flags, the expert, LLF-Bench's
own feedback text, or the task name. Its output must be identical if LLF-Bench's own feedback
text is replaced by any other text.

## 2. Step numbering and inputs

- Step 0 is the start observation (after reset, before any action).
- Step t (t >= 1) is the observation produced by the agent's t-th action.
- At step t G1 receives: `obs_t` (text), and `act_t`, the t-th action as executed, or `None`
  when step t's action was a random fallback (the agent's reply was invalid even after the
  format retry). G1 keeps what it needs from earlier steps itself.
- "The action" of a rule at step t always means `act_t`, the action that produced `obs_t`.
- `act_t`, when not `None`, must be a list, tuple or one-dimensional numpy array of exactly 4
  elements (not a str, bytes, dict or set), and every element must be a real number
  (`isinstance(e, numbers.Real)`, which includes Python int and float and numpy integer and
  floating scalars) that is not a `bool`, with a finite value. Anything else raises `G1Error`.
  The runner only passes float64 arrays of 4 finite numbers.
- `g` = the quantised gripper value of `act_t` (4th number), `g = qa(act_t[3])`. `g_prev` = the
  quantised gripper value of `act_{t-1}`; it is 0 when t = 1 or when `act_{t-1}` was `None`.
- "Requested position" R = the quantised first three numbers of `act_t`:
  `(qa(act_t[0]), qa(act_t[1]), qa(act_t[2]))`; `rz` = its third number.
- The agent is never shown a step number. Sentences therefore never name a step; they refer to
  "your last action", "your last k actions", "k actions ago" or "the start" (section 6).

## 3. Parsing, integer thousandths and printing

The observation text is a JSON object whose values are strings printed by numpy
(`np.array2string(v, precision=3)` for vectors, `"%.3f"` for scalars). Vectors are sometimes
printed in scientific notation with four significant digits, e.g.
`"[-1.127e-04  4.027e-01  4.663e-02]"`.

- Parse with `json.loads`. If the text is not valid JSON or not a JSON object, raise `G1Error`.
- For a field, take the value; if it is not a string, use `str(value)`. Read every number in it
  with the regular expression `[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?`, converting each match
  with `decimal.Decimal`.
- Convert every observation number to integer thousandths:
  `q(s) = int((Decimal(s) * 1000).quantize(Decimal(1), rounding=ROUND_HALF_UP))`
  (half away from zero; for example `5.795e-01` gives 580 and `-0.0005` gives -1). Evaluate it
  in the decimal context `decimal.Context(prec=1000, rounding=ROUND_HALF_UP, Emax=999999,
  Emin=-999999)` (for example with `decimal.localcontext(CTX)`), not the default 28-digit
  context, so that every finite float (up to about 1.8e308) is converted exactly. Any decimal
  exception raises `G1Error`.
- Convert every action number `a` with `qa(a) = q(repr(float(a)))`.
- All thresholds below are compared on these integers. Squared distances are compared as
  integers (for example "distance >= 0.005" is `dist2 >= 25`), so there is no floating-point
  arithmetic in any decision.

Fields used (all others, including `_prev_obs` and `puck_rot`, are ignored):

| Name in this spec | Observation key | Count |
|---|---|---|
| hand H = (hx, hy, hz) | `hand_pos` | 3 |
| reading x | `gripper_distance_apart`; the key `gripper` only when `gripper_distance_apart` is absent | 1 |
| object O = (ox, oy, oz) | `puck_pos` | 3 |
| goal | `goal_pos` | 3 |

A field is missing when its key is absent or its value does not give exactly the expected count
of numbers (a present but malformed `gripper_distance_apart` makes x missing; `gripper` is not
consulted then). A rule that needs a missing field (at step t, or at the earlier step it
compares with) produces no sentence; the other rules run as usual. Rule 1 needs x at t and t-1;
the PUSH sentence applies when x is missing at step t.

Distances on thousandths: `dist2(a, b) = sum((a_i - b_i)^2)` over the given coordinates; "3-D"
uses all three, "horizontal" uses the first two. All distances are between the rounded
readings, so a printed distance is a distance between rounded positions.

Printing, with integers only (no float conversion, so any size works):

- `fmt(v)` for an integer v in thousandths: `"-"` if v < 0, then `abs(v) // 1000`, `"."`, and
  `abs(v) % 1000` as three digits. Examples: 291 -> `0.291`, -5 -> `-0.005`, 0 -> `0.000`,
  1234567 -> `1234.567`.
- A distance from `dist2`: `fmt(rsqrt(dist2))` where `rsqrt(n)` is the square root rounded to
  the nearest integer: `r = math.isqrt(n)`; `r + 1` if `n > r * r + r`, else `r`. (No integer n
  is a tie. For every n below 10^12, i.e. distances below 1000, this equals
  `round(math.sqrt(n))`, and the printed text equals `"%.3f" % (math.sqrt(n) / 1000)`.) A printed distance can be `0.010` for d2 = 101 even
  though the threshold is d2 > 100.
- A reading or coordinate: `fmt(q)`.

## 4. State

Kept across steps within one episode, set by `reset` at step 0:

| State | Initial value | Changed by |
|---|---|---|
| `last_said` (gripper judgement last shown) | `OPEN` | a shown judgement sentence |
| `last_empty_step` | none | a shown EMPTY sentence |
| `push_closed` (an own action with g > 0 was sent while x was missing) | false | a step that produces PUSH |
| `ref_step` s, `ref_obj` | 0, O at step 0 (none if missing) | a shown MOVE or MOVE_NOGOAL sentence |
| `ref_goal_dist2` | dist2(O, goal) at step 0 (none if either is missing) | a shown MOVE or MOVE_NOGOAL sentence |
| `last_stuck_h` | none | a shown STUCK sentence |
| previous step's parsed fields, `g_prev` | step 0's fields, 0 | every step, whatever is shown |

"Shown" means the sentence survived the length limits in section 7. A sentence removed by the
limits changes no state, so a sentence whose condition still holds is produced again on the next
step. (PUSH is always the first sentence and is never removed, section 7.)

## 5. Rules (at step t >= 1, in this order)

Thresholds in thousandths. `|.|` is absolute value.

### Rule 1: gripper (when x is present at t and at t-1)

Let `dx = x_t - x_{t-1}`.

If `act_t` is `None` (random action): no judgement; if `|dx| >= 10`, produce CHANGE.

Otherwise compute the judgement J, taking the first that matches:

1. `g > 0` and `x_t < 320`: J = EMPTY.
2. `500 <= g <= 1000` and `500 <= g_prev <= 1000` and `|dx| < 10` and `320 <= x_t <= 600`:
   J = HOLDING.
3. `g > 0` and `x_t >= 950`: J = CMD_OPEN.
4. `g <= 0` and `x_t >= 950`: J = OPEN.
5. otherwise J = none.

Then:

- If J is not none and J != `last_said`: produce the sentence for J.
- Else if J == EMPTY and `t - last_empty_step >= 3`: produce EMPTY.
- Else if J is none and `|dx| >= 10`: produce CHANGE.
- Otherwise rule 1 produces nothing.

When a judgement sentence is shown: `last_said = J`; if J == EMPTY, `last_empty_step = t`.
(When J == EMPTY and J == `last_said`, `last_empty_step` is always set, because `last_said`
becomes EMPTY only by a shown EMPTY sentence.)

### PUSH sentence (when x is missing at step t; it takes rule 1's place in the order)

If `act_t` is not `None`, `g > 0` and `push_closed` is false: produce PUSH and set
`push_closed = true`. PUSH is therefore said at most once per episode, on the first step at
which the reading is missing and the agent's own action closes. On Push the reading is always
missing, so that is the step of the agent's first own closing action, and "your last action"
in the sentence is that action. PUSH is always the first sentence of its step, so the limits
never remove it.

### Rule 2: object (when O is present at t and `ref_obj` is not none)

Let `D2 = dist2(O_t, ref_obj)` (3-D) and `k = t - ref_step`.

- If `D2 >= 25`: produce MOVE with D = `rsqrt(D2)`, a = the object-to-goal distance at
  `ref_step` (from `ref_goal_dist2`) and b = the object-to-goal distance at t (3-D). If
  `ref_goal_dist2` is none or the goal is missing at t, produce MOVE_NOGOAL instead. When shown:
  `ref_step = t`, `ref_obj = O_t`, `ref_goal_dist2` = dist2(O_t, goal_t) (none if the goal is
  missing at t).
- Else if `k >= 3` and `k % 3 == 0`: produce STILL, and also rule 4.

### Rule 3: hand and requested position (only when `act_t` is not `None` and H is present at t and at t-1)

`stalled = |hz_t - hz_{t-1}| <= 1 and (hz_t - rz) >= 5`.

- If stalled:
  - Let `d2` = horizontal dist2(H_t, R). If `d2 > 100`: produce SHORT_H with d = `rsqrt(d2)`.
  - If `last_stuck_h` is none or `|hz_t - last_stuck_h| > 10`: produce STUCK with h = `hz_t`
    and z = `rz`. When shown: `last_stuck_h = hz_t`.
- Else: let `d2` = 3-D dist2(H_t, R). If `d2 > 100`: produce SHORT with d = `rsqrt(d2)`.

Order inside rule 3: SHORT or SHORT_H first, then STUCK.

### Rule 4: hand and object (only together with STILL, and only when H is present at t)

Let `dz = hz_t - oz_t` and r = `rsqrt` of the horizontal dist2(H_t, O_t). Produce one HOBJ
sentence: ABOVE if `dz > 0`, BELOW if `dz < 0`, LEVEL if `dz == 0`; the printed `{dz}` is
`fmt(|dz|)`.

### Rule 5: random-action step

Covered above: when `act_t` is `None`, rule 1 gives only CHANGE, rule 3 and PUSH give nothing,
rules 2 and 4 run as usual. `g_prev` becomes 0 for the next step.

## 6. Sentence templates

Placeholders: `{x}`, `{x0}`, `{h}`, `{z}` are readings or coordinates printed with `fmt`; `{d}`,
`{D}`, `{a}`, `{b}`, `{dz}`, `{r}` are distances printed with `fmt(rsqrt(.))`; `{k}` is the
integer `t - ref_step` in decimal.

`{span}` (MOVE and MOVE_NOGOAL), the first that applies: `since the start` when `ref_step` = 0;
`with the last action` when k = 1; `over the last {k} actions` otherwise. `{ago}` (STILL), the
first that applies: `at the start` when `ref_step` = 0; `{k} actions ago` otherwise (k is then 3,
6, 9, ...). The wording says "the last action", not "your last action", because rules 2 and 4
also run on random-action steps, which the agent did not choose.

| Type | Template |
|---|---|
| EMPTY | `The fingers are closed with nothing between them (gripper reading {x}).` |
| HOLDING | `The fingers are closed on something (gripper reading {x}).` |
| CMD_OPEN | `You sent a closing value, but the fingers are still open (gripper reading {x}).` |
| OPEN | `The fingers are open (gripper reading {x}).` |
| CHANGE | `The gripper reading changed from {x0} to {x}.` |
| PUSH | `Your last action sent a closing gripper value.` |
| MOVE | `The object moved {D} {span}; its distance to the goal went from {a} to {b}.` |
| MOVE_NOGOAL | `The object moved {D} {span}.` |
| STILL | `The object is still within 0.005 of where it was {ago}.` |
| SHORT | `The hand is {d} away from the position you sent.` |
| SHORT_H | `The hand is {d} away from the position you sent, horizontally.` |
| STUCK | `The hand's height has stopped at {h}, above the z = {z} you sent.` |
| HOBJ ABOVE | `The hand is {dz} above the object and {r} from it horizontally.` |
| HOBJ BELOW | `The hand is {dz} below the object and {r} from it horizontally.` |
| HOBJ LEVEL | `The hand is level with the object and {r} from it horizontally.` |

The apostrophe in STUCK is the ASCII `'`. Sentences never say "you should", never give a
coordinate to go to, and never name the task.

## 7. Ordering and length limits

1. Collect the sentences in this order: rule 1 (or PUSH), rule 2 (MOVE, MOVE_NOGOAL or STILL),
   rule 3 (SHORT or SHORT_H, then STUCK), rule 4 (HOBJ).
2. Keep the first three.
3. While the token measure of the joined text exceeds 110, remove the last sentence.
4. Join the kept sentences with single spaces. State changes (section 4) apply only to kept
   sentences; `push_closed` and the previous step's fields and `g_prev` update regardless.

Token measure (used at run time and by the checker), on the joined text:

    measure = D + P + W + N
    D = number of matches of [0-9]                 (every digit)
    P = number of matches of [^\sA-Za-z0-9]        (every other non-space character)
    W = sum over the matches m of [A-Za-z]+ of ceil(len(m) / 4)
    N = number of matches of (?<![0-9.])[0-9]+     (one per number, for the space before it)

The binding requirement of the proposal is the real token count: with the tokenizers of both
models of this batch (Qwen3.8-27B-FP8 and Qwen3-1.7B, the revisions in the job configuration),
every G1 output has at most 110 tokens. The measure is built to be at least the real count for
Qwen tokenizers (one token per digit, a separate token for the space before a number, and at
most one token per four letters of an English word). The offline length check verifies this
with both real tokenizers on every replayed output and on an enumerated worst-case set (every
template, every ordered combination of up to three sentences that G1 can produce, numbers in
their longest printed forms including minus signs and long integer parts). If the measure is
ever below the real count, or the real count of a kept output can exceed 110, the measure or the
cap must be fixed before stage 1 (this is a fix to the build, not the one revision of
proposal section 5). The cap applies to G1's text only; the "Feedback: " label that the agent sees in front of it
is counted separately in the full-input length budget. On the 8220 and 8219 replays (9,970 steps)
the largest measure is 97 (real Qwen count at most 83), so step 3 never removes a sentence there;
the three-sentence limit of step 2 removes a sentence on 72 steps, always HOBJ.

A single sentence can exceed 110 only with absurd numbers (an integer part of dozens of digits,
from an action far outside the workspace); then step 3 removes it too, and the output can be
empty. PUSH has no number and is never removed.

## 8. Errors

- Any failure to parse an observation as a JSON object, an `act_t` that is not `None` and not 4
  finite numbers, and any unexpected exception inside G1 are raised as `G1Error` (a class of its
  own, so the runner's error table can classify it as a condition failure; `repr()` of it starts
  with `G1Error(`).
- A missing field is not an error (section 3).

## 9. Pseudocode

```
reset(obs0):
    P0 = parse(obs0)                    # raises G1Error on bad JSON
    last_said = OPEN; last_empty_step = None
    push_closed = False
    ref_step = 0; ref_obj = P0.O        # may be None (missing)
    ref_goal_dist2 = dist2(P0.O, P0.goal) if both present else None
    last_stuck_h = None
    prev = P0; g_prev = 0; t = 0

step(obs, act):                         # act = executed action, or None for a random action
    t += 1
    P = parse(obs)
    if act is not None: check act as in section 2, else G1Error
    g = qa(act[3]) if act is not None else None
    R = (qa(act[0]), qa(act[1]), qa(act[2])) if act is not None else None
    out = []                            # list of (sentence, state update to apply if kept)

    # rule 1 / PUSH
    if P.x is not None and prev.x is not None:
        dx = P.x - prev.x
        if act is None:
            if abs(dx) >= 10: out += CHANGE(prev.x, P.x)
        else:
            J = judge(g, g_prev, dx, P.x)
            if J is not None and J != last_said: out += SENT(J, P.x; last_said=J [, last_empty_step=t])
            elif J == EMPTY and t - last_empty_step >= 3: out += SENT(EMPTY, P.x; last_empty_step=t)
            elif J is None and abs(dx) >= 10: out += CHANGE(prev.x, P.x)
    elif P.x is None:
        if act is not None and g > 0 and not push_closed:
            push_closed = True; out += PUSH

    # rule 2 (+ rule 4)
    hobj = None
    if P.O is not None and ref_obj is not None:
        D2 = dist2(P.O, ref_obj); k = t - ref_step
        if D2 >= 25:
            gd2 = dist2(P.O, P.goal) if P.goal is not None else None
            if ref_goal_dist2 is None or gd2 is None: s = MOVE_NOGOAL(D2, span(ref_step, k))
            else: s = MOVE(D2, span(ref_step, k), ref_goal_dist2, gd2)
            out += s(; ref_step=t, ref_obj=P.O, ref_goal_dist2=gd2)
        elif k >= 3 and k % 3 == 0:
            out += STILL(ago(ref_step, k))
            if P.H is not None: hobj = HOBJ(P.H, P.O)

    # rule 3
    if act is not None and P.H is not None and prev.H is not None:
        stalled = abs(P.H.z - prev.H.z) <= 1 and (P.H.z - R.z) >= 5
        if stalled:
            if dist2_xy(P.H, R) > 100: out += SHORT_H(dist2_xy(P.H, R))
            if last_stuck_h is None or abs(P.H.z - last_stuck_h) > 10:
                out += STUCK(P.H.z, R.z; last_stuck_h=P.H.z)
        elif dist2_xyz(P.H, R) > 100: out += SHORT(dist2_xyz(P.H, R))

    if hobj: out += hobj                # rule 4 goes last
    out = out[:3]
    while measure(join(out)) > 110: out.pop()
    apply the state updates of the sentences left in out
    prev = P; g_prev = g if act is not None else 0
    return join(out)

span(ref_step, k):                      # first that applies
    if ref_step == 0: return "since the start"
    if k == 1: return "with the last action"
    return "over the last %d actions" % k

ago(ref_step, k):
    if ref_step == 0: return "at the start"
    return "%d actions ago" % k
```

## 10. Tests that must exist (fake environment, plus replays)

Both G1 and the checker must give identical output (exact string equality of the joined text,
which is stricter than the proposal's "same type, numbers within 0.0005") on every case, and
each case must contain at least one step with a sentence. Cases with an expected output must
also match it.

- a random-action step (rule 5);
- g < 0;
- 0 < g < 0.5 with the reading steady between 0.32 and 0.60: no HOLDING;
- g and g_prev both 0.5 (and both 0.7), reading steady at 0.45: HOLDING;
- fingers reopened by g = 0 to between 0.40 and 0.50, then g = 1 with the reading changing by
  less than 0.010: no HOLDING on that step;
- PUSH with g > 0; PUSH when the first own g > 0 is on the last step; a random action with
  g > 0 before the first own closing action (no PUSH for it);
- a missing field (each of hand, reading, object, goal), including MOVE_NOGOAL;
- reading >= 0.950 with g > 0 (CMD_OPEN);
- an empty grasp reopened slowly by g = 0 through 0.34 to 0.44: no HOLDING;
- hand stalled at the lowest height, later blocked at another height: STUCK said again;
- the STUCK sentence removed by the three-sentence limit: said on the next step;
- the object dragged by less than 0.005 per step: MOVE once the distance from the reference
  reaches 0.005, with `{span}` = `over the last k actions`; also k = 1 after a MOVE (`with the
  last action`), and MOVE at t = 1 (`since the start`, because ref_step = 0 comes first);
- STILL with `{ago}` = `at the start` and with k = 3, 6 and 12 after a MOVE;
- MOVE and STILL on a random-action step;
- a stalled hand: SHORT_H says "horizontally";
- boundaries exactly at differences 0.001 (stall), 0.005 (MOVE, and hz - rz = 0.005 is stalled
  while 0.004 is not), 0.010 (CHANGE, SHORT strict; d2 = 101 prints `0.010`) and readings 0.320,
  0.600, 0.950;
- HOBJ with dz == 0 (LEVEL) and dz < 0 (BELOW);
- an observation in scientific notation (four significant digits) rounding half away from zero
  (for example `5.795e-01` -> 0.580);
- actions with huge numbers: 1e9 (printed in full), 1e40 with a stalled hand (the length rule
  removes the last sentence), and 1e300 (every sentence with that number removed);
- bad JSON, a JSON value that is not an object, and bad actions (3 or 5 elements, NaN, inf, a
  `bool` element, a str element, a str action): `G1Error`;
- LLF-Bench feedback replaced by arbitrary text: identical output.

Replays: G1 and the checker on every Pick-place and Push record of jobs 8220 and 8219 and of
stage 1 must agree on every step (zero differences, exact text).

## 11. Choices where the proposal is silent (made by this file)

1. Rule 1 needs the reading at t and at t-1 (CHANGE and the judgements both use dx).
2. Rule 3, including the non-stalled SHORT, needs the hand at t and at t-1.
3. MOVE_NOGOAL (the goal missing at the reference step or now) is this file's sentence.
4. HOBJ LEVEL for dz == 0 is this file's sentence (the earlier round-8 simulator called it
   "above"; dz == 0 never occurs at a STILL step in 8220 or 8219).
5. If the object is missing at step 0, `ref_obj` stays none and rules 2 and 4 are off for the
   episode (never happens in this batch's tasks).
6. HOLDING counts g and g_prev of exactly 0.5 and exactly 1.0 as inside the range.
7. The stall test uses the hand height after the action (hz_t); "lower by 0.005 or more"
   (proposal: "比手低 0.005 以上") is `hz_t - rz >= 5`.
8. Step numbers are not shown to the agent, so the proposal's "since step s" and "you sent a
   closing value at step t" are worded relative to the latest action (`{span}`, `{ago}`,
   "Your last action"). The facts are the same: PUSH is said on the step of the first own
   closing action on Push, as the proposal says, so "your last action" is exact there. MOVE and
   STILL say "the last action(s)" because a random action can be among them.
9. Numbers are printed with integer arithmetic (section 3) so that any finite action can be
   printed; for ordinary values the text is the same as `"%.3f"`.
10. The token measure of section 7 replaces a simpler count that was 1 to 8 below the real Qwen
    count on every replayed output (review round 1).
11. Decimal arithmetic uses a 1000-digit context so that any finite action converts exactly
    (the default context fails above about 1e24); actions must be real numbers and not `bool`.

## 12. Scope and known limits

- G1 version 1 is meant for this batch's two tasks, Pick-place and Push, and their field names
  (`hand_pos`, `gripper_distance_apart`, `puck_pos`, `goal_pos`). It is not a program for all
  tasks.
- The reading ranges of rule 1 (0.320, 0.600, 0.950) were measured only on the Pick-place block.
  They do not hold for other objects: on Box-close the held lid reads 0.297, the same as an
  empty grasp. Using G1 on another task needs new measurements first.
- HOLDING can still be wrong: if, after the fingers were partly reopened, two consecutive
  closing steps each run only one sub-step and the reading stays between 0.32 and 0.60 with a
  change under 0.010, the second of them is judged HOLDING although nothing is held. The g_prev
  condition blocks only the first. This never happens in 8220 or 8219.
- HOLDING is said only once the reading is steady, usually two steps after the close, and in
  8220 mostly on the last (successful) step, which the agent never sees.
- "has stopped" in STUCK means the hand height changed by at most 0.001 during this step; a hand
  creeping down by 0.001 per step also satisfies it.
- Distances and STILL/MOVE decisions use positions rounded to thousandths, so the true
  displacement behind STILL can be slightly above 0.005 and behind a printed 0.005 slightly
  below it.

## 13. Change history

- Revision 4: G1's per-step token limit is lowered from 120 to 110 (section 7 step 3, the
  guarantees paragraph, the pseudocode). Reason: the proposal's section 5 length rule (system
  prompt + 30 steps of full per-step text + one format retry, plus the final 512-token reply,
  at most 32768) failed with the real tokenizers and chat templates (job 8271): 27B largest
  real request 32229 + 512 = 32741, plus the 30th feedback and note (144) = 32885, margin -117;
  1.7B margin +43. A cap of 110 saves 30 x 10 = 300 tokens (27B 32585, margin +183; 1.7B margin
  +343) and the hint (332 tokens on 27B) stays unchanged. The largest kept measure on the 8220
  and 8219 replays is 97 (real count 83), so no recorded G1 output changes. The three-sentence
  limit and the reminders' own limit of 120 (not part of G1) are unchanged. No other rule
  changed. This is a reported cap change under proposal section 5, to be confirmed at the
  stage-1 approval.
