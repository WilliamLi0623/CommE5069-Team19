# G2-SPEC: feedback program G2, version 1

Status: specification revision 1, written at the specification stage of the G2 batch (plan
`next-batch/PROPOSAL-G2-v3.md`, sections 4 and 11; review `next-batch/g2-review/v2-review/V2-REVIEW.md`,
section 6). This file is the single definition of G2. The production program `llf_eval/g2.py` and the
independent checker `checker/g2_check.py` are both written from this file alone and are frozen together
with it. Where this file and the plan differ, the plan wins and this file is corrected first.

The file has two parts.

- Part I (this part, sections G2-1 to G2-13) defines the one new rule and everything that differs from G1.
- Part II is `G1-SPEC.md` (revision 4) copied byte for byte, with its own section numbers 1 to 13. Its
  rules are the G1 part of G2: they hold for G2 unchanged, except where Part I says otherwise. A test
  (G2-12, item 1) checks that Part II is identical to `G1-SPEC.md`.

References such as "G1 section 7" mean section 7 of Part II. In Part II, the words "G1" and "G1Error"
describe the G1 program; G2 uses its rules, but G2's own program name, error class, version string and
sentence list are those of Part I.

## G2-1. What G2 is

G2 is G1 plus one rule, the BEYOND rule. After every action G2 returns the string that G1 would return,
with at most one extra sentence (BEYOND) inserted after the gripper sentence (or PUSH) and before the
object sentences, and then cut to three sentences and 110 tokens by the limits of G1 section 7. The
BEYOND sentence says how far the hand is ahead of the object, toward the goal, measured along the
object-to-goal line in the horizontal plane, when that distance is at least 0.040. It states a number
and nothing else: it never says "you should", never gives a position to go to and never names the task.

G2 reads only what G1 reads (G1 section 1): the observation text of step 0 and of every later step, the
agent's own executed actions and the step number. It never reads the environment object, `info`,
rewards, success flags, the expert, LLF-Bench's own feedback text or the task name. Its output must be
identical if LLF-Bench's own feedback text is replaced by any other text.

## G2-2. Inputs of the BEYOND rule

- The observation text `obs_t` of step t >= 1 (the observation produced by the agent's t-th action; the
  start observation, step 0, is never used for a sentence, see G2-6). Not `obs_{t-1}`, not the action.
- Three fields of `obs_t`, parsed exactly as G1 parses them (G1 section 3): the hand `hand_pos`
  (H = (hx, hy, hz)), the object `puck_pos` (O = (ox, oy, oz)) and the goal `goal_pos`
  (Gp = (gx, gy, gz)). Each must give exactly three numbers; otherwise the field is missing.
- The number reading is G1's: the regular expression `[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?` applied
  to the value (to `str(value)` if it is not a string), each match converted with `decimal.Decimal` and
  rounded to integer thousandths half away from zero, in the 1000-digit decimal context of G1 section 3.
  The observation strings are numpy output, so all of these forms occur and all are read: `0.072`,
  `0.` (a zero printed with no decimals, as in `[0.    0.351 0.02 ]`), `-0.036`, `.5`, and four-digit
  scientific notation such as `-3.263e-04`, `5.253e-04`, `1.987e-02` (for example `5.395e-01` is 540 and
  `-3.263e-04` is 0). Only x and y of the three vectors are used; z (hz, oz, gz) is read, counted and
  ignored.

## G2-3. The BEYOND rule

Work with the integers of G2-2 (thousandths). Write

    ux = gx - ox        uy = gy - oy          (object to goal, horizontal)
    vx = hx - ox        vy = hy - oy          (object to hand, horizontal)
    L2 = ux*ux + uy*uy                        (squared object-to-goal distance, in thousandths squared)
    p  = ux*vx + uy*vy                        (dot product)

The real-number meaning is: the distance of the object to the goal is L = sqrt(L2) / 1000, and
d = p / (1000 * L) is how far the hand is toward the goal, beyond the object, measured along the
object-to-goal direction (negative when the hand is behind the object, zero when it is exactly beside it).
All decisions use only the integers; there is no floating-point number in any decision.

1. Silent when the object is closer than 0.010 to the goal: if `L2 < 100`, the rule produces nothing.
   (`L2 == 100` is a distance of exactly 0.010 and does not silence the rule; `L2 == 0` is silent.)
2. Otherwise the rule fires if and only if `p >= 0 and p*p >= 1600 * L2`. This is the exact integer form
   of `d >= 0.040` (equality included): `p / sqrt(L2) >= 40` with `p >= 0` is the same as
   `p*p >= 1600 * L2`. Python integers have no limit, so no overflow can occur.
3. When it fires, the printed number is `n = (isqrt((4 * p * p) // L2) + 1) // 2` (`//` is Python floor
   division of non-negative integers, `isqrt` the integer square root), and the text is `fmt(n)` of G1
   section 3 (so n = 40 prints `0.040`, n = 1234567 prints `1234.567`; n is never negative). `n` is
   `p / sqrt(L2)` rounded to the nearest integer thousandth, halves rounded up: for an integer m,
   `n >= m` if and only if `(2m - 1)^2 * L2 <= 4 * p * p`, which is what the formula computes. (Proof of
   the equivalence: `(2m - 1)^2` is an integer, so it is `<=` the real `4*p*p / L2` exactly when it is
   `<=` the floor of that number; and `2m - 1 <= isqrt(A)` exactly when `m <= (isqrt(A) + 1) // 2`.)
4. No tie can occur. A tie would need `p / sqrt(L2) = m + 1/2`, that is `2p = (2m + 1) * sqrt(L2)`, so
   `sqrt(L2)` must be an integer. Write `(ux, uy) = k * (a, b)` with `gcd(a, b) = 1`; then
   `a*a + b*b = c*c` with `c` odd (c = 1 if one of a, b is 0, otherwise the hypotenuse of a primitive
   Pythagorean triple, which is odd), `p = k * (a*vx + b*vy)` and `sqrt(L2) = k * c`. The equation becomes
   `2 * (a*vx + b*vy) = (2m + 1) * c`, an even number equal to an odd one. The half-up rule of item 3 is
   therefore never exercised; it is stated so that no implementation has a choice.
5. Consequences worth stating (they follow from the items above; examples are in G2-10):
   - Because `p*p >= 1600 * L2` is tested before rounding, a hand at d = 0.0399 is silent although the
     printed number would be `0.040`: the printed number is never below `0.040`.
   - The decision is made on the thousandth-rounded positions that G1 reads, not on the unrounded
     positions of the simulator, so the printed distance is a distance between rounded positions.
   - Only the component of the hand offset along the object-to-goal line counts. A hand far to the side of
     the line, or high above the table, fires if its along-line component is at least 0.040 and is silent
     otherwise. The sideways offset and hz are never used and never printed.

## G2-4. When the rule is active

The rule is active at step t >= 1 if and only if the reading x is missing at step t (G1 section 3: neither
`gripper_distance_apart` nor, when that key is absent, `gripper` gives exactly one number; a key that is
present but malformed counts as missing), and H, O and Gp are all present, and the BEYOND rule of G2-3 fires
(it is not silent and d >= 0.040). This is the same condition under which G1 produces its PUSH sentence (G1 section 5,
"x is missing at step t"), and like G1 it names no task. On the logged tasks it means: Push (no gripper
field) yes, Pick-place (`gripper_distance_apart` present) never. On other tasks the field names are
UNVERIFIED (as for G1, G1 section 12).

- The sentence is shown at every step t >= 1 at which the rule fires. It has no state: it is not said
  "once", not every k steps, and not suppressed by having been said before.
- It does not depend on the agent's action: it is produced also on a step whose action was a random
  fallback (`act_t` is `None`), as G1's object rule is.
- If any of H, O, Gp is missing, the rule produces nothing, and the other rules run as usual (G1 section 3,
  last paragraph).

## G2-5. The sentence

The new sentence type is `BEYOND`:

| Type | Template |
|---|---|
| BEYOND | `Measured along the straight line from the object to the goal in (x, y), the hand is {d} beyond the object, on the goal's side.` |

`{d}` is `fmt(n)` of G2-3. The apostrophe in `goal's` is the ASCII `'`. The text is a fixed string; there
is no other wording and no variation. Its token measure (G1 section 7) is 44 with a three-decimal
number such as `0.090`, and 48 with `74039.972` (that number has 5 digits against 1 for `0.090`, which
adds 4).

## G2-6. Step 0

At step 0 (`reset`) G2 parses the start observation exactly as G1 does (an observation that is not a JSON
object raises the error of G2-9) and returns nothing: there is no feedback slot before the first action,
so the BEYOND rule is never evaluated on the start observation. The sentence of step t is computed from
`obs_t` after the t-th action; the agent reads it before choosing action t+1. On the last step of an
episode (success, or step 30) the sentence is still computed and logged, but no action follows it; offline
statistics that count "sentences the agent read" leave that step out (G2-11).

## G2-7. Order, truncation and cap

G1 section 7 is replaced in its first step only. The sentences are collected in this order:

1. rule 1 (the gripper sentence) or PUSH, whichever applies (at most one of them);
2. **BEYOND** (new);
3. rule 2 (MOVE, MOVE_NOGOAL or STILL);
4. rule 3 (SHORT or SHORT_H, then STUCK);
5. rule 4 (HOBJ, only together with STILL).

Then G1 section 7 steps 2 to 4 apply unchanged, with BEYOND counted like any other sentence: keep the
first three; while the token measure (G1 section 7) of the joined text exceeds 110, remove the last
sentence; join the kept sentences with single spaces. BEYOND has no state, so it changes none (G1 section 4).
Everything else about G1's state is as in G1: a state change belongs to a sentence only if that sentence
is kept; a sentence pushed out by BEYOND (by the three-sentence limit or by the 110 cap) changes no state,
so its condition is evaluated again, and the sentence may be produced again, at the next step.

Consequences (they follow from the definition; they are not extra rules):

- At a step at which BEYOND is not collected, G2's output is G1's output for the same history. In an
  episode in which BEYOND is never collected (every Pick-place episode, and any Push episode in which the
  hand never gets 0.040 ahead), G2 and G1 return the same string at every step.
- The first step at which BEYOND is collected: from then on the G1 state of a G2 run can differ from the
  state of a G1 run on the same recorded inputs (a displaced MOVE, STUCK, EMPTY or judgement sentence did
  not update the state). Outputs of the two programs on later steps can then differ even where BEYOND is
  silent. G2's own outputs, from its own state, are the definition.
- BEYOND is the first or second sentence. On the tasks in scope the sentence before it can only be PUSH
  (rule 1 needs a reading, which is missing whenever BEYOND is active). The 110 cap removes BEYOND itself
  only when its own number is absurdly long, from a coordinate far outside the workspace (of the order of
  1e54). The token measure of BEYOND alone passes 110 when the integer part of the printed number has 68
  digits; PUSH has measure 13, so after PUSH it passes 110 already at 55 digits (54 digits are still kept).
  The cap then removes BEYOND and keeps PUSH (example H2); with BEYOND alone the output is empty, as G1
  section 7 says for a single long sentence.
  BEYOND displaces later G1 sentences: HOBJ and STUCK by the three-sentence limit, and a last sentence by
  the cap (example T2, step 6).

## G2-8. Names, version and interface

- Program version string: `G2_VERSION = "g2-1"` (spec revision 1). Condition name in the runner and in
  the logs: `g2`; condition labels of the batch: C1 = `g1`, C2 = `g2`.
- The sentence type names are those of G1 plus `BEYOND`; the program exposes the type names of the last
  step in `last_types` as G1 does (for example `["PUSH", "BEYOND"]`).
- The program exposes `G2` (`reset(obs0)`, `step(obs, action)` with the semantics of G1), `G2Error`,
  `MAX_SENTENCES = 3`, `MAX_TOKENS = 110`, `token_measure` (the function of G1 section 7, unchanged),
  `TEMPLATES` (the 15 templates of G1 section 6 and `BEYOND`) and `G2_VERSION`.

## G2-9. Errors

- G2 raises only `G2Error`, a class of its own (not a subclass of `G1Error`, so that `repr()` of the
  exception starts with `G2Error(`). It is raised where G1 section 8 says `G1Error`: an observation that
  is not valid JSON or not a JSON object, an observation that is not text, an action that is not `None`
  and not four finite real non-bool numbers (G1 section 2), `step()` before `reset()`, and any unexpected
  exception inside G2, including a `G1Error` raised by code that G2 shares with G1 (it is converted; the
  message text is not specified).
- A missing or malformed field is not an error (G1 section 3). The integer arithmetic of G2-3 cannot raise.
- A number that the 1000-digit decimal context of G1 section 3 cannot convert is not a missing field: the
  conversion raises a decimal exception (for example `1e999999` or `1e1000` as a value inside `hand_pos`,
  `puck_pos` or `goal_pos`; `1e990` is converted normally). G1's reading raises `G1Error`; G2 converts it to
  `G2Error` by the unexpected-exception rule above, and the checker must raise its own `ExpectedError` for the
  same input. The class is `g2_error` (pattern `^G2Error\(`).
- Class for `llf_eval/errors.py`: the repr of a `G2Error` is classified `g2_error`, a **condition**
  failure (the episode counts as a failure of its condition), next to `g1_error` and never `other_condition`.
  The pattern is `^G2Error\(`; the table gets the new class right after `g1_error`; `g1_error` keeps
  matching `^G1Error\(` only.

## G2-10. Worked examples

Every example is a short episode run from step 0: `obs0` is the start observation, then the listed
steps follow (`t = 1, 2, ...`) each with the action the agent executed (`None` = a random fallback
action) and the observation it produced. Observations are shown as logged (a JSON object of strings);
Push observations carry only these three fields. "G2" is the exact expected output (a JSON string; `""`
is the empty string); "G1" is what G1 returns for the same input, shown for comparison. Source lines say
whether the observations are verbatim from the raw records of the finished batch
(`cluster-runs/g1-batch/<job>/cells/...`), "re-based" (the observation of step t-1 of a record is used as
`obs0` and the step t of the record follows, so that the example starts from a fresh state), or edited
(synthetic values, in the layout of the logged observations; the edit is stated). Actions of records are
as logged (floats). Pick-place has `gripper_distance_apart`, so it shows G2 equal to G1.

The examples cover: firing and silent steps (T1 to T9, R1 to R7); the boundary at d = 0.039, 0.040 and
0.041 (B1 to B6) and the rounding window 0.0395 <= d < 0.040 (B2, B3, R2); exactly 0.040 with integer
equality (C1, S1, S2); a distance of the object to the goal of 0.010 and just below (D1 to D4); a hand far
to the side (C3, C6, R7), high (C4, T6) or behind the object (C5, T7, T8); scientific notation and `0.` input
(T4, T5, R5, R6, S1 to S3); steps at which G1 already has three sentences (T2 step 12, T3 step 3, T4
step 3) or two sentences plus BEYOND at the 110 cap (T2 step 6); PUSH next to BEYOND (T1 step 1, K1);
a random-action step (A1); the activation condition (T9, A2 to A4); missing fields (M1 to M4); and a very
large coordinate (H1) whose number the 110 cap removes (H2).

#### T1. Start of an episode: PUSH, then the new sentence

Source: s1-27b-push-8280, label A2, seed 14049, steps 1-2, verbatim.

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[-0.071  0.655  0.02 ]", "goal_pos": "[-0.042  0.808  0.02 ]"}`
- t = 1, action `[0.0, 0.7, 0.1, 1.0]`, obs `{"hand_pos": "[0.004 0.694 0.106]", "puck_pos": "[-0.071  0.655  0.019]", "goal_pos": "[-0.042  0.808  0.02 ]"}`
  - G2: "Your last action sent a closing gripper value. Measured along the straight line from the object to the goal in (x, y), the hand is 0.052 beyond the object, on the goal's side."
  - G1: "Your last action sent a closing gripper value."
- t = 2, action `[0.0, 0.75, 0.1, 1.0]`, obs `{"hand_pos": "[4.136e-04 7.461e-01 9.976e-02]", "puck_pos": "[-0.071  0.655  0.019]", "goal_pos": "[-0.042  0.808  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.103 beyond the object, on the goal's side."
  - G1: ""

#### T2. MOVE, STILL, the 110 cap and the three-sentence limit at work

Source: s1-27b-push-8280, label A2, seed 14040, steps 1-12, verbatim.

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[-0.03   0.616  0.02 ]", "goal_pos": "[-0.082  0.863  0.02 ]"}`
- t = 1, action `[0.0, 0.65, 0.1, 0.0]`, obs `{"hand_pos": "[0.002 0.65  0.105]", "puck_pos": "[-0.03   0.616  0.019]", "goal_pos": "[-0.082  0.863  0.02 ]"}`
  - G2: ""
  - G1: ""
- t = 2, action `[-0.03, 0.63, 0.05, 0.0]`, obs `{"hand_pos": "[-0.023  0.629  0.079]", "puck_pos": "[-0.038  0.608  0.022]", "goal_pos": "[-0.082  0.863  0.02 ]"}`
  - G2: "The object moved 0.011 since the start; its distance to the goal went from 0.252 to 0.259. The hand is 0.030 away from the position you sent."
  - G1: "The object moved 0.011 since the start; its distance to the goal went from 0.252 to 0.259. The hand is 0.030 away from the position you sent."
- t = 3, action `[-0.082, 0.863, 0.05, 0.0]`, obs `{"hand_pos": "[-0.086  0.753  0.076]", "puck_pos": "[-0.076  0.682  0.028]", "goal_pos": "[-0.082  0.863  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.071 beyond the object, on the goal's side. The object moved 0.083 with the last action; its distance to the goal went from 0.259 to 0.181. The hand is 0.113 away from the position you sent."
  - G1: "The object moved 0.083 with the last action; its distance to the goal went from 0.259 to 0.181. The hand is 0.113 away from the position you sent."
- t = 4, action `[-0.082, 0.863, 0.05, 0.0]`, obs `{"hand_pos": "[-0.082  0.842  0.08 ]", "puck_pos": "[-0.104  0.762  0.027]", "goal_pos": "[-0.082  0.863  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.083 beyond the object, on the goal's side. The object moved 0.085 with the last action; its distance to the goal went from 0.181 to 0.104. The hand is 0.037 away from the position you sent."
  - G1: "The object moved 0.085 with the last action; its distance to the goal went from 0.181 to 0.104. The hand is 0.037 away from the position you sent."
- t = 5, action `[-0.082, 0.863, 0.05, 0.0]`, obs `{"hand_pos": "[-0.083  0.867  0.082]", "puck_pos": "[-0.14   0.806  0.021]", "goal_pos": "[-0.082  0.863  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.083 beyond the object, on the goal's side. The object moved 0.057 with the last action; its distance to the goal went from 0.104 to 0.081. The hand is 0.032 away from the position you sent."
  - G1: "The object moved 0.057 with the last action; its distance to the goal went from 0.104 to 0.081. The hand is 0.032 away from the position you sent."
- t = 6, action `[-0.082, 0.863, 0.05, 0.0]`, obs `{"hand_pos": "[-0.083  0.868  0.082]", "puck_pos": "[-0.165  0.848  0.019]", "goal_pos": "[-0.082  0.863  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.084 beyond the object, on the goal's side. The object moved 0.049 with the last action; its distance to the goal went from 0.081 to 0.084."
  - G1: "The object moved 0.049 with the last action; its distance to the goal went from 0.081 to 0.084. The hand's height has stopped at 0.082, above the z = 0.050 you sent."
- t = 7, action `[-0.165, 0.863, 0.05, 0.0]`, obs `{"hand_pos": "[-0.158  0.861  0.085]", "puck_pos": "[-0.189  0.89   0.019]", "goal_pos": "[-0.082  0.863  0.02 ]"}`
  - G2: "The object moved 0.048 with the last action; its distance to the goal went from 0.084 to 0.110. The hand is 0.036 away from the position you sent."
  - G1: "The object moved 0.048 with the last action; its distance to the goal went from 0.084 to 0.110. The hand is 0.036 away from the position you sent."
- t = 8, action `[-0.189, 0.863, 0.05, 0.0]`, obs `{"hand_pos": "[-0.186  0.86   0.088]", "puck_pos": "[-0.214  0.933  0.019]", "goal_pos": "[-0.082  0.863  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.059 beyond the object, on the goal's side. The object moved 0.050 with the last action; its distance to the goal went from 0.110 to 0.149. The hand is 0.038 away from the position you sent."
  - G1: "The object moved 0.050 with the last action; its distance to the goal went from 0.110 to 0.149. The hand is 0.038 away from the position you sent."
- t = 9, action `[-0.214, 0.863, 0.05, 0.0]`, obs `{"hand_pos": "[-0.211  0.859  0.092]", "puck_pos": "[-0.226  0.951  0.019]", "goal_pos": "[-0.082  0.863  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.061 beyond the object, on the goal's side. The object moved 0.022 with the last action; its distance to the goal went from 0.149 to 0.169. The hand is 0.042 away from the position you sent."
  - G1: "The object moved 0.022 with the last action; its distance to the goal went from 0.149 to 0.169. The hand is 0.042 away from the position you sent."
- t = 10, action `[-0.226, 0.863, 0.05, 0.0]`, obs `{"hand_pos": "[-0.224  0.86   0.094]", "puck_pos": "[-0.225  0.95   0.019]", "goal_pos": "[-0.082  0.863  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.048 beyond the object, on the goal's side. The hand is 0.044 away from the position you sent."
  - G1: "The hand is 0.044 away from the position you sent."
- t = 11, action `[-0.225, 0.863, 0.05, 0.0]`, obs `{"hand_pos": "[-0.225  0.861  0.096]", "puck_pos": "[-0.224  0.949  0.019]", "goal_pos": "[-0.082  0.863  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.045 beyond the object, on the goal's side. The hand is 0.046 away from the position you sent."
  - G1: "The hand is 0.046 away from the position you sent."
- t = 12, action `[-0.224, 0.863, 0.05, 0.0]`, obs `{"hand_pos": "[-0.224  0.862  0.097]", "puck_pos": "[-0.224  0.948  0.019]", "goal_pos": "[-0.082  0.863  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.044 beyond the object, on the goal's side. The object is still within 0.005 of where it was 3 actions ago. The hand's height has stopped at 0.097, above the z = 0.050 you sent."
  - G1: "The object is still within 0.005 of where it was 3 actions ago. The hand's height has stopped at 0.097, above the z = 0.050 you sent. The hand is 0.078 above the object and 0.086 from it horizontally."

#### T3. SHORT_H and STUCK next to the new sentence; hand beside and behind the object

Source: s2-27b-push-8294, label A, seed 44080, steps 1-4, verbatim.

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[-0.057  0.673  0.02 ]", "goal_pos": "[-0.095  0.894  0.02 ]"}`
- t = 1, action `[0.0, 0.67, 0.1, 0.0]`, obs `{"hand_pos": "[0.003 0.668 0.105]", "puck_pos": "[-0.057  0.673  0.019]", "goal_pos": "[-0.095  0.894  0.02 ]"}`
  - G2: ""
  - G1: ""
- t = 2, action `[0.05, 0.68, 0.1, 0.0]`, obs `{"hand_pos": "[0.048 0.682 0.098]", "puck_pos": "[-0.057  0.673  0.019]", "goal_pos": "[-0.095  0.894  0.02 ]"}`
  - G2: ""
  - G1: ""
- t = 3, action `[-0.1, 0.67, 0.05, 0.0]`, obs `{"hand_pos": "[-0.086  0.668  0.054]", "puck_pos": "[-0.057  0.673  0.019]", "goal_pos": "[-0.095  0.894  0.02 ]"}`
  - G2: "The object is still within 0.005 of where it was at the start. The hand is 0.015 away from the position you sent. The hand is 0.035 above the object and 0.029 from it horizontally."
  - G1: "The object is still within 0.005 of where it was at the start. The hand is 0.015 away from the position you sent. The hand is 0.035 above the object and 0.029 from it horizontally."
- t = 4, action `[-0.095, 0.75, 0.05, 0.0]`, obs `{"hand_pos": "[-0.093  0.739  0.055]", "puck_pos": "[-0.056  0.674  0.02 ]", "goal_pos": "[-0.095  0.894  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.070 beyond the object, on the goal's side. The hand is 0.011 away from the position you sent, horizontally. The hand's height has stopped at 0.055, above the z = 0.050 you sent."
  - G1: "The hand is 0.011 away from the position you sent, horizontally. The hand's height has stopped at 0.055, above the z = 0.050 you sent."

#### T4. Scientific notation in the hand reading

Source: s1-27b-push-8280, label A2, seed 14045, steps 1-3, verbatim.

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[-0.05   0.612  0.02 ]", "goal_pos": "[0.087 0.838 0.02 ]"}`
- t = 1, action `[0.0, 0.65, 0.1, 0.0]`, obs `{"hand_pos": "[0.002 0.65  0.105]", "puck_pos": "[-0.05   0.612  0.019]", "goal_pos": "[0.087 0.838 0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.059 beyond the object, on the goal's side."
  - G1: ""
- t = 2, action `[0.0, 0.68, 0.05, 0.0]`, obs `{"hand_pos": "[0.003 0.678 0.051]", "puck_pos": "[-0.05   0.612  0.019]", "goal_pos": "[0.087 0.838 0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.084 beyond the object, on the goal's side."
  - G1: ""
- t = 3, action `[0.0, 0.7, 0.02, 0.0]`, obs `{"hand_pos": "[-3.263e-04  7.000e-01  4.809e-02]", "puck_pos": "[-0.05   0.612  0.019]", "goal_pos": "[0.087 0.838 0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.101 beyond the object, on the goal's side. The object is still within 0.005 of where it was at the start. The hand is 0.028 away from the position you sent."
  - G1: "The object is still within 0.005 of where it was at the start. The hand is 0.028 away from the position you sent. The hand is 0.029 above the object and 0.101 from it horizontally."

#### T5. Scientific notation in the object reading

Source: s1-27b-push-8280, label A2, seed 14067, steps 1-2, verbatim.

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.002 0.695 0.02 ]", "goal_pos": "[-0.016  0.883  0.02 ]"}`
- t = 1, action `[0.002, 0.65, 0.05, 0.0]`, obs `{"hand_pos": "[0.007 0.65  0.078]", "puck_pos": "[0.002 0.696 0.015]", "goal_pos": "[-0.016  0.883  0.02 ]"}`
  - G2: "The object moved 0.005 since the start; its distance to the goal went from 0.189 to 0.188. The hand is 0.028 away from the position you sent."
  - G1: "The object moved 0.005 since the start; its distance to the goal went from 0.189 to 0.188. The hand is 0.028 away from the position you sent."
- t = 2, action `[0.002, 0.68, 0.05, 0.0]`, obs `{"hand_pos": "[0.001 0.676 0.078]", "puck_pos": "[5.253e-04 7.017e-01 1.589e-02]", "goal_pos": "[-0.016  0.883  0.02 ]"}`
  - G2: "The object moved 0.006 with the last action; its distance to the goal went from 0.188 to 0.182. The hand's height has stopped at 0.078, above the z = 0.050 you sent."
  - G1: "The object moved 0.006 with the last action; its distance to the goal went from 0.188 to 0.182. The hand's height has stopped at 0.078, above the z = 0.050 you sent."

#### T6. Hand high above the table

Source: s1-27b-push-8280, label A2, seed 14041, steps 1-1, verbatim.

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.048 0.601 0.02 ]", "goal_pos": "[0.021 0.898 0.02 ]"}`
- t = 1, action `[0.048, 0.65, 0.194, 0.0]`, obs `{"hand_pos": "[0.045 0.65  0.196]", "puck_pos": "[0.048 0.6   0.019]", "goal_pos": "[0.021 0.898 0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.050 beyond the object, on the goal's side."
  - G1: ""

#### T7. Hand behind the object (silent)

Source: s2-27b-push-8294, label C, seed 44040, steps 1-1, verbatim.

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
- t = 1, action `[0.072, 0.689, 0.046, 0.0]`, obs `{"hand_pos": "[0.074 0.685 0.064]", "puck_pos": "[0.072 0.689 0.019]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
  - G2: "The hand is 0.019 away from the position you sent."
  - G1: "The hand is 0.019 away from the position you sent."

#### T8. Hand far to the side and behind the object (silent); goal reading in scientific notation

Source: s2-27b-push-8294, label A, seed 44077, steps 1-1, verbatim.

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[-0.086  0.66   0.02 ]", "goal_pos": "[-4.880e-04  8.908e-01  1.987e-02]"}`
- t = 1, action `[0.0, 0.6, 0.05, 0.0]`, obs `{"hand_pos": "[0.001 0.605 0.066]", "puck_pos": "[-0.086  0.66   0.019]", "goal_pos": "[-4.880e-04  8.908e-01  1.987e-02]"}`
  - G2: "The hand is 0.017 away from the position you sent."
  - G1: "The hand is 0.017 away from the position you sent."

#### T9. Pick-place: the reading gripper_distance_apart is present, so G2 equals G1

Source: s1-27b-pp-8279, label A2, seed 14069, steps 1-2, verbatim.

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "gripper_distance_apart": "1.000", "puck_pos": "[-0.043  0.647  0.02 ]", "puck_rot": "[0. 0. 0. 1.]", "goal_pos": "[-0.045  0.829  0.267]", "_prev_obs": "[ 0.006  0.6    0.194  1.    -0.043  0.647  0.02   0.     0.     0.\n  1.     0.     0.     0.     0.     0.     0.     0.   ]"}`
- t = 1, action `[-0.043, 0.647, 0.02, 1.0]`, obs `{"hand_pos": "[-0.036  0.644  0.08 ]", "gripper_distance_apart": "0.287", "puck_pos": "[-0.042  0.649  0.015]", "puck_rot": "[-6.345e-04  1.478e-04  5.417e-03  1.000e+00]", "goal_pos": "[-0.045  0.829  0.267]", "_prev_obs": "[-3.619e-02  6.432e-01  7.919e-02  2.820e-01 -4.231e-02  6.490e-01\n  1.518e-02  3.178e-04 -3.412e-05  4.587e-03  1.000e+00  0.000e+00\n  0.000e+00  0.000e+00  0.000e+00  0.000e+00  0.000e+00  0.000e+00]"}`
  - G2: "The fingers are closed with nothing between them (gripper reading 0.287). The object moved 0.005 since the start; its distance to the goal went from 0.307 to 0.310. The hand is 0.060 away from the position you sent."
  - G1: "The fingers are closed with nothing between them (gripper reading 0.287). The object moved 0.005 since the start; its distance to the goal went from 0.307 to 0.310. The hand is 0.060 away from the position you sent."
- t = 2, action `[-0.045, 0.829, 0.267, 1.0]`, obs `{"hand_pos": "[-0.044  0.78   0.211]", "gripper_distance_apart": "0.297", "puck_pos": "[-0.054  0.702  0.027]", "puck_rot": "[ 0.839  0.164  0.008 -0.518]", "goal_pos": "[-0.045  0.829  0.267]", "_prev_obs": "[-0.044  0.775  0.202  0.297 -0.053  0.7    0.026  0.826  0.161  0.007\n -0.54   0.     0.     0.     0.     0.     0.     0.   ]"}`
  - G2: "The object moved 0.056 with the last action; its distance to the goal went from 0.310 to 0.272. The hand is 0.074 away from the position you sent."
  - G1: "The object moved 0.056 with the last action; its distance to the goal went from 0.310 to 0.272. The hand is 0.074 away from the position you sent."

#### R1. Hand 0.039 beyond the object (d = 39.18 thousandths): silent

Source: s1-27b-push-8280, label C, seed 14042, step 16, re-based (observation of step 15 is obs0).

- obs0: `{"hand_pos": "[-0.128  0.698  0.05 ]", "puck_pos": "[-0.11  0.7   0.02]", "goal_pos": "[0.08  0.886 0.02 ]"}`
- t = 1, action `[-0.05, 0.7, 0.05, 0.0]`, obs `{"hand_pos": "[-0.056  0.702  0.049]", "puck_pos": "[-0.109  0.7    0.02 ]", "goal_pos": "[0.08  0.886 0.02 ]"}`
  - G2: ""
  - G1: ""

#### R2. d = 39.99 thousandths: still silent although it would print 0.040

Source: s1-27b-push-8280, label C, seed 14042, step 25, re-based (observation of step 24 is obs0).

- obs0: `{"hand_pos": "[-0.087  0.698  0.051]", "puck_pos": "[-0.11  0.7   0.02]", "goal_pos": "[0.08  0.886 0.02 ]"}`
- t = 1, action `[-0.05, 0.7, 0.05, 0.0]`, obs `{"hand_pos": "[-0.056  0.702  0.049]", "puck_pos": "[-0.11  0.7   0.02]", "goal_pos": "[0.08  0.886 0.02 ]"}`
  - G2: ""
  - G1: ""

#### R3. d = 40.35 thousandths: fires, prints 0.040

Source: s1-27b-push-8280, label B, seed 14058, step 5, re-based (observation of step 4 is obs0).

- obs0: `{"hand_pos": "[-0.021  0.834  0.073]", "puck_pos": "[-0.036  0.814  0.019]", "goal_pos": "[0.004 0.872 0.02 ]"}`
- t = 1, action `[0.0, 0.872, 0.05, 0.0]`, obs `{"hand_pos": "[-0.002  0.865  0.079]", "puck_pos": "[-0.032  0.838  0.021]", "goal_pos": "[0.004 0.872 0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.040 beyond the object, on the goal's side. The object moved 0.024 since the start; its distance to the goal went from 0.070 to 0.050. The hand is 0.030 away from the position you sent."
  - G1: "The object moved 0.024 since the start; its distance to the goal went from 0.070 to 0.050. The hand is 0.030 away from the position you sent."

#### R4. d = 40.25 thousandths, nothing else to say

Source: s1-27b-push-8280, label C, seed 14057, step 25, re-based (observation of step 24 is obs0).

- obs0: `{"hand_pos": "[0.03  0.719 0.05 ]", "puck_pos": "[-0.018  0.673  0.019]", "goal_pos": "[0.031 0.83  0.02 ]"}`
- t = 1, action `[0.03, 0.7, 0.05, 0.0]`, obs `{"hand_pos": "[0.03 0.7  0.05]", "puck_pos": "[-0.02   0.674  0.019]", "goal_pos": "[0.031 0.83  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.040 beyond the object, on the goal's side."
  - G1: ""

#### R5. Numpy prints 0. for a zero coordinate

Source: s2-27b-push-8294, label B, seed 44047, step 14, re-based (observation of step 13 is obs0).

- obs0: `{"hand_pos": "[-0.018  0.418  0.05 ]", "puck_pos": "[0.001 0.366 0.02 ]", "goal_pos": "[-0.036  0.843  0.02 ]"}`
- t = 1, action `[-0.02, 0.34, 0.05, 0.0]`, obs `{"hand_pos": "[-0.02   0.402  0.048]", "puck_pos": "[0.    0.351 0.02 ]", "goal_pos": "[-0.036  0.843  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.052 beyond the object, on the goal's side. The object moved 0.015 since the start; its distance to the goal went from 0.478 to 0.493. The hand is 0.062 away from the position you sent."
  - G1: "The object moved 0.015 since the start; its distance to the goal went from 0.478 to 0.493. The hand is 0.062 away from the position you sent."

#### R6. Scientific notation in goal_pos and hand_pos

Source: s2-27b-push-8294, label C, seed 44077, step 6, re-based (observation of step 5 is obs0).

- obs0: `{"hand_pos": "[-0.001  0.832  0.071]", "puck_pos": "[-0.025  0.811  0.021]", "goal_pos": "[-4.880e-04  8.908e-01  1.987e-02]"}`
- t = 1, action `[0.0, 0.89, 0.046, 0.0]`, obs `{"hand_pos": "[3.707e-05 8.719e-01 8.364e-02]", "puck_pos": "[-0.031  0.847  0.02 ]", "goal_pos": "[-4.880e-04  8.908e-01  1.987e-02]"}`
  - G2: "The object moved 0.037 since the start; its distance to the goal went from 0.084 to 0.054. The hand is 0.042 away from the position you sent."
  - G1: "The object moved 0.037 since the start; its distance to the goal went from 0.084 to 0.054. The hand is 0.042 away from the position you sent."

#### R7. Hand far to the side of the object-goal line but far beyond the object

Source: s1-27b-push-8280, label A2, seed 14045, step 11, re-based (observation of step 10 is obs0).

- obs0: `{"hand_pos": "[2.531e-05 8.470e-01 6.493e-02]", "puck_pos": "[-0.05   0.612  0.019]", "goal_pos": "[0.087 0.838 0.02 ]"}`
- t = 1, action `[0.0, 0.86, 0.02, 0.0]`, obs `{"hand_pos": "[1.626e-05 8.557e-01 6.961e-02]", "puck_pos": "[-0.05   0.612  0.019]", "goal_pos": "[0.087 0.838 0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.235 beyond the object, on the goal's side. The hand is 0.050 away from the position you sent."
  - G1: "The hand is 0.050 away from the position you sent."

#### B1. d = 39.009: silent

Source: edited: obs0 = real start observation of s2-27b-push-8294 seed 44040; hand_pos of obs1 replaced.

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
- t = 1, action `[0.047, 0.719, 0.194, 0.0]`, obs `{"hand_pos": "[0.047 0.719 0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
  - G2: ""
  - G1: ""

#### B2. d = 39.62: silent (the printed number would be 0.040)

Source: edited: obs0 = real start observation of s2-27b-push-8294 seed 44040; hand_pos of obs1 replaced.

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
- t = 1, action `[0.045, 0.718, 0.194, 0.0]`, obs `{"hand_pos": "[0.045 0.718 0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
  - G2: ""
  - G1: ""

#### B3. d = 39.997: silent

Source: edited: obs0 = real start observation of s2-27b-push-8294 seed 44040; hand_pos of obs1 replaced.

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
- t = 1, action `[0.051, 0.724, 0.194, 0.0]`, obs `{"hand_pos": "[0.051 0.724 0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
  - G2: ""
  - G1: ""

#### B4. d = 40.009: fires, prints 0.040

Source: edited: obs0 = real start observation of s2-27b-push-8294 seed 44040; hand_pos of obs1 replaced.

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
- t = 1, action `[0.063, 0.735, 0.194, 0.0]`, obs `{"hand_pos": "[0.063 0.735 0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.040 beyond the object, on the goal's side."
  - G1: ""

#### B5. d = 40.36: fires, prints 0.040

Source: edited: obs0 = real start observation of s2-27b-push-8294 seed 44040; hand_pos of obs1 replaced.

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
- t = 1, action `[0.045, 0.719, 0.194, 0.0]`, obs `{"hand_pos": "[0.045 0.719 0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.040 beyond the object, on the goal's side."
  - G1: ""

#### B6. d = 41.03: fires, prints 0.041

Source: edited: obs0 = real start observation of s2-27b-push-8294 seed 44040; hand_pos of obs1 replaced.

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
- t = 1, action `[0.044, 0.719, 0.194, 0.0]`, obs `{"hand_pos": "[0.044 0.719 0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.041 beyond the object, on the goal's side."
  - G1: ""

#### C1. Exactly 0.040 along the line (integer test p*p = 1600*L2 holds with equality): fires

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
- t = 1, action `[0.072, 0.739, 0.194, 0.0]`, obs `{"hand_pos": "[0.072 0.739 0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.040 beyond the object, on the goal's side."
  - G1: ""

#### C2. 0.0392 along the line: silent

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
- t = 1, action `[0.072, 0.738, 0.194, 0.0]`, obs `{"hand_pos": "[0.072 0.738 0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
  - G2: ""
  - G1: ""

#### C3. 0.060 along the line, 0.150 to the side: fires (the side offset is ignored)

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
- t = 1, action `[0.156, 0.827, 0.194, 0.0]`, obs `{"hand_pos": "[0.156 0.827 0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.060 beyond the object, on the goal's side."
  - G1: ""

#### C4. 0.060 along the line, hand at z = 0.400: fires (height is ignored)

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
- t = 1, action `[0.036, 0.737, 0.4, 0.0]`, obs `{"hand_pos": "[0.036 0.737 0.400]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.060 beyond the object, on the goal's side."
  - G1: ""

#### C5. Hand 0.060 behind the object: silent

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
- t = 1, action `[0.108, 0.641, 0.194, 0.0]`, obs `{"hand_pos": "[0.108 0.641 0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
  - G2: ""
  - G1: ""

#### C6. Hand exactly beside the object (0.100 to the side): silent

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
- t = 1, action `[0.152, 0.749, 0.194, 0.0]`, obs `{"hand_pos": "[0.152 0.749 0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
  - G2: ""
  - G1: ""

#### C7. Hand 0.300 beyond the object, past the goal: fires, prints 0.300

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
- t = 1, action `[-0.108, 0.929, 0.194, 0.0]`, obs `{"hand_pos": "[-0.108 0.929 0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.300 beyond the object, on the goal's side."
  - G1: ""

#### D1. Object 0.010 from the goal (L2 = 100), hand 0.040 beyond: fires

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[0.072 0.699 0.02 ]"}`
- t = 1, action `[0.072, 0.729, 0.194, 0.0]`, obs `{"hand_pos": "[0.072 0.729 0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[0.072 0.699 0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.040 beyond the object, on the goal's side."
  - G1: ""

#### D2. Object 0.009 from the goal (L2 = 81), hand 0.060 beyond: silent

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[0.072 0.698 0.02 ]"}`
- t = 1, action `[0.072, 0.749, 0.194, 0.0]`, obs `{"hand_pos": "[0.072 0.749 0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[0.072 0.698 0.02 ]"}`
  - G2: ""
  - G1: ""

#### D3. Object 0.0099 from the goal (L2 = 98): silent although d is 0.042

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[0.079 0.696 0.02 ]"}`
- t = 1, action `[0.102, 0.719, 0.194, 0.0]`, obs `{"hand_pos": "[0.102 0.719 0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[0.079 0.696 0.02 ]"}`
  - G2: ""
  - G1: ""

#### D4. Object on the goal (L2 = 0): silent

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[0.072 0.689 0.02 ]"}`
- t = 1, action `[0.072, 0.749, 0.194, 0.0]`, obs `{"hand_pos": "[0.072 0.749 0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[0.072 0.689 0.02 ]"}`
  - G2: ""
  - G1: ""

#### S1. Rounded positions decide: 0.5396 and 0.5004 are 0.540 and 0.500, so d = 0.040 exactly

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.000e+00 5.004e-01 2.000e-02]", "goal_pos": "[0.000e+00 9.004e-01 2.000e-02]"}`
- t = 1, action `[0.0, 0.5396, 0.194, 0.0]`, obs `{"hand_pos": "[0. 5.396e-01 1.940e-01]", "puck_pos": "[0.000e+00 5.004e-01 2.000e-02]", "goal_pos": "[0.000e+00 9.004e-01 2.000e-02]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.040 beyond the object, on the goal's side."
  - G1: ""

#### S2. Half away from zero: 5.395e-01 is 540, so d = 0.040 exactly

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.000e+00 5.004e-01 2.000e-02]", "goal_pos": "[0.000e+00 9.004e-01 2.000e-02]"}`
- t = 1, action `[0.0, 0.5395, 0.194, 0.0]`, obs `{"hand_pos": "[0. 5.395e-01 1.940e-01]", "puck_pos": "[0.000e+00 5.004e-01 2.000e-02]", "goal_pos": "[0.000e+00 9.004e-01 2.000e-02]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.040 beyond the object, on the goal's side."
  - G1: ""

#### S3. 5.394e-01 is 539, so d = 0.039: silent

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.000e+00 5.004e-01 2.000e-02]", "goal_pos": "[0.000e+00 9.004e-01 2.000e-02]"}`
- t = 1, action `[0.0, 0.5394, 0.194, 0.0]`, obs `{"hand_pos": "[0. 5.394e-01 1.940e-01]", "puck_pos": "[0.000e+00 5.004e-01 2.000e-02]", "goal_pos": "[0.000e+00 9.004e-01 2.000e-02]"}`
  - G2: ""
  - G1: ""

#### A1. Random-action step (act is None): the sentence is still said

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
- t = 1, action `None` (random fallback), obs `{"hand_pos": "[0.044 0.719 0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.041 beyond the object, on the goal's side."
  - G1: ""

#### A2. gripper_distance_apart present: silent

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "gripper_distance_apart": "1.000", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
- t = 1, action `[0.044, 0.719, 0.194, 0.0]`, obs `{"hand_pos": "[0.044 0.719 0.194]", "gripper_distance_apart": "1.000", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
  - G2: ""
  - G1: ""

#### A3. Only the key gripper present: silent

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "gripper": "1.000", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
- t = 1, action `[0.044, 0.719, 0.194, 0.0]`, obs `{"hand_pos": "[0.044 0.719 0.194]", "gripper": "1.000", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
  - G2: ""
  - G1: ""

#### A4. gripper_distance_apart present but malformed (two numbers): the reading is missing, so the sentence is said

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
- t = 1, action `[0.044, 0.719, 0.194, 0.0]`, obs `{"hand_pos": "[0.044 0.719 0.194]", "gripper_distance_apart": "[1. 1.]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 0.041 beyond the object, on the goal's side."
  - G1: ""

#### M1. puck_pos missing: silent

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
- t = 1, action `[0.044, 0.719, 0.194, 0.0]`, obs `{"hand_pos": "[0.044 0.719 0.194]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
  - G2: ""
  - G1: ""

#### M2. goal_pos missing: silent

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
- t = 1, action `[0.044, 0.719, 0.194, 0.0]`, obs `{"hand_pos": "[0.044 0.719 0.194]", "puck_pos": "[0.072 0.689 0.02 ]"}`
  - G2: ""
  - G1: ""

#### M3. hand_pos missing: silent

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
- t = 1, action `[0.044, 0.719, 0.194, 0.0]`, obs `{"puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
  - G2: ""
  - G1: ""

#### M4. hand_pos with two numbers: silent

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
- t = 1, action `[0.044, 0.719, 0.194, 0.0]`, obs `{"hand_pos": "[0.044 0.719]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}`
  - G2: ""
  - G1: ""

#### H1. Very large coordinate: the number is printed in full

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
- t = 1, action `[-123400.0, 0.6, 0.194, 0.0]`, obs `{"hand_pos": "[-1.234e+05 6.000e-01 1.940e-01]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
  - G2: "Measured along the straight line from the object to the goal in (x, y), the hand is 74039.972 beyond the object, on the goal's side."
  - G1: ""

#### H2. Absurdly large coordinate: the 110 cap removes the new sentence, PUSH is kept

Source: edited (synthetic positions; layout of the logged observations). The expected strings were computed
with a throw-away reference (`next-batch/g2-build/spec-review-rule/mine.py`, written from G2-3 and using the
helpers of the frozen `llf_eval/g1.py`; the G1 column is the frozen G1). With the hand coordinate
`-1.234e+54` instead of `-1.234e+55` the printed number has a 54-digit integer part and both sentences are
kept; at `-1.234e+55` the integer part has 55 digits, the joined text of PUSH and BEYOND has a token measure
above 110 and BEYOND, the last sentence, is removed.

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
- t = 1, action `[-1.234e+55, 0.6, 0.194, 1.0]`, obs `{"hand_pos": "[-1.234e+55 6.000e-01 1.940e-01]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
  - G2: "Your last action sent a closing gripper value."
  - G1: "Your last action sent a closing gripper value."

#### K1. First closing action, hand beyond the object: PUSH, then the new sentence

Source: edited (synthetic positions; layout of the logged observations).

- obs0: `{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
- t = 1, action `[0.072, 0.739, 0.046, 1.0]`, obs `{"hand_pos": "[0.072 0.739 0.046]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.048  0.849  0.02 ]"}`
  - G2: "Your last action sent a closing gripper value. Measured along the straight line from the object to the goal in (x, y), the hand is 0.040 beyond the object, on the goal's side."
  - G1: "Your last action sent a closing gripper value."

## G2-11. Offline reference numbers (a throw-away reference implementation, run on the raw records)

These numbers came from a short reference script written from this specification and kept outside the
code tree (`next-batch/g2-build/spec-scratch/`); the production program and the checker must reproduce
them in the replay (the plan's section 4 table is then replaced by the replay result).

- On the 160 logged 27B Push episodes of labels B and C (stage 1 job 8280, stage 2 job 8294), counting the
  steps 1 to T-1 of each episode (the sentences the agent could read; the last step of an episode is left
  out): the BEYOND sentence appears at least once in 31/35 B failures, 3/45 B successes, 30/30 C failures
  and 6/50 C successes. In the C records it fires at 517 steps; at 27 of them G1 already returns three
  sentences. G2's three-sentence limit removes HOBJ at 25 of the 517 steps and STUCK at 2, and the 110 cap
  at none; the largest token measure of a G2 output on those steps is 106 and the largest real token
  count with the Qwen3.8-27B-FP8 tokenizer is 91.
- With the last step included, the B and C records give 1165 firing steps in 2473 steps.
- On every step of the Pick-place records of jobs 8279 and 8293 (3022 steps, all labels) G2 equals G1
  (0 differences); on the 160 Push episodes of labels B and C, every step at which BEYOND is not kept has the same output as
  G1 (0 differences). The statement is for these 160 episodes only: in the other Push cells of job 8280 one
  step differs although BEYOND is not kept at it (label A2, file `g4.jsonl`, episode seed 14060, step 14): an
  earlier BEYOND displaced a STUCK sentence, so G2's STUCK state differs and G2 adds "The hand's height has
  stopped at 0.046, above the z = 0.040 you sent." that the G1 run omits. This is the second consequence of
  G2-7 (found by the reviewer's replay; re-run by the author of this file on the same records).
- Cross-check of the integer rule of G2-3 against 80-digit Decimal arithmetic (`d = p / sqrt(L2)` compared
  with 40, rounded half up) on all 17,440 observations (start observations and steps) of the raw records of the five
  jobs that have the three fields (8,119 of them fire) and on 300,000 random positions (object to goal distances from 0.001 to 100): no
  difference.
- No random-action step occurs in the Push records; the random-action behaviour is only specified and
  shown in example A1.

## G2-12. Tests that must exist

Both programs (`llf_eval/g2.py` and `checker/g2_check.py`) must give identical output (exact string
equality of the joined text) on every case, each case must contain at least one step with a sentence, and
cases with an expected output must also match it.

1. Part II is byte for byte the content of `G1-SPEC.md`.
2. Every example of G2-10, as listed (expected strings copied from this file).
3. The inherited cases of G1 section 10, with expected outputs recomputed where an observation without a
   reading field now fires BEYOND (a hand observation without `gripper_distance_apart` and a hand 0.040 or
   more ahead of the object toward the goal).
4. Boundary cases in integers: p*p = 1600*L2 (fires) and p*p = 1600*L2 - 1 (silent); L2 = 99, 100, 101;
   p = 0; p < 0 with p*p large; hand exactly on the object; hand on the goal; object on the goal.
5. The rounding and parsing cases of G2-2 (`0.`, `-0.`, `.5`, `1.987e-02`, `-3.263e-04`, `5.395e-01`,
   `5.394e-01`), a field with two or four numbers, a non-string field value.
6. The activation cases: `gripper_distance_apart` present, only `gripper` present, a malformed
   `gripper_distance_apart`, no reading at all.
7. Position and limits: BEYOND second after PUSH; BEYOND first when rule 1 is silent; three G1 sentences
   plus BEYOND (the last is removed); a case in which the 110 cap removes the third sentence; a case in
   which the cap would remove BEYOND's successor and the state of the removed sentence is unchanged; the cap
   removing BEYOND itself: PUSH followed by BEYOND with a 54-digit integer part (kept) and with a 55-digit
   one (BEYOND removed, example H2), and BEYOND alone with a 67-digit integer part (kept) and with a
   68-digit one (empty output).
8. Step 0 and `reset`: no output, bad JSON raises `G2Error`; `step` before `reset` raises `G2Error`; every
   error of G1 section 10 raises `G2Error` (repr starts with `G2Error(`); `G2Error` is not a `G1Error`; a
   number the 1000-digit context cannot convert (`1e999999` and `1e1000` in `hand_pos`, `puck_pos` and
   `goal_pos`) raises `G2Error` in the program and `ExpectedError` in the checker, while `1e990` is read
   without error.
9. LLF-Bench feedback replaced by arbitrary text: identical output.
10. Property tests: on random positions the integer rule equals the Decimal rule of G2-11; on every Pick-place
    record G2 equals G1; on a random Push-like observation sequence with the hand always behind the object,
    G2 equals G1.
11. Replays (exit status 1 on any difference): G2 and the checker on every Push and Pick-place record of
    the finished batch (jobs 8279, 8280, 8293, 8294, 8295, and jobs 8220 and 8219 where their records are
    available) and on the pilot records, zero differences, exact text.
12. The length enumeration of `distill/g1_length.py` extended with BEYOND: every ordered combination of up to
    three sentences including BEYOND, numbers in their longest printed forms; the measure is at least
    the real token count with both tokenizers and every kept output has at most 110 real tokens.

## G2-13. Choices made by this file where the plan is silent

1. The sentence is the plan's draft string, unchanged (the plan asks for the exact string at the
   specification stage; the draft is the least departure).
2. The activation condition is G1's "x is missing at step t", so a present-but-malformed reading counts as
   missing (the plan says "no `gripper_distance_apart` and no `gripper` field" and "the same condition as
   G1's PUSH sentence"; on the logged records the two readings of it agree).
3. The sentence is produced also on random-action steps (the plan does not say; it reads only the
   observation, as G1's object rule does).
4. The printed number is the nearest thousandth of `d` (half up, no tie can occur) and never below 0.040;
   the decision uses the exact integer inequality before rounding.
5. The object-to-goal limit is strict on the silent side: 0.010 exactly speaks, anything smaller is silent.
6. A new error class `g2_error` and an own `G2Error` class, not a subclass of `G1Error`.
7. The sentence has no state (the plan: "every step where the condition holds").

## Part II. G1-SPEC (revision 4), copied byte for byte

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
