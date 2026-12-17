---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section {
    background: #FFFFFF;
    color: #0F172A;
    font-family: "Inter", "Segoe UI", system-ui, sans-serif;
    padding: 44px 56px;
    font-size: 24px;
    line-height: 1.32;
  }
  section.alt {
    background: #F8FAFC;
  }
  section.lead {
    display: flex;
    flex-direction: column;
    justify-content: center;
  }
  .kicker {
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 10px;
  }
  h1 {
    font-size: 54px;
    font-weight: 500;
    line-height: 1.04;
    letter-spacing: -0.025em;
    margin: 0 0 18px 0;
    color: #0F172A;
  }
  h2 {
    font-size: 38px;
    font-weight: 500;
    line-height: 1.1;
    letter-spacing: -0.02em;
    margin: 0 0 18px 0;
    color: #0F172A;
  }
  .sub {
    font-size: 24px;
    color: #475569;
    margin-top: 4px;
  }
  .accent-slate .kicker, .accent-slate strong.hl { color: #475569; }
  .accent-vermilion .kicker, .accent-vermilion strong.hl { color: #C2410C; }
  .accent-blue .kicker, .accent-blue strong.hl { color: #0072B2; }
  .accent-emerald .kicker, .accent-emerald strong.hl { color: #047857; }
  .cols {
    display: grid;
    grid-template-columns: 1.1fr 0.9fr;
    gap: 28px;
    align-items: center;
  }
  .cols-even {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 28px;
    align-items: start;
  }
  .card {
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    padding: 18px 22px;
  }
  .big-stat {
    font-size: 68px;
    font-weight: 600;
    line-height: 1.0;
    letter-spacing: -0.03em;
    margin-bottom: 6px;
  }
  .stat-label {
    font-size: 18px;
    color: #475569;
  }
  .strip {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    margin-top: 14px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 19px;
    margin-top: 8px;
  }
  th, td {
    padding: 9px 12px;
    border-bottom: 1px solid #CBD5E1;
    text-align: left;
  }
  th {
    color: #475569;
    font-weight: 600;
    background: #F8FAFC;
  }
  tr.ours td {
    background: #ECFDF5;
    font-weight: 600;
  }
  ul {
    margin: 6px 0 0 0;
    padding-left: 22px;
  }
  li {
    margin-bottom: 10px;
  }
  code {
    font-family: "JetBrains Mono", Consolas, monospace;
    font-size: 0.88em;
    background: #F1F5F9;
    color: #0F172A;
    padding: 1px 6px;
    border-radius: 4px;
  }
  img {
    width: 100%;
    max-height: 410px;
    object-fit: contain;
    border-radius: 6px;
    border: 1px solid #E2E8F0;
    background: #FFFFFF;
  }
  .caption {
    font-size: 16px;
    color: #475569;
    margin-top: 6px;
  }
---

<!-- _class: lead accent-slate -->

<div class="kicker">NTU CommE5069 Reinforcement Learning &bull; Team 19</div>

# One Feedback Program, Three Uses

Oracle-Free Guidance, Zero-API Distillation, and Online GRPO in LLF-Bench Meta-World

<div class="sub">12/24 Final Presentation &bull; 5-Minute Talk</div>

<!--
Slide 1 (0:00 to 0:25). Welcome the audience and deliver the thesis in one sentence before advancing. We show that one self-play calibrated Python program replaces oracle-leaking environment critiques across prompting, distillation, and online RL. Scan the room briefly before moving to the benchmark flaw.
-->

---

<!-- _class: alt accent-vermilion -->

<div class="kicker">01 &bull; The Benchmark Problem</div>

## Built-in Meta-World feedback leaks target actions

<div class="cols-even">
  <div class="card">
    <div class="big-stat" style="color:#C2410C;">99.2%–99.8%</div>
    <div class="stat-label">of audited built-in feedback steps disclose the scripted expert's 3D target action vector (26,405 steps, 12 tasks, 4 models)</div>
  </div>
  <div class="card">
    <div class="big-stat" style="color:#475569;">26.9% / 27.0%</div>
    <div class="stat-label">untrained open-weight solve rates without feedback (145 and 146 of 540 episodes on 27 external tasks)</div>
  </div>
</div>

- **Broken signal:** Default `fp` feedback reduces control to action copying; stripping feedback leaves compact open-weight agents stuck near floor.
- **Open question:** Can oracle-free verbal state teach real control?

<!--
Slide 2 (0:25 to 1:05). Pause on the two numbers side by side so the contrast lands. Explain that built-in critiques in LLF-Bench Meta-World state exact action vectors over 99 percent of the time, while removing them drops 4B and 9B models to roughly one-quarter solved. Transition cleanly: so we replaced the oracle with one deterministic program.
-->

---

<!-- _class: accent-blue -->

<div class="kicker">02 &bull; Our Oracle-Free Scaffold</div>

## One self-played program, three nested levels

- **Self-play calibration:** `feedback_mw.py` pairs 8 manipulation-family state machines with 50 per-task JSONs fitted from 96,101 CPU play episodes (zero scripted experts).
- **Standalone sanity (50 tasks):** Solves **925/1,000** clean (**914** without `obj_to_target`) vs. &le;790 for `t=0` open-loop planning and &le;744 for blind `Claude Opus 5.5` synthesis.

| Level | Prompt Content (Zero Expert Actions in Levels 1–2) | Downstream Use |
| :--- | :--- | :--- |
| **Facts** | Spatial stage, signed offsets, contact formulas, stall warnings | Use 1 prompting & Use 3 GRPO |
| **Direction** | Facts + imperative move vector `dx, dy, dz` | Monotonic benchmark scaling |
| **Action** | Direction + suggested `[x, y, z, g]` action vector | Use 2 LoRA teacher (0 API cost) |

<!--
Slide 3 (1:05 to 1:50). Emphasize how a single module serves all three uses without ever touching Meta-World's scripted expert. Highlight two key controls: open-loop surrogates fail on curved hinges and hidden goals, and deleting `info['obj_to_target']` at runtime still keeps 914 of 1,000 solves. Advance to Use 1.
-->

---

<!-- _class: alt accent-blue -->

<div class="kicker">03 &bull; Use 1: In-Context Guidance</div>

## Targeted revisions help, but wording flips by model

<div class="cols">
  <div>
    <img src="assets/fig1_old_vs_new_bars.png" alt="27-task and MT10 Old vs New Env bar chart">
    <div class="caption">Each model analyzed separately on 27 external tasks (540 paired episodes) and paired MT10 probes.</div>
  </div>
  <div>
    <ul>
      <li><strong>Failure-driven <code>Gen-1</code>:</strong> Signed axis offsets and anti-repeat prompts cut repetition on <code>Qwen3.8-27B</code> (45.6% &rarr; 17.2%) and lift solves <strong>236 &rarr; 350/540</strong> (<code>p=0.0011</code>).</li>
      <li><strong>32 fresh layouts:</strong> Established gains on 3/5 open-weight models (<code>9B</code>, <code>14B</code>, <code>27B</code>).</li>
      <li><strong>Sentence flip caveat:</strong> Reversing one line (<code>Gen-3</code>) inverts tasks across models (<code>&rho;=-0.497</code>); per-model family selection (<code>Gen-4</code>) gains on <code>9B</code> (<strong>218 &rarr; 252</strong>, <code>p_Holm=0.00049</code>).</li>
    </ul>
  </div>
</div>

<!--
Slide 4 (1:50 to 2:35). Walk through panel (a) first: `Gen-1` establishes strong gains on `27B` and cuts repeated actions sharply, and in panel (b) 4 of 5 commercial flash/low API models solve more MT10 tasks while 5 of 5 use fewer steps. Be candid about `Gen-3` sensitivity: wording gains are real but model-dependent, motivating weight updates in Uses 2 and 3.
-->

---

<!-- _class: accent-emerald -->

<div class="kicker">04 &bull; Use 2: Zero-API Distillation</div>

## Program rollouts distill no-text students at 1/6 tokens

| Student / Teacher Policy (Evaluated With No Text Unless Noted) | `E4B` (/540) | `9B` (/540) | Eval Tokens |
| :--- | :---: | :---: | :---: |
| Untrained baseline (`none`) | 145 | 146 | 27.7M / 28.2M |
| Untrained + `Gen-1` facts (with test text) | 165 | 235 | 58.9M / 49.5M |
| LoRA student: `8`-task expert (315 demos) | 205 | 227 | 21.4M / 21.0M |
| LoRA student: `27B + Gen-1` teacher (395 demos) | 238 | 259 | 19.4M / 19.7M |
| LoRA student: `Claude Opus 5.5` teacher (604 demos, no program) | 363 | 366 | 11.0M / 11.0M |
| <strong class="hl">LoRA student: Program teacher (640 demos, 0 API cost)</strong> | <strong>399</strong> | <strong>433</strong> | <strong>9.8M / 7.8M</strong> |

- **Spatial generalization (`>= 50 mm`):** Solves **76.5%** (`E4B`) and **83.8%** (`9B`) far from any train start; beats `Opus` point totals by +36 / +67 (primary `T1 p_Holm=0.200, 0.103`).

<!--
Slide 5 (2:35 to 3:20). Point directly at the bottom two rows of the table. At zero API cost, our program teacher matches program-free `Claude Opus 5.5` distillation in primary task-level statistics while scoring 36 and 67 episodes higher, cutting test tokens to 0.16x-0.17x of `Gen-1`, and holding 76.5% to 83.8% solved at 50 mm or farther from training starts.
-->

---

<!-- _class: alt accent-emerald -->

<div class="kicker">05 &bull; Use 3: Online Episodic GRPO</div>

## In-context facts reaches 100% on MT3 in 324 episodes

<img src="assets/fig3_rl_efficiency_lines.png" alt="MT3 GRPO efficiency curves across Old Env and New Env">

<div class="strip">
  <div class="card">
    <strong>MT3 Peak &amp; Final (<code>E4B</code>)</strong><br>
    <code>facts</code>: 35 &rarr; <strong>60/60</strong> (it3) &rarr; <strong>53/60</strong> (it8)
  </div>
  <div class="card">
    <strong>Vs. Old Env After 864 Eps</strong><br>
    <code>hn</code>: 31/60 (<code>p=4.77e-7</code>); <code>none</code>: 26/60 (<code>1.49e-8</code>)
  </div>
  <div class="card">
    <strong>Clean LLF-8 Extension (Live)</strong><br>
    <code>facts</code>: 45 &rarr; <strong>116/160</strong> peak; <code>none</code>: 39 &rarr; 45 at it4
  </div>
</div>

<!--
Slide 6 (3:20 to 4:05). Show panel (b) and panel (c): with the exact same terminal-dominant return, `New Env (facts)` hits 100 percent on MT3 in just 3 iterations (324 rollouts) and uses 43.0M total tokens vs over 100M for both Old Env arms, which each solve pick-place at most 1 of 180 times. Mention that full 8-task Clean LLF-8 confirms the trend so far, with `new-facts` peaking at 116 of 160 while `old-none` sits at 45 of 160 at iter 4.
-->

---

<!-- _class: accent-vermilion -->

<div class="kicker">06 &bull; Mechanism &amp; Honest Scope</div>

## Structured exploration drives RL within clear limits

<div class="cols-even">
  <div class="card">
    <strong class="hl">Why GRPO Accelerates</strong>
    <ul>
      <li><strong>Active mixed groups:</strong> Eq. (1) terminal-dominant return yields <strong>50/144</strong> mixed-solve groups on <code>New-facts</code> vs. <strong>18–22</strong> in <code>Old Env</code>.</li>
      <li><strong>Zero-solve fallback:</strong> Dense progress breaks ties on 56–63/144 <code>0/6</code> Old groups where binary reward stalls.</li>
    </ul>
  </div>
  <div class="card">
    <strong class="hl">What Does Not Transfer</strong>
    <ul>
      <li><strong>No cross-task SFT jump:</strong> Uncovered <code>Excl-3</code> stays at <strong>0/60</strong> without test text.</li>
      <li><strong>Distribution mismatch:</strong> Appending unseen <code>Gen-1</code> text at test time drops SFT accuracy (<code>399&rarr;243</code>, <code>433&rarr;336</code>).</li>
      <li><strong>Scope limits:</strong> Use 3 uses single-seed GRPO with runtime <code>facts</code>; <code>GPT-6.3</code> &amp; <code>Carbon</code> APIs hit quotas.</li>
    </ul>
  </div>
</div>

<!--
Slide 7 (4:05 to 4:30). Honesty builds trust in a course talk. Briefly note why Eq. (1) works mechanistically, then state the boundaries plainly: no-text LoRA students do not extrapolate zero-shot to uncovered constant-start tasks, and seeing unexpected `Gen-1` strings at test time shifts step-1 actions off-manifold.
-->

---

<!-- _class: lead alt accent-slate -->

<div class="kicker">Takeaway &bull; Team 19</div>

# Build one calibrated program &mdash; then prompt, distill, or RL

- **Audit &amp; scaffold:** Replace &gt;99% oracle leaks with one self-played `facts/direction/action` channel (`925/1,000` clean).
- **Zero-API distillation:** Train compact no-text LoRA students scoring `399–433/540` at `0.16x–0.17x` tokens.
- **Online RL acceleration:** Turn `35->53/60` (`100%` peak) on `MT3` in half the tokens and extend cleanly to `LLF-8`.

<div class="sub">Code, raw-JSONL audits, &amp; NeurIPS report: <code>WilliamLi0623/CommE5069-Team19</code></div>

<!--
Slide 8 (4:30 to 4:45). Deliver the closing line cleanly without rushing, leaving 15 seconds of buffer inside the 5-minute slot for TA or professor questions. Thank the room and invite questions.
-->
