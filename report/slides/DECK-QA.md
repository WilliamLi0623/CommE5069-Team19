# Presentation Story Spine & Step-8 QA Audit

Target talk: NTU CommE5069 Fall 2026 Final Presentation (12/24, 5-minute live slot in a bright university lecture room).

## Spine (Steps 1–2)
- **Once upon a time:** Interactive language-feedback benchmarks assumed agents learn physical control directly from step-by-step verbal critiques.
- **Every day:** Researchers compared prompting, SFT, and RL under built-in Meta-World feedback or stripped it completely into flat numeric-only states.
- **One day:** Auditing 26,405 built-in LLF-Bench steps revealed the critique explicitly states the scripted expert's target action on `99.19%–99.80%` of steps, while stripping it leaves `E4B`/`9B` models stuck near `27%`.
- **Because of that:** We built one deterministic self-play program (`feedback_mw.py`, 8 family plans + 50 JSONs from 96,101 CPU play episodes) with nested `facts`, `direction`, and `action` outputs (`925/1,000` standalone clean; `914/1,000` without `obj_to_target`).
- **Because of that:** Freezing `Gen-1 facts` helps in-context reasoning (`3/5` layout rule, `1/4` task rule; `27B`: `236->350/540`, `p=0.0011`), `action` rollouts distill no-text LoRA students at `1/6` test tokens (lead over `Opus` not established: `399, 433` vs `363, 366`), and `facts` accelerates single-seed GRPO (`Clean LLF-8`: `45->112/160`, strictly layout-disjoint `53/72` vs `22/72` `hn`, `20/72` `none`, `224.9M` tok; `MT3` 3 models: `53`/`60`/`47` vs `31`/`60`/`27` `hn`, `hint`-only `28->27/60`; `SFT->RL`: `123/160`, unmatched & near rerun noise).
- **Until finally:** Rather than tuning fragile prompt strings in isolation, calibrating one scripted-expert-free world program supports in-context control, cheap offline students, and sample-efficient online RL (with `Gen-S`/`Gen-O` paraphrase checks confirming surface wording alone does not drive the `Gen-1` effect).

- **Why this story:** Benchmark flaws distort all downstream claims unless fixed with one shared, auditable experimental backbone.
- **The position:** One self-play physical scaffold should sit underneath all three regimes (prompting, distillation, RL), rather than treating prompt engineering and policy learning as separate benchmarks.
- **The stakes:** Without removing the `>99%` coordinate leak and separating prompt lift from training signal, researchers mistake memorization or wording luck for policy improvement.
- **The ending (written first):** *"Build one calibrated program: prompt, distill, or RL."*

## Colour & Contrast Spec (Bright-Room Light Palette)
Measured programmatically using WCAG 2.1 relative luminance (`L` from linearized sRGB):
- Canvas: `#FFFFFF` (primary) and `#F8FAFC` (subtle alternating card/slide band).
- Primary body & headline text `#0F172A`: contrast **17.85:1** on `#FFFFFF`, **17.06:1** on `#F8FAFC`.
- Secondary/muted/caption `#475569`: contrast **7.58:1** on `#FFFFFF`, **7.24:1** on `#F8FAFC`.
- Highlight emerald `#047857`: contrast **5.48:1** on `#FFFFFF`, **5.24:1** on `#F8FAFC`.
- Highlight blue `#0072B2`: contrast **5.19:1** on `#FFFFFF`, **4.96:1** on `#F8FAFC`.
- Highlight vermilion `#C2410C`: contrast **5.18:1** on `#FFFFFF`, **4.95:1** on `#F8FAFC`.
- All smallest body/caption labels exceed the `4.5:1` WCAG AA floor.

## Slide-by-Slide QA Table (Step 8)

| # | Slide | 3-sec test | One message | Spine beat | Layout | Colour | Min Contrast |
|---|---|---|---|---|---|---|---|
| 1 | Title | pass | pass | Once upon a time | Full statement | Slate `#475569` | 7.58:1 (`sub`) |
| 2 | Built-in leak | pass | pass | Every day / One day | 2-card data contrast | Vermilion `#C2410C` | 4.95:1 (`stat`) |
| 3 | One program, 3 levels | pass | pass | Because of that (scaffold) | Bullets + 3-row table | Blue `#0072B2` | 5.19:1 (`kicker`) |
| 4 | Use 1 In-Context Facts | pass | pass | Because of that (Use 1) | Split chart + 3 bullets | Blue `#0072B2` | 4.96:1 (`kicker` on `#F8FAFC`) |
| 5 | Use 2 Distillation | pass | pass | Because of that (Use 2) | Clean comparison table | Emerald `#047857` | 5.48:1 (`hl`) |
| 6 | Use 3 Online GRPO | pass | pass | Because of that (Use 3) | Plot + 3-metric strip | Emerald `#047857` | 5.24:1 (`kicker` on `#F8FAFC`) |
| 7 | Mechanism & Limits | pass | pass | Honesty / opposite test | 2-column card compare | Vermilion `#C2410C` | 4.95:1 (`hl` on `#F8FAFC`) |
| 8 | Takeaway / Ending | pass | pass | Until finally | Big statement + 3-line recap | Slate `#475569` | 7.24:1 (`sub` on `#F8FAFC`) |

## Deck-Level Checks
- Every spine beat has a dedicated slide, and Slide 8 matches the ending written first.
- States a falsifiable position (calibrated physical scaffolding outperforms both oracle-leaking and uncalibrated regimes and compounds into online GRPO).
- Single consistent bright-room palette with section colour discipline (no arbitrary mid-section accent flips).
- Slide 8 recaps with one concise bullet per core Use (1/2/3).
- Presenter notes are placed in Marp `<!-- ... -->` comments at the bottom of every slide without leading `key: value` directives (`4:45` total talk timing).
- **Render verification status:** Rendered cleanly via `@marp-team/marp-cli --no-stdin --html` to local `c:\Users\William Li\Desktop\LLF-Feedback-Project\report\slides\final_5min_deck.html` (`167,373` bytes; updated dual-panel `fig3_rl_dual_panel.png` & existing assets staged, contrast ratios verified programmatically).
