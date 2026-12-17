# MT3 / MT10 Iterative `vLLM + LoRA GRPO/RLOO` Pipeline

Self-contained reinforcement learning pipeline comparing **Old Env (`none` / optional `hn`)** vs **New Env (`facts`, `feedback_mw_gen1.py`)** on LLF-Bench Meta-World `MT3` and `MT10`.

## Fairness & Anti-Leakage Design
- **Why Old Env does NOT use LLF-Bench `original` (`fp`)**: LLF-Bench's default `fp` mode leaks the scripted expert's 3D target coordinates (`you should go to [x, y, z]`) on `>99%` of steps.
  - **Old Env (`--env-mode none`)**: Native Meta-World instruction + numeric observation + scalar step reward (`fb=None`), matching all closed-source (`Claude Opus 5.5`, `GPT-5.4-nano`, `Gemini 4 Carbon`) and open-weight `Gen-0 none` baselines.
  - **Old Env Optional (`--env-mode hn`)**: Native instruction + LLF-Bench non-oracle `feedback_type=['r','hp','hn']` (runtime-checked for zero coordinate leakage).
  - **New Env (`--env-mode facts`)**: `feedback_mw_gen1.py` (`sha256[:12] = 5356fb6a3d51`) structured stage & physical state facts (`level=facts`), runtime-checked for zero action coordinates and zero imperative `Next:` directions.
- **Disjoint Train vs Held-Out Layout Pools**:
  - Training rollouts run on `TRAIN_LAYOUTS = 1000` (`40` distinct layouts, `6` sampled per task per iteration × `G = 6` rollouts/group, deterministic schedule shared identically across Old Env and New Env).
  - Greedy evaluations (`temperature = 0.0`) run at every iteration `k = 0..K` on `EVAL_LAYOUTS = 0` using the `20` canonical distinct `BED_SEEDS` (`401, 403..421` -> `60` episodes on `MT3`, `200` episodes on `MT10`).
- **Identical Scalar Return**: Both arms optimize the exact same episode return formula based solely on `info["success"]`, step count, Meta-World scalar reward, and invalid-reply penalty.
- **Length-Unbiased Episodic GRPO/RLOO**: Each active episode receives total weight `1.0` across its selected turns (`w_{g,t} = 1 / n_steps_g`), preserving exact zero-sum group advantages (`sum_g sum_t w_{g,t} A_g = 0`) across short wins and 30-step failures while never positively reinforcing invalid syntax.

## Quick Commands (`watgpu`)
```bash
cd /u701/x366li/llf/team-learned-feedback/gen3_check/rl_rloo

# 1. Submit MT3 paired Old-Env (none) vs New-Env (facts) with Gemma-4-E4B-it (8 RL iterations):
bash submit_rl_mt3.sh

# 2. Scale to MT10 (10 tasks x 20 held-out layouts = 200 eval eps/iter):
SUITE=mt10 N_ITERS=8 TIME_LIMIT=06:00:00 bash submit_rl_mt3.sh

# 3. Run RLOO instead of GRPO, or switch base model (e4b | q17 | q4b | q9b):
ALGO=rloo MODEL_KEY=e4b bash submit_rl_mt3.sh

# 4. Aggregate learning curves & exact paired McNemar tests anytime:
python summarize_rl_curves.py --runs-root /u701/x366li/llf/team-learned-feedback/runs_rl

# 5. Full blind raw-JSONL dual-source audit + LaTeX/TikZ export (strict 0-mismatch gate):
python audit_rl_wave.py --wave llf8 --runs-root /u701/x366li/llf/team-learned-feedback/runs_rl --out-dir ./audit_llf8
python audit_rl_wave.py --wave mt3-ablations --runs-root /u701/x366li/llf/team-learned-feedback/runs_rl --out-dir ./audit_mt3_abl
```

## Pre-Built Wave Audit (`audit_rl_wave.py`)
`audit_rl_wave.py` independently recomputes every checkpoint solve count, step mean, token total, rollout group composition (`0/6` active, mixed, `6/6`), and `(task, seed)` outcome directly from raw `eval_episodes.jsonl`, `rollouts.jsonl`, and `train_update.json`, rejecting any discrepancy with `*_summary.json`, overlap between train/eval seeds or `layouts_pool`, or incomplete runs (unless `--allow-partial` is passed). It outputs `RL-<WAVE>-RESULTS.md`, `rl_<wave>_{curves,per_task,tests}.csv`, compact `rl_<wave>_summary.json`, and NeurIPS-ready `rl_<wave>_latex_snippets.tex`.
