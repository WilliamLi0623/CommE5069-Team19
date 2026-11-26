# LLF-Bench Assembly experiment runbook

This pilot evaluates a frozen local student on matched Assembly seeds. It records raw and executed
actions, visible feedback, task outcomes, and native frames when enabled. The metrics distinguish
student-generated actions from evaluator-side postprocessing. Raw traces, media, credentials, and
model files stay in ignored directories.

## Install and verify

Run from the repository root in Linux or WSL. The environment pins LLF-Bench, MetaWorld, MuJoCo,
and their dependencies. EGL is used for headless rendering.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --no-deps -r scripts/assembly/requirements.txt
uv pip check --python .venv/bin/python
export PYTHONPATH=scripts/assembly MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m unittest discover -s scripts/assembly/tests -v
.venv/bin/python scripts/assembly/phase0.py runs/assembly-smoke --limit 1
```

The Phase 0 smoke run uses one training seed. For the declared training set and feedback contract
audit, use fresh output directories:

```bash
.venv/bin/python scripts/assembly/phase0.py runs/assembly-phase0
.venv/bin/python scripts/assembly/check_assembly.py runs/assembly-contract \
  --phase0 runs/assembly-phase0/transitions.jsonl
```

## Start the local student

The following example uses the evaluated llama.cpp build `4577932fa` and GPT-OSS 20B MXFP4 GGUF.
Use the checkpoint available to you and report its SHA-256. Harmony prefill constrains the response
to action text in the final channel. Other model chat templates can use the runner without the
Harmony option.

```bash
llama-server -m /path/to/gpt-oss-20b-mxfp4.gguf --host 127.0.0.1 --port 18951 \
  --alias gpt-oss-20b-mxfp4 --ctx-size 8192 --parallel 1 --gpu-layers 99 --jinja --no-webui
```

In a second shell with the same environment variables, use the recorded model arguments and
the [split manifest](../../configs/assembly/manifest.json). A matched workspace pilot:

```bash
run_assembly() {
  .venv/bin/python scripts/assembly/pilot.py "$@" \
    --port 18951 --model gpt-oss-20b-mxfp4 \
    --model-sha256 27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901 \
    --server-version 4577932fa --split phase1_dev --seeds 12 13 14 \
    --faults empty_close --vector-output --latest-feedback-field --harmony-prefill \
    --system-prompt-file configs/assembly/structured-prompt.txt --post-reopen --frame-every 2
}
run_assembly runs/post-reopen-grasp --arms B3-box B3-workspace
run_assembly runs/post-reopen-grasp-cue --arms B3-workspace L3-workspace
run_assembly runs/post-reopen-grasp-intervene --arms B3-workspace L3-workspace L3I-workspace
.venv/bin/python scripts/assembly/verify_post_reopen.py runs/post-reopen-grasp-intervene
.venv/bin/python scripts/assembly/measure.py runs/post-reopen-grasp-intervene
```

Box and workspace use the same action grammar. Workspace arms clip XYZ after parsing, before the
simulator receives the action. B3 renders a diagnosis from visible state categories. L3 adds a
qualitative cue in the open-near state. L3I is an evaluator reference and overrides grip and Z in
the half-closed-near state. Distinguish its lift rate from an unassisted student rate. The
`info.grasp_success` flag is a reward proxy; direct dual-pad contact has its own recorded field.

## Run frozen-state probes

The rising and reopening probes replay a prefix and verify the physical start before trying
different feedback. They use a single inference slot and the same frozen student within each set
of arms. If the required entering state does not appear in a regenerated source trajectory, report
that case as unavailable before evaluating the candidate. Development seed counts are a
decision gate for this pilot.

The reopening probe uses the unassisted L3 arm from the three-arm intervention run:

```bash
.venv/bin/python scripts/assembly/probe_reopen_trap.py runs/post-reopen-grasp-intervene \
  runs/reopen-after-early-close-probe
.venv/bin/python scripts/assembly/audit_reopen_trap.py runs/reopen-after-early-close-probe
```

For the lift probe, build a categorical summary from Phase 0 training transitions. A teacher call
uses one validated rule and a fixed sentence catalogue. Supply ADC locally for Vertex. The
Developer API option reads an API key from the environment. Use `--prepare-only` to review a request
without sending it. The teacher is never queried by the student runner.

```bash
.venv/bin/python scripts/assembly/build_rise_training_summary.py runs/assembly-phase0/transitions.jsonl \
  runs/rise-cue-training-audit.json
uv pip install --python .venv/bin/python 'google-auth[requests]==2.63.1'
.venv/bin/python scripts/assembly/synthesize.py runs/hydrogen-rise-candidate \
  --rise-audit runs/rise-cue-training-audit.json --vertex-project "$VERTEX_PROJECT" \
  --model gemini-4-hydrogen --thinking-level low --max-output-tokens 1536
.venv/bin/python scripts/assembly/probe_synthesized_lift.py runs/post-reopen-grasp-cue \
  runs/hydrogen-rise-candidate runs/vertex-rise-cue-probe
.venv/bin/python scripts/assembly/audit_synthesized_lift.py runs/vertex-rise-cue-probe \
  runs/hydrogen-rise-candidate
```

The run configs record the prompt, seed, checkpoint hash, transport settings, and source commit.
Use the manifest's reserved seeds after freezing the method. Keep development probes and
evaluator interventions labeled in results.
