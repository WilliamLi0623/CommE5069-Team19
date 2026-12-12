#!/bin/bash
# Readiness check of results/learned-feedback-eval/gen2/EXTENSION-NEWTASKS.md: no GPU, no LLM.
# usage: sbatch newtasks_readiness.sbatch   (ROOT must hold the files named in newtasks_readiness.py, newtasks_bed.py,
# summarize_gen2.py and fresh_layout_seeds.py)
#SBATCH --job-name=tlf-newtasks-ready
#SBATCH --partition=ALL
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --exclude=gpu-6-vm
#SBATCH -o /u701/x366li/llf/team-learned-feedback/logs/%x-%j.out
#SBATCH -e /u701/x366li/llf/team-learned-feedback/logs/%x-%j.err

set -uo pipefail
source /opt/anaconda3/etc/profile.d/conda.sh
export MUJOCO_GL=egl
conda activate llf
ROOT=/u701/x366li/llf/team-learned-feedback
cd "$ROOT" || exit 2
mkdir -p "$ROOT/logs"
echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) on $(hostname) start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
sha256sum feedback_mw.py feedback_mw_gen1.py bench_programs.py check_levels.py mw_env.py mw_tasks.py newtasks_bed.py newtasks_readiness.py summarize_gen2.py fresh_layout_seeds.py | cut -c1-12,65-
python newtasks_readiness.py --workers "${SLURM_CPUS_PER_TASK:-4}"
rc=$?
echo "newtasks_readiness.py exit code $rc at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $rc
