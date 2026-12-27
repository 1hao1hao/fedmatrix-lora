#!/bin/bash
#SBATCH -J p2_budget_review
#SBATCH -p cpuXeon6458
#SBATCH --qos=normal
#SBATCH -A a_xmwang
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH -o logs/p2_budget_review_%A_%a.out
#SBATCH -e logs/p2_budget_review_%A_%a.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/.bashrc
source activate bjh_lora || conda activate bjh_lora
set -u
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_p2_budget_${SLURM_JOB_ID}"
counts=(6 9)
task="${SLURM_ARRAY_TASK_ID:?array task required}"
if (( task < 0 || task >= 2 )); then exit 2; fi
python -u scripts/analyze_matrix_granularity_p2.py --matrix-count "${counts[$task]}"
