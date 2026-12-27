#!/bin/bash
#SBATCH -J fm_norm_review
#SBATCH -p cpuXeon6458
#SBATCH --qos=normal
#SBATCH -A a_xmwang
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH -o logs/fm_norm_review_%j.out
#SBATCH -e logs/fm_norm_review_%j.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/.bashrc
source activate bjh_lora || conda activate bjh_lora
set -u
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_local_norm_${SLURM_JOB_ID}"
python -u scripts/review_local_norm_ablation_20261115.py
