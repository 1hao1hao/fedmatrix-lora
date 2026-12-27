#!/bin/bash
#SBATCH -J plot_glue_matrix
#SBATCH -p cpuXeon6458
#SBATCH --qos=normal
#SBATCH -A a_xmwang
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH -o logs/glue_matrix_plot_%j.out
#SBATCH -e logs/glue_matrix_plot_%j.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
source ~/.bashrc
source activate bjh_lora || conda activate bjh_lora
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/matplotlib-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"

python -u scripts/analyze_glue_matrix_position_motivation.py \
  --job-id "${TRAIN_JOB_ID:?TRAIN_JOB_ID must be exported by sbatch}"
