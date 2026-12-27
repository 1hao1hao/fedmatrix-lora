#!/bin/bash
#SBATCH -J p2_budget_masks
#SBATCH -p cpuXeon6458
#SBATCH --qos=normal
#SBATCH -A a_xmwang
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH -o logs/p2_budget_masks_%A_%a.out
#SBATCH -e logs/p2_budget_masks_%A_%a.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/.bashrc
source activate bjh_lora || conda activate bjh_lora
set -u
export HF_HOME="$SLURM_SUBMIT_DIR/hf_cache"
export HF_DATASETS_CACHE="$SLURM_SUBMIT_DIR/hf_cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

counts=(6 9)
distributions=(iid dirichlet:1.0 dirichlet:0.1)
seeds=(2024 2025 2026)
task="${SLURM_ARRAY_TASK_ID:?array task required}"
if (( task < 0 || task >= 18 )); then exit 2; fi
matrix_count="${counts[$((task / 9))]}"
group=$((task % 9))
distribution="${distributions[$((group % 3))]}"
seed="${seeds[$((group / 3))]}"
python -u scripts/run_matrix_granularity_p2.py prepare \
    --matrix-count "$matrix_count" --distribution "$distribution" --seed "$seed"
