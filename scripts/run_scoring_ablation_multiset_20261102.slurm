#!/bin/bash
#SBATCH -J fm_abl_multi_1102
#SBATCH -p gpuA800
#SBATCH --qos=normal
#SBATCH -A a_xmwang
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=96:00:00
#SBATCH -o logs/fm_abl_multi_1102_%A_%a.out
#SBATCH -e logs/fm_abl_multi_1102_%A_%a.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load cuda/11.8
source ~/.bashrc
source activate bjh_lora || conda activate bjh_lora
set -u
export HF_HOME="$SLURM_SUBMIT_DIR/hf_cache"
export HF_DATASETS_CACHE="$SLURM_SUBMIT_DIR/hf_cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

variants=(Full Server-Proxy Layer-Level No-Depth)
seeds=(2024 2025 2026)
datasets=(qnli qnli sst2 qnli)
distributions=(iid dirichlet:1.0 dirichlet:1.0 dirichlet:1.0)
budgets=(4800 7000 4800 4800)
rounds=(80 80 80 80)

task="${SLURM_ARRAY_TASK_ID:?array task required}"
if (( task < 0 || task >= 48 )); then
    echo "Invalid array task: $task" >&2
    exit 2
fi
setting=$((task / 12))
seed_index=$(((task % 12) / 4))
variant_index=$((task % 4))

python -u scripts/run_sst2_scoring_ablation_20261025.py \
    --dataset "${datasets[$setting]}" \
    --distribution "${distributions[$setting]}" \
    --budget "${budgets[$setting]}" \
    --rounds "${rounds[$setting]}" \
    --experiment-prefix "SCORE_ABL_MULTI_20261102" \
    --variant "${variants[$variant_index]}" \
    --seed "${seeds[$seed_index]}"
