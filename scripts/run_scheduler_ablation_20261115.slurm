#!/bin/bash
#SBATCH -J fm_sched_abl
#SBATCH -p gpuA800
#SBATCH --qos=normal
#SBATCH -A a_xmwang
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=96:00:00
#SBATCH -o logs/fm_sched_abl_%A_%a.out
#SBATCH -e logs/fm_sched_abl_%A_%a.err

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

task="${SLURM_ARRAY_TASK_ID:?array task required}"
if (( task < 0 || task >= 27 )); then exit 2; fi
datasets=(qnli sst2 qqp)
distributions=(dirichlet:1.0 dirichlet:1.0 dirichlet:1.0)
budgets=(4800 7200 9500)
rounds=(80 80 50)
variants=(Full Greedy-Schedule Random-Schedule)
seeds=(2024 2025 2026)
setting=$((task / 9))
variant_index=$(((task % 9) / 3))
seed_index=$((task % 3))
pilot=()
if [[ "${1:-full}" == pilot ]]; then pilot+=(--pilot); fi
python -u scripts/run_sst2_scoring_ablation_20261025.py \
    --dataset "${datasets[$setting]}" \
    --distribution "${distributions[$setting]}" \
    --budget "${budgets[$setting]}" \
    --rounds "${rounds[$setting]}" \
    --variant "${variants[$variant_index]}" \
    --seed "${seeds[$seed_index]}" \
    --experiment-prefix SCORE_ABL_SCHED_20261115 "${pilot[@]}"
