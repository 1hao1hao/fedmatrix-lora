#!/bin/bash
#SBATCH -J fm_abl_fix_1103
#SBATCH -p gpuA800
#SBATCH --qos=normal
#SBATCH -A a_xmwang
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=96:00:00
#SBATCH -o logs/fm_abl_fix_1103_%A_%a.out
#SBATCH -e logs/fm_abl_fix_1103_%A_%a.err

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
if (( task < 0 || task >= 51 )); then
    echo "Invalid array task: $task" >&2
    exit 2
fi

seeds=(2024 2025 2026)
if (( task >= 48 )); then
    # Repair the original SST-2/7,200 No-Depth row used in Table V.
    setting=0
    seed_index=$((task - 48))
    datasets=(sst2)
    distributions=(dirichlet:1.0)
    budgets=(7200)
    rounds=(80)
    variant=No-Depth
    proxy_batches=10
    prefix=SCORE_ABL_NODEPTHFIX_20261103
elif (( task < 12 )); then
    # Corrected No-Depth paired against the 2026-11-02 Full runs.
    setting=$((task / 3))
    seed_index=$((task % 3))
    datasets=(qnli qnli qnli sst2)
    distributions=(iid dirichlet:1.0 dirichlet:1.0 dirichlet:1.0)
    budgets=(4800 4800 7000 4800)
    rounds=(80 80 80 80)
    variant=No-Depth
    proxy_batches=10
    prefix=SCORE_ABL_NODEPTHFIX_20261103
elif (( task < 21 )); then
    # One 16-example server batch per refresh, matching each local batch size.
    n=$((task - 12))
    setting=$((n / 3))
    seed_index=$((n % 3))
    datasets=(qnli qnli sst2)
    distributions=(iid dirichlet:1.0 dirichlet:1.0)
    budgets=(4800 4800 4800)
    rounds=(80 80 80)
    variant=Server-Proxy
    proxy_batches=1
    prefix=SCORE_ABL_EQBATCH_20261103
else
    # New settings: full factorial of score source and position calibration.
    n=$((task - 21))
    setting=$((n / 9))
    seed_index=$(((n % 9) / 3))
    variant_index=$((n % 3))
    variants=(Full Server-Proxy No-Depth)
    datasets=(qnli qqp mnli)
    distributions=(dirichlet:0.1 dirichlet:1.0 dirichlet:1.0)
    budgets=(4800 9500 9500)
    rounds=(80 50 50)
    variant="${variants[$variant_index]}"
    proxy_batches=1
    prefix=SCORE_ABL_NEWSET_20261103
fi

pilot=()
if [[ "${1:-full}" == pilot ]]; then pilot+=(--pilot); fi
python -u scripts/run_sst2_scoring_ablation_20261025.py \
    --dataset "${datasets[$setting]}" \
    --distribution "${distributions[$setting]}" \
    --budget "${budgets[$setting]}" \
    --rounds "${rounds[$setting]}" \
    --variant "$variant" \
    --seed "${seeds[$seed_index]}" \
    --proxy-batches-per-refresh "$proxy_batches" \
    --experiment-prefix "$prefix" "${pilot[@]}"
