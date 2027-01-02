#!/bin/bash
#SBATCH -p gpuA800
#SBATCH --qos=normal
#SBATCH -A a_xmwang
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -o results/acl_placement_sweep_v1/logs/%x_%A_%a.out
#SBATCH -e results/acl_placement_sweep_v1/logs/%x_%A_%a.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load cuda/11.8
source ~/.bashrc
source activate bjh_lora || conda activate bjh_lora
set -u
export HF_HOME="$SLURM_SUBMIT_DIR/hf_cache" HF_DATASETS_CACHE="$SLURM_SUBMIT_DIR/hf_cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
d=scripts/acl_placement_sweep
finish() {
    code=$?
    trap - EXIT
    echo "exit $SLURM_ARRAY_JOB_ID $SLURM_ARRAY_TASK_ID $ATTEMPT $code"
    CUDA_VISIBLE_DEVICES="" python - "$1" "$code" <<'PY'
import sys
sys.path.insert(0, 'scripts/acl_placement_sweep')
from collect import write_status,job_info,collect
write_status(sys.argv[1],job_info(),'exit',code=int(sys.argv[2]))
collect()
PY
    exit "$code"
}
export ATTEMPT=1
trap 'finish "$1"' EXIT
for ATTEMPT in 1 2; do
    echo "start $SLURM_ARRAY_JOB_ID $SLURM_ARRAY_TASK_ID $ATTEMPT"
    rc=0
    python -u "$d/run.py" "$1" || rc=$?
    if (( rc == 0 )); then exit 0; fi
    if (( ATTEMPT == 2 || (rc != 75 && rc != 139 && rc != 135) )); then exit "$rc"; fi
    if (( ${SLURM_JOB_END_TIME:-$(($(date +%s)+$2*3600-SECONDS))} - $(date +%s) < 900 )); then exit "$rc"; fi
    sleep 5
done
