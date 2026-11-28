#!/bin/bash
#SBATCH --job-name=train_ms_v3_ss
#SBATCH --time=00:58:00
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --qos=gpu-test
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1   # submit from the repo root
source jobs/env.sh
CK=$GENPU_DATA/checkpoints/tracker
SL=$GENPU_DATA/tracker_slice

# All-charged-species v3 from scratch with a single TF->SS schedule:
# teacher-forced for the first 18k (learn the conditional), ramp scheduled sampling to 0.4 by 30k.
$MAMBA_EXE run -n "$GENPU_ENV" python scripts/tracker/train_tracker_module.py \
    --slice $SL/surface_multispecies.npz \
    --out $CK/surface_ms_v3_ss \
    --steps 50000 --batch 512 --lr 3e-4 \
    --ss_prob 0.4 --ss_warmup 18000 --ss_ramp 12000 \
    --save_every 25000 --log_every 500 --no_wandb --run_name ms_v3_ss
echo "=== training done ==="
