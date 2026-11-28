#!/bin/bash
#SBATCH --job-name=train_helix_v4
#SBATCH --time=00:58:00
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --qos=gpu-test
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1   # submit from the repo root
source jobs/env.sh
CK=$GENPU_DATA/checkpoints/tracker
$MAMBA_EXE run -n "$GENPU_ENV" python scripts/spikes/helix_v4/train_tracker_helix.py \
    --slice $GENPU_DATA/tracker_slice/helix_pion.npz \
    --out $CK/helix_pion_v4 --steps 50000 --batch 512 --lr 3e-4 \
    --ss_prob 0.4 --ss_warmup 18000 --ss_ramp 12000 \
    --save_every 25000 --log_every 500 --no_wandb --run_name helix_pion_v4
echo "=== training done ==="
