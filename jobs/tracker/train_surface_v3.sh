#!/bin/bash
#SBATCH --job-name=train_surface_v3
#SBATCH --time=00:55:00
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --qos=gpu-test
#SBATCH --output=logs/%x-%j.out
# NO --partition line (errors on this grid).
set -euo pipefail


cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1   # submit from the repo root
source jobs/env.sh
STEPS=${STEPS:-60000}

$MAMBA_EXE run -n "$GENPU_ENV" python scripts/tracker/train_tracker_module.py \
    --slice   $GENPU_DATA/tracker_slice/surface_pion.npz \
    --module_geometry $GENPU_DATA/module_geometry.npz \
    --out     $GENPU_DATA/checkpoints/tracker/surface_pion_v3 \
    --steps $STEPS --batch 512 --lr 3e-4 \
    --save_every 10000 --log_every 500 --no_wandb \
    --run_name tracker_surface_v3

echo "=== training done ==="
