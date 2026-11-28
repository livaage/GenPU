#!/bin/bash
#SBATCH --job-name=tracker_metrics
#SBATCH --time=00:25:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --qos=gpu-test
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1   # submit from the repo root
source jobs/env.sh
CK=$GENPU_DATA/checkpoints/tracker
$MAMBA_EXE run -n "$GENPU_ENV" python scripts/tracker/tracker_metrics.py \
    --ckpt $CK/surface_ms_v3_ss/checkpoint_050000.pt --count_ckpt $CK/count_head_d0_selfnorm.pt \
    --slice $GENPU_DATA/tracker_slice/surface_multispecies.npz \
    --shard 5 --pdg_class 0 1 3 4 7 8 11 12
echo "=== done ==="
