#!/bin/bash
#SBATCH --job-name=gate_ms_honest
#SBATCH --time=00:40:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --qos=gpu-test
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1   # submit from the repo root
source jobs/env.sh
CK=$GENPU_DATA/checkpoints/tracker
COUNT=$CK/count_head_d0_selfnorm.pt

# HONEST full-event gate over the same charged species as the 0.77 deliverable.
echo "############ v3-ms HONEST (all charged species, count-driven) ############"
$MAMBA_EXE run -n "$GENPU_ENV" python scripts/tracker/tracker_honest_gate_module.py \
    --ckpt $CK/surface_ms_v3_ss/checkpoint_050000.pt --count_ckpt $COUNT \
    --slice $GENPU_DATA/tracker_slice/surface_multispecies.npz \
    --pdg_class 0 1 3 4 7 8 11 12 --shard 0
echo "=== done ==="
