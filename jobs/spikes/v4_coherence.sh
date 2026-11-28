#!/bin/bash
#SBATCH --job-name=v4_coherence
#SBATCH --time=00:15:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --qos=gpu-test
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1   # submit from the repo root
source jobs/env.sh
CK=$GENPU_DATA/checkpoints/tracker
$MAMBA_EXE run -n "$GENPU_ENV" python scripts/spikes/helix_v4/tracker_track_plots_v4.py \
    --ckpt $CK/helix_pion_v4/checkpoint_050000.pt \
    --slice $GENPU_DATA/tracker_slice/helix_pion.npz \
    --outdir plots/tracker/v4_eval
echo "=== done ==="
