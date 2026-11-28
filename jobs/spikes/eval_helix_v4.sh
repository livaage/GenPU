#!/bin/bash
#SBATCH --job-name=eval_helix_v4
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --qos=gpu-test
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1   # submit from the repo root
source jobs/env.sh
CK=$GENPU_DATA/checkpoints/tracker
SL=$GENPU_DATA/tracker_slice
echo "############ v4 HONEST gate (vs v3-pion 0.596) ############"
$MAMBA_EXE run -n "$GENPU_ENV" python scripts/spikes/helix_v4/tracker_honest_gate_helix.py \
    --ckpt $CK/helix_pion_v4/checkpoint_050000.pt --count_ckpt $CK/count_head_d0_selfnorm.pt \
    --slice $SL/helix_pion.npz --pdg_class 3 4 --shard 0
echo "############ v4 track_feats (coherence spikes) ############"
$MAMBA_EXE run -n "$GENPU_ENV" python scripts/spikes/helix_v4/tracker_track_plots_v4.py \
    --ckpt $CK/helix_pion_v4/checkpoint_050000.pt --slice $SL/helix_pion.npz \
    --outdir plots/tracker/v4_eval
echo "=== done ==="
