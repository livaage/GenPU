#!/bin/bash
#SBATCH --job-name=probe_stdplots
#SBATCH --time=00:35:00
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
COUNT=$CK/count_head_d0_selfnorm.pt

# PROBE: gate the 25k checkpoint (ss=0.23) vs the 50k (ss=0.40) 0.61 — did lighter SS over-correct less?
echo "############ v3-ms @ 25k (ss=0.23) HONEST gate ############"
$MAMBA_EXE run -n "$GENPU_ENV" python scripts/tracker/tracker_honest_gate_module.py \
    --ckpt $CK/surface_ms_v3_ss/checkpoint_025000.pt --count_ckpt $COUNT \
    --slice $SL/surface_multispecies.npz --pdg_class 0 1 3 4 7 8 11 12 --shard 0

# STANDARD PLOTS for v3-ms (50k) — regenerate the canonical tracker diagnostics for v3.
echo "############ v3-ms standard plots (tracks / track_feats / hit_hists) ############"
$MAMBA_EXE run -n "$GENPU_ENV" python scripts/tracker/tracker_track_plots_v3.py \
    --ckpt $CK/surface_ms_v3_ss/checkpoint_050000.pt --slice $SL/surface_multispecies.npz \
    --outdir plots/tracker/v3_ms_eval
echo "=== done ==="
