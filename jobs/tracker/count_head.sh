#!/bin/bash
#SBATCH --job-name=count_head
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
# Resources are an ESTIMATE (this recipe was originally run by hand, so there is no sacct history):
# the slice is ~1M particles x 7 features and training is 2 x 10k steps of a small MLP.
#
# Rebuilds the current-best tracker count head. Until 2026-11-28 this step had no job and the
# checkpoint in use, checkpoints/tracker/count_head_d0_selfnorm.pt, was normalised by hand.
# count_head_experiment.py now bakes the normalisation in; applied to the original
# count_head_d0.pt it reproduces count_head_d0_selfnorm.pt bit-for-bit (all 15 tensors).
# The output name differs on purpose so the current-best checkpoint is never overwritten.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1   # submit from the repo root
source jobs/env.sh

$MAMBA_EXE run -n "$GENPU_ENV" python scripts/data/build_count_slice_stage2.py \
    --preproc_dir $GENPU_DATA/preprocessed --shards 0 1 2 \
    --out $GENPU_DATA/tracker_slice/count_stage2.npz
$MAMBA_EXE run -n "$GENPU_ENV" python scripts/tracker/count_head_experiment.py \
    --slice $GENPU_DATA/tracker_slice/count_stage2.npz \
    --out $GENPU_DATA/checkpoints/tracker/count_head_retrained_selfnorm.pt
