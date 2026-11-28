#!/bin/bash
#SBATCH --job-name=helix_pion_slice
#SBATCH --time=00:35:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1   # submit from the repo root
source jobs/env.sh
$MAMBA_EXE run -n "$GENPU_ENV" python scripts/spikes/helix_v4/build_tracker_helix_slice.py \
    --shards 0 1 2 --pdg_class 3 4 \
    --out $GENPU_DATA/tracker_slice/helix_pion.npz
echo "=== done ==="
