#!/bin/bash
#SBATCH --job-name=cascade_depth_evr
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1   # submit from the repo root
source jobs/env.sh
# Does depth still predict daughter multiplicity once (E, vr) is controlled? Decides whether one
# recursive cascade model serves all levels, or whether depth needs an explicit input.
$MAMBA_EXE run -n "$GENPU_ENV" python scripts/spikes/cascade/cascade_depth_evr.py --shard 0
