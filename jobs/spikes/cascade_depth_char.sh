#!/bin/bash
#SBATCH --job-name=cascade_depth_char
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1   # submit from the repo root
source jobs/env.sh
# J4a — the two architecture questions for the cascade generator, answered from data before any
# model is built: (1) is depth-2 the same function as depth-1 (=> one recursive model), and
# (2) does the material map need phi (the July spikes condition on [log_E,eta,vr,vz], no phi)?
$MAMBA_EXE run -n "$GENPU_ENV" python scripts/spikes/cascade/cascade_depth_characterize.py --shard 0
