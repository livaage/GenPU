#!/bin/bash
#SBATCH --job-name=calo_depth
#SBATCH --array=0,1,2,5
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --output=logs/%x-%A_%a.out
set -uo pipefail
export GENPU_DATA_DIR="$HF_HOME/datasets"
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1   # submit from the repo root
source jobs/env.sh
# Calo longitudinal coordinate sidecar. Shards 0,1,2,5 (3 and 4 were never preprocessed).
# Smoke test 12881363 validated 216 events after the value-matching fix.
$MAMBA_EXE run -n "$GENPU_ENV" python scripts/data/build_calo_depth.py --shard "$SLURM_ARRAY_TASK_ID"
