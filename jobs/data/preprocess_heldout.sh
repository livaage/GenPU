#!/bin/bash
#SBATCH --job-name=preprocess_s5
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1   # submit from the repo root
source jobs/env.sh
# held-out shard 5 (training used 0-2) -> stage2, for out-of-sample evaluation
$MAMBA_EXE run -n "$GENPU_ENV" python scripts/data/preprocess_shard.py 5 \
    --output-dir $GENPU_DATA/preprocessed
echo "=== done ==="
