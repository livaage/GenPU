#!/bin/bash
#SBATCH --job-name=tf_test
#SBATCH --time=00:15:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --qos=gpu-test
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1   # submit from the repo root
source jobs/env.sh
$MAMBA_EXE run -n "$GENPU_ENV" python scripts/tracker/tracker_teacherforce_test.py --n_tracks 20000
echo "=== done ==="
