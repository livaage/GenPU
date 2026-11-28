#!/bin/bash
#SBATCH --job-name=calo_ms_train
#SBATCH --time=00:55:00
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=4
#SBATCH --mem=196G
#SBATCH --qos=gpu-test
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1   # submit from the repo root
source jobs/env.sh
RUN="$MAMBA_EXE run -n "$GENPU_ENV" python"
SL=$GENPU_DATA/calo_slice
CK=$GENPU_DATA/checkpoints/calo_flow

# ONE PDG-conditioned head over all 17 classes (decision of 2026-08-13), now on re-attributed 3D
# showers. 60k steps and 2 seeds MATCH the electron_v2 recipe exactly, so the only difference from
# the 0.8105 / 0.8074 baseline is the data mixture -- evaluating this model on classes 0,1 against
# the same held-out population measures the cost of pooling and nothing else.
for s in 0 1; do
  echo "########## TRAIN multispecies seed $s ##########"
  $RUN scripts/calo/train_calo_flow.py --slice $SL/multispecies_v2.npz \
       --out $CK/multispecies_v2_s$s --steps 60000 --seed $s --no_wandb
done
echo "=== done ==="
