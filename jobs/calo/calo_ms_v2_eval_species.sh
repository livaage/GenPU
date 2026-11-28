#!/bin/bash
#SBATCH --job-name=calo_ms_eval_sp
#SBATCH --time=00:55:00
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --qos=gpu-test
#SBATCH --array=0-1
#SBATCH --output=logs/%x-%A_%a.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1   # submit from the repo root
source jobs/env.sh
RUN="$MAMBA_EXE run -n "$GENPU_ENV" python"
SL=$GENPU_DATA/calo_slice
CK=$GENPU_DATA/checkpoints/calo_flow
FD=$GENPU_DATA/gate_features
mkdir -p $FD
s=$SLURM_ARRAY_TASK_ID
M=$CK/multispecies_v2_s$s/checkpoint_060000.pt

# PER-SPECIES breakdown. Under v2 these populations are not the v1 ones: re-attribution makes gamma
# the LARGEST class (410k showers/shard vs e- 339k) because the e± fragments that used to be their
# own "showers" now book to their photon ancestor. No v1 per-species number is comparable.
# gamma is the control -- it split 0.1% under v1, so re-attribution should barely move it, while
# pi± and p are the deep hadronic showers the 3D model has never been trained on.
for spec in "gam 2" "pi 3 4" "prot 7" "neut 9"; do
  set -- $spec; tag=$1; shift
  echo "########## seed $s: $tag (classes $*) ##########"
  $RUN scripts/calo/calo_metrics.py --ckpt $M --pdg_class "$@" \
       --real_slice $SL/multispecies_v2_h5.npz --tag ms_${tag}_s$s \
       --dump_features $FD/ms_${tag}_s$s.npz
done
echo "=== done ==="
