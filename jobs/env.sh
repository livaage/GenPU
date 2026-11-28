# Shared environment for every GenPU Slurm job.
#
# Submit jobs FROM THE REPO ROOT, e.g.   sbatch jobs/tracker/train_ms_v3_ss.sh
# Each job does `cd "$SLURM_SUBMIT_DIR"` and then sources this file, so it runs the code of the
# checkout you submitted from (Slurm executes a spooled copy of the script, so the script cannot
# locate the repo from its own path).
#
# Override any of these in your shell before submitting (sbatch exports your environment).
# Defaults are the original Princeton Della locations; see README.md ("Setup", "Data").

export GENPU_DATA="${GENPU_DATA:-/scratch/gpfs/IOJALVO/lv7805/genpu_data}"   # slices, geometry, checkpoints
export HF_HOME="${HF_HOME:-/scratch/gpfs/IOJALVO/lv7805/genpu_cache}"        # raw ColliderML download
export GENPU_ENV="${GENPU_ENV:-genpu2}"                                       # conda/micromamba env name

# micromamba: the env lives under a shared group prefix on Della
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/micromamba}"
export MAMBA_EXE="${MAMBA_EXE:-$(command -v micromamba || echo /home/lv7805/bin/micromamba)}"

mkdir -p logs
