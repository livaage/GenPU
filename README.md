# GenPU — learned detector response for pileup generation

GenPU is a research project working towards a fast, learned replacement for the detector-simulation
step of **pileup** production (the extra low-energy collisions that accompany each interesting one at
the LHC). It is trained on single minimum-bias collisions from the public
[CERN/ColliderML-Release-1](https://huggingface.co/datasets/CERN/ColliderML-Release-1) dataset
(`pileup_only_pu0`), simulated in the Open Data Detector (ODD). For each particle it generates
**tracker hits** and **calorimeter cell deposits**.

> **New here? Read [HANDOVER.md](HANDOVER.md) first.** It explains the terms used below, what works,
> what was tried and failed, the traps in the data, and what to do next. This README covers setup,
> data, layout, and how to rerun the current best models.

**Scope of the code today.** It generates *detector response given the true particle list*. There
is no generator for the particles themselves yet. Every model is conditioned on the real simulated
particle list, including secondary particles at their true production points, and the tracker and
calorimeter models are independent of each other. The numbers below are valid for that task only;
they are not fast-simulation performance numbers.

## Current state

Metric: a classifier is trained to tell real events from generated ones, where the generated events
are built from the same particle lists, and its AUC is reported. **0.5 means indistinguishable;
lower is better.** Details in HANDOVER.md §1.

| component | best result | checkpoint (under `$GENPU_DATA/checkpoints/`) |
|---|---|---|
| Tracker: v3 (each hit = a detector module plus a position on it), trained with scheduled sampling, all charged particle types | **0.617** on held-out shard 5 (`tracker_metrics.py`), vs 0.77 for the first version (v1). The 0.6105 sometimes quoted is scored on training shard 0. | `tracker/surface_ms_v3_ss/checkpoint_050000.pt` |
| Count head (number of hits per particle) | distribution matches; pion mean 10.06 vs 9.97 real | `tracker/count_head_d0_selfnorm.pt` |
| Calorimeter: all 17 particle types, cells snapped to the ODD grid | 0.905 (A-prime self-only); 0.787 for A-prime cross with the collision resolver (an open decision, HANDOVER.md §6.1); baseline 0.945 | `calo_flow/ms_aprime_selfonly_s0/`, `calo_flow/ms_aprime_cross_s0/`, `calo_flow/multispecies_v2_s0/` |
| Incidence head (does a particle leave any trace?) | AUC 0.999 tracker / 0.989 calorimeter, calibrated; **trained but not yet used in generation** | `incidence/incidence_s0.pt` |
| Secondary particles (photon conversions, nuclear interactions) | one-level prototypes match the truth statistics; **deferred** | `$GENPU_DATA/cascade/` |
| Full-event assembly (superposition at pileup μ) | **not started** | — |

## Setup

```bash
git clone <this repo> genpu && cd genpu
micromamba env create -f environment.yml        # creates env "genpu2" (Python 3.12, torch 2.5.1, CUDA 12.4)
```

`environment.yml` is an exact export of the environment the results were produced with, including
its pip layer. The package uses a `src/` layout; scripts put `src/` on `sys.path` themselves.

**Paths come from environment variables** (defaults are the original Princeton Della locations):

| variable | holds | Della default |
|---|---|---|
| `GENPU_DATA` | preprocessed shards, slices, geometry sidecars, checkpoints (~28 GB) | `/scratch/gpfs/IOJALVO/lv7805/genpu_data` |
| `HF_HOME` | raw ColliderML download (Hugging Face cache) | `/scratch/gpfs/IOJALVO/lv7805/genpu_cache` |
| `GENPU_DATA_DIR` | directory the raw-shard loader globs (falls back to `HF_HOME`) | — |
| `GENPU_ENV`, `MAMBA_EXE`, `MAMBA_ROOT_PREFIX` | used by the Slurm jobs only | see `jobs/env.sh` |

They are read in one place, [src/genpu/paths.py](src/genpu/paths.py) (Python) and
[jobs/env.sh](jobs/env.sh) (Slurm). Every script also takes explicit `--…` path arguments.

**Running jobs (Slurm):** submit from the repo root, e.g. `sbatch jobs/tracker/train_ms_v3_ss.sh`.
Each job `cd`s to `$SLURM_SUBMIT_DIR` and sources `jobs/env.sh`, so it runs the checkout you
submitted from. Logs go to `logs/`. The `#SBATCH` lines are Della-specific (A100 80 GB, `gpu-test`
QoS); adapt them to your cluster. There is no GPU on Della login nodes: run training and evaluation
as jobs, keep only light inspection on the login node.

## Data

1. **Raw:** `CERN/ColliderML-Release-1`, configs `pileup_only_pu0_{particles,tracker_hits,calo_hits}`
   (also `_tracks`, not yet downloaded; needed for ACTS reco-level validation). 1000 Arrow shards
   per config, ~3.6 TB in total. The loader ([src/genpu/data.py](src/genpu/data.py)) reads the
   Hugging Face `datasets` cache layout `$GENPU_DATA_DIR/CERN___collider_ml-release-1/<config>/0.0.0/<hash>/*.arrow`
   directly, without the HF library. The original download command was not recorded; this layout is
   what `datasets.load_dataset("CERN/ColliderML-Release-1", "<config>", cache_dir="$GENPU_DATA_DIR")`
   produces. Only shards 0–2 and 5 are used so far.
   Load with `genpu.data.load_shard(subset, i)` and **join tables by `event_id`, never by row index**.
2. **Preprocessed** (`$GENPU_DATA/preprocessed/shard_XXXX_stage2.npz`): shards 0, 1, 2 (training)
   and 5 (held out). Shards 3–4 were never made. Format: PIPELINE.md §2.
3. **Derived sidecars and slices** (`$GENPU_DATA/{module_geometry.npz, calo_depth, cascade_graph,
   tracker_slice, calo_slice}`): built by the `jobs/data/` jobs, in the order given below.
   *Slices* are the per-particle training sets cut from the preprocessed shards. *Sidecars* are extra
   lookup files kept next to the shards (module geometry, calorimeter depth, parent–child graph).

On Della everything already exists. Elsewhere, all derived data can be rebuilt from the raw dataset
with the jobs below. The costly part is the raw download. Rebuilt preprocessed shards will have a
different row order from the ones on Della (an unstable sort was fixed later; PIPELINE.md §2), so
treat Della's shards as the reference for comparing numbers.

## Repository layout

```
README.md  HANDOVER.md      start here
STATUS.md                   running research log; some sections are stale (HANDOVER.md §7)
PIPELINE.md                 what the code actually does, with file:line references (trust this over plans)
pileup_generator_plan.md    the original plan (intent, not implementation); also TRACKER_GATE_FINDINGS.md, scoping_secondary_cascade.md
experiment-memory/          60 append-only experiment records (their paths predate the reorganisation: archive/README.md)
CLAUDE.md                   notes for AI coding assistants (environment, data pitfalls)

src/genpu/                  the package
  data.py preprocessing.py         raw loading, stage2 preprocessing
  conditioning.py                  shared particle-conditioning contract for all heads
  detector_geometry.py module_geometry.py helix.py calo_geom.py calo_cells.py   geometry
  models/tracker_module_ar.py, tracker_module_model.py   tracker v3 (current; "surface-local" in code)
  models/tracker_ar.py             v1 tracker AND the binning helpers v3 imports (do not remove)
  models/tracker_model.py          v1 wrapper (v1 baseline, cascade-loop spike)
  models/tracker_helix_*.py        tracker v4 helix spike
  models/count_head.py             count head
  flow/calo_flow.py                calorimeter flow-matching model (incl. A-prime set attention)
  paths.py                         data locations

scripts/data/       preprocessing and slice/sidecar builders
scripts/tracker/    v3 training, count-sampled gate ("honest" in file names), held-out metrics, plots, count head
scripts/calo/       calo training, metrics/gate, gate decomposition, collisions, coherence
scripts/spikes/     prototypes: helix_v4/ (tracker v4), incidence/ (incidence head), cascade/ (secondary particles)
scripts/baselines/  tracker_v1/ (reproduces the 0.77 reference)
jobs/               Slurm jobs for all of the above, same grouping; jobs/env.sh is shared
figures/            architecture/detector figure scripts and slide builder
archive/            superseded, dead, and one-off analysis code, with old->new path map (archive/README.md)
```

## Reproducing the current best

All paths below are relative to `$GENPU_DATA`. Submit each job from the repo root.

**Shared inputs**
1. Preprocess shards: `jobs/data/preprocess_heldout.sh` (shard 5). Shards 0–2 were made with `scripts/data/preprocess_shard.py`, but the exact job was not recorded; run the same command as the held-out job with the shard index (positional argument) set to 0, 1, 2.
2. Module geometry and v3 tracker slices: `jobs/data/build_surface_slice.sh` (pions), `jobs/data/build_multispecies_slice.sh` (all charged).
3. Calo prerequisites: `jobs/data/calo_depth.sh`, `jobs/data/cascade_graph.sh`; `calo_geometry.json` (repo root) from `scripts/data/build_calo_geometry.py`.
4. Calo slices: `jobs/data/calo_ms_v2_build.sh`, then `jobs/data/calo_v2_section_build.sh` (adds section fields in place).

**Tracker**
- Train: `jobs/tracker/train_ms_v3_ss.sh` → `checkpoints/tracker/surface_ms_v3_ss/` (50k steps).
- Count head: `jobs/tracker/count_head.sh` (writes a new file; it never overwrites the checkpoint in use).
- Evaluate: held-out metrics `jobs/tracker/tracker_metrics.sh` (shard 5; quote this). `jobs/tracker/gate_ms_honest.sh` scores training shard 0.
- Pion-only variant: `train_surface_v3.sh` → `train_surface_v3_ss.sh` (warm start) → `gate_honest_fixed.sh`.

**Calo**
- Train: `jobs/calo/calo_ms_v2_train.sh` (baseline), `jobs/calo/calo_aprime_train.sh` (A-prime; `--attn_self_only` gives the self-only variant, omitting it gives cross).
- Evaluate: `jobs/calo/calo_aprime_eval.sh`, then `calo_aprime_nosnap.sh` (no cell snapping) and `calo_aprime_resolve.sh` (with the collision resolver).
- Use `--max_cells 4096 --snap_cells` for any calo evaluation (the default 128-cell cap silently drops cells).

## Git history

| ref | what |
|---|---|
| `main` | current work (this branch) |
| tag `diffusion-baseline` | the original two-stage set-diffusion baseline |
| `v7-caloset` | the earlier whole-event tokenised models (v1–v7), before the move to per-particle models |
| `flow-response` | the per-particle research branch, before the handover reorganisation |
| tag `pre-handover-reorg` | same commit as `flow-response`; check this out to run anything in `archive/` |
