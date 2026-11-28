# GenPU — learned detector response for pileup generation

GenPU is a research project toward a fast, learned replacement for the detector-simulation step of
**pileup** production on the ColliderML / Open Data Detector (ODD). It is trained on the public
[CERN/ColliderML-Release-1](https://huggingface.co/datasets/CERN/ColliderML-Release-1) single
min-bias (`pileup_only_pu0`) events and generates, per particle, **tracker hits** and
**calorimeter cell deposits**.

> **New here? Read [HANDOVER.md](HANDOVER.md) first.** It explains what works, what was tried and
> failed (and why), the bugs that already produced wrong results once, and what to do next.
> This README is the practical part: setup, data, layout, and how to rerun the current best models.

**What the code is today (important):** *detector response given a truth particle list.* There is
no particle-level generator yet. Every head conditions on the real Geant4 particle list, including
secondaries at their true vertices, and the tracker and calo heads are independent. The gate numbers
below are honest for that object only; they are not fast-simulation performance numbers.

## Current state at a glance

Metric: a classifier two-sample test on per-event summary features (real vs generated events built
from the same particle lists). **AUC 0.5 is perfect; lower is better.** Details in HANDOVER.md §1.

| component | best result | checkpoint (under `$GENPU_DATA/checkpoints/`) |
|---|---|---|
| Tracker, v3 surface-local + scheduled sampling, all charged species | honest gate **0.6105** vs v1 0.77, but scored on training shard 0; **0.617** on held-out shard 5 via the metric suite (`tracker_metrics.py`) | `tracker/surface_ms_v3_ss/checkpoint_050000.pt` |
| Tracker count head (n hits per particle) | n_hits distribution matches (mean 10.06 vs 9.97 real, pions) | `tracker/count_head_d0_selfnorm.pt` |
| Calo, all 17 species, cells snapped to the ODD grid | gate 0.905 (A-prime self-only); 0.787 with cross-attention + collision resolver (diagnostic, open decision) vs baseline 0.945 | `calo_flow/ms_aprime_selfonly_s0/`, `calo_flow/ms_aprime_cross_s0/`, `calo_flow/multispecies_v2_s0/` |
| Incidence head (does a particle leave a trace?) | AUC 0.999 tracker / 0.989 calo, calibrated; **built, not wired in** | `incidence/incidence_s0.pt` |
| Secondary cascade (conversions, nuclear) | one-level spikes match truth statistics; **deferred** | `$GENPU_DATA/cascade/` |
| Full-event assembly (superposition, μ) | **not started** | — |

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

On Della everything already exists. Elsewhere, all derived data can be rebuilt from the raw dataset
with the jobs below. The costly part is the raw download. Rebuilt preprocessed shards will have a
different row order from the ones on Della (an unstable sort was fixed later; PIPELINE.md §2), so
treat Della's shards as the reference for comparing numbers.

## Repository layout

```
README.md  HANDOVER.md      start here
STATUS.md                   rolling research log ("what we tried"); some sections are stale, see HANDOVER.md §7
PIPELINE.md                 what the code actually does, with file:line references (trust this over plans)
pileup_generator_plan.md    the flow-response plan (intent); TRACKER_GATE_FINDINGS.md; scoping_secondary_cascade.md
experiment-memory/          60 dated, append-only experiment records (paths in them predate the reorg: archive/README.md)
CLAUDE.md                   working notes for AI coding assistants (environment, data pitfalls)

src/genpu/                  the package
  data.py preprocessing.py         raw loading, stage2 preprocessing
  conditioning.py                  shared particle-conditioning contract for all heads
  detector_geometry.py module_geometry.py helix.py calo_geom.py calo_cells.py   geometry
  models/tracker_module_ar.py, tracker_module_model.py   tracker v3 (current)
  models/tracker_ar.py             v1 tracker AND the binning helpers v3 imports (do not remove)
  models/tracker_model.py          v1 wrapper (v1 baseline, cascade-loop spike)
  models/tracker_helix_*.py        tracker v4 helix spike
  models/count_head.py             count head
  flow/calo_flow.py                calo flow-matching head (incl. A-prime attention)
  paths.py                         data locations

scripts/data/       preprocessing and slice/sidecar builders
scripts/tracker/    v3 training, honest gate, held-out metrics, plots, count head
scripts/calo/       calo training, metrics/gate, gate decomposition, collisions, coherence
scripts/spikes/     helix_v4/ (tracker v4), incidence/ (incidence head), cascade/ (secondary generation)
scripts/baselines/  tracker_v1/ (reproduces the 0.77 reference)
jobs/               Slurm jobs for all of the above, same grouping; jobs/env.sh is shared
figures/            architecture/detector figure scripts and slide builder
archive/            superseded, dead, and one-off analysis code, with old->new path map (archive/README.md)
```

## Reproducing the current best

All paths below are relative to `$GENPU_DATA`. Submit each job from the repo root.

**Shared inputs**
1. Preprocess shards: `jobs/data/preprocess_heldout.sh` (shard 5). Shards 0–2 were made in April 2026 with `scripts/data/preprocess_shard.py`; the exact job was not recorded, so run the same command as the held-out job with the shard index (positional) set to 0, 1, 2.
2. Module geometry and v3 tracker slices: `jobs/data/build_surface_slice.sh` (pions), `jobs/data/build_multispecies_slice.sh` (all charged).
3. Calo prerequisites: `jobs/data/calo_depth.sh`, `jobs/data/cascade_graph.sh`; `calo_geometry.json` (repo root) from `scripts/data/build_calo_geometry.py`.
4. Calo slices: `jobs/data/calo_ms_v2_build.sh`, then `jobs/data/calo_v2_section_build.sh` (adds section fields in place).

**Tracker**
- Train: `jobs/tracker/train_ms_v3_ss.sh` → `checkpoints/tracker/surface_ms_v3_ss/` (50k steps).
- Count head: `jobs/tracker/count_head.sh` (writes a new file; it never overwrites the checkpoint in use).
- Gate: `jobs/tracker/gate_ms_honest.sh` (shard 0) and held-out metrics `jobs/tracker/tracker_metrics.sh` (shard 5).
- Pion-only variant: `train_surface_v3.sh` → `train_surface_v3_ss.sh` (warm start) → `gate_honest_fixed.sh`.

**Calo**
- Train: `jobs/calo/calo_ms_v2_train.sh` (baseline), `jobs/calo/calo_aprime_train.sh` (A-prime, `--attn_self_only` or cross).
- Evaluate: `jobs/calo/calo_aprime_eval.sh`, then `calo_aprime_nosnap.sh` and `calo_aprime_resolve.sh`.
- Use `--max_cells 4096 --snap_cells` for any calo evaluation (the default 128-cell cap silently drops cells).

## Git history

| ref | what |
|---|---|
| `main` | current work (this branch) |
| tag `diffusion-baseline` | the original April 2026 two-stage set-diffusion baseline (old `main`) |
| `v7-caloset` | snapshot of the v1–v7 tokenized-AR line, before the July 2026 pivot |
| `flow-response` | the research branch up to 2026-09-29, before the handover reorganisation |
| tag `pre-handover-reorg` | same commit; check this out to run anything in `archive/` |
