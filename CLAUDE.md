# GenPU — project guide for Claude

Pileup **generator** project for the ColliderML detector (tracker + calorimeter), trained on single
min-bias (pileup-only, PU0) events. What exists today is per-particle detector response GIVEN TRUTH
PARTICLES (tracker AR head + calo flow-matching head); there is no particle-level (Stage-1) generator
yet. Humans: start with [README.md](README.md) and [HANDOVER.md](HANDOVER.md).

Paths: every default comes from `GENPU_DATA` / `HF_HOME` ([src/genpu/paths.py](src/genpu/paths.py),
[jobs/env.sh](jobs/env.sh)); the Della values below are those defaults. Submit jobs from the repo root.

## Environment

Micromamba env **`genpu2`** (the old `genpu` env is broken — torch import fails; do not use it).

```bash
export MAMBA_ROOT_PREFIX=/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/micromamba
export MAMBA_EXE=/home/lv7805/bin/micromamba
export HF_HOME=/scratch/gpfs/IOJALVO/lv7805/genpu_cache            # HF library cache root
export GENPU_DATA_DIR=/scratch/gpfs/IOJALVO/lv7805/genpu_cache/datasets  # what the loader globs

# run anything in the env:
$MAMBA_EXE run -n genpu2 python <script>
```

- Python 3.12, torch 2.5.1 (cuda build 12.4), pyarrow 24.
- Package is a **src layout**: `import genpu...` needs `sys.path.insert(0, "src")` (or install -e).
- **No GPU on the login node** (`torch.cuda.is_available()` is False there). Run training/eval/
  sweeps as SLURM jobs — use the **submit-to-grid** skill. Keep only light schema peeks / small
  slices on the login node.
- Home has a tight quota — all caches, data, checkpoints live on `/scratch/gpfs/IOJALVO/lv7805/`.

## Dataset — CERN/ColliderML-Release-1 (HuggingFace)

### Raw source (HF arrow shards, per-EVENT list columns)
`/scratch/gpfs/IOJALVO/lv7805/genpu_cache/datasets/CERN___collider_ml-release-1/`
- 1000 shards × ~7k events. Load via `genpu.data.load_shard(subset, i)` (IPC stream format —
  **not** `pyarrow.dataset`, which errors with "Not an Arrow file").
- Subsets (`PU0_SUBSETS` in [src/genpu/data.py](src/genpu/data.py)): `particles`,
  `tracker_hits`, `calo_hits`, `tracks`. Join source tables **by `event_id`, never row index**.
- **`tracker_hits` schema** (list<> per event): `event_id, x, y, z, true_x/y/z, time,
  particle_id, detector, volume_id, layer_id, surface_id`.
  - `x,y,z` = measured global position (mm); `true_x/y/z` = pre-smearing truth (smearing is tiny,
    ratio ~0.98 — see findings doc). No per-hit momentum exists in the source.
  - Discrete geometry: `volume_id` (9) → `layer_id` → `surface_id` (~3.4k raw values, **reused
    across layers** — the module key is the `(volume,layer,surface)` composite, ~18k modules).
- `particles`: kinematics + `vx,vy,vz` (production vertex), `energy`, `primary` flag, `parent_id`.

### Preprocessed stage2 (training-ready npz)
`/scratch/gpfs/IOJALVO/lv7805/genpu_data/preprocessed/shard_XXXX_stage2.npz` — **4 shards,
numbered 0, 1, 2 and 5** (3 and 4 were never preprocessed; verified 2026-08-24. Shard 5 is
the held-out one used by the metric suite).
Flat arrays + offsets (CSR-style; hit `i` of particle `p` is `flat[offset[p]:offset[p+1]]`):
- `particle_features (N,6)` = **[logpt, eta, phi, pdg_class, charge, mass]**
- `particle_aux (N,6)`      = **[primary, parent_id, vx, vy, vz, energy]**
- `tracker_hits_flat (M,5)` = **[layer_class(0..47), r, phi, z, time]** — note: preprocessing
  collapses `(volume,layer)` → one of **48 layer classes** and **drops `surface_id`**.
- `calo_hits_flat`, `calo_offsets`, `tracker_offsets`, `event_ids`.
- **Hit order in stage2 is ARBITRARY** (grouped by `particle_id`, not sorted). Verified
  2026-08-24: Spearman(index, r) = 0.01, ~50% of steps decrease in r, median max drop 158 mm.
  The **r-ascending (inner→outer) sort happens in `build_tracker_slice.py:85`**, so it holds for
  the tracker SLICES only. Anything reading `tracker_hits_flat` directly must sort by r itself —
  "the last stored hit" is NOT the outermost hit.
- Column-index constants live at the top of the tracker scripts (`PF_*`, `AUX_*`, `TH_*`).

### Tracker training slices
`/scratch/gpfs/IOJALVO/lv7805/genpu_data/tracker_slice/*.npz` — e.g. `multispecies.npz`
(all species), `primary.npz` / `secondary.npz` (truth-flag population split), `pion.npz`,
`v2_pion.npz`. Each carries `cont_mean`/`cont_std` normalization. Built by
[scripts/baselines/tracker_v1/build_tracker_slice.py](scripts/baselines/tracker_v1/build_tracker_slice.py).

## Models

- **Tracker v3 (current)** — [src/genpu/models/tracker_module_ar.py](src/genpu/models/tracker_module_ar.py)
  + [tracker_module_model.py](src/genpu/models/tracker_module_model.py): surface-local module token
  (one of ~18.8k `(volume, layer, surface)` modules) + per-module standardised residuals, trained with
  scheduled sampling ([scripts/tracker/train_tracker_module.py](scripts/tracker/train_tracker_module.py)).
  NOTE: `tracker_ar.py` (v1) also holds binning helpers v3 imports — do not remove it.
- **Calo (current)** — [src/genpu/flow/calo_flow.py](src/genpu/flow/calo_flow.py) (GlobalHead / PointCFM /
  EnergyHead, optional A-prime set attention), [scripts/calo/train_calo_flow.py](scripts/calo/train_calo_flow.py).
- **Tracker v1** — [src/genpu/models/tracker_ar.py](src/genpu/models/tracker_ar.py): tokenized
  autoregressive hit generator. Predicts `layer_class (48) + per-layer-standardized residual bins
  (r,φ,z 512-bin, time 64-bin)`, inner→outer. Flags: `use_vertex`, `use_helix`, `use_mom_feat`,
  `seed_weight`, `jitter`.
- **Tracker v2** — [archive/src/genpu/models/tracker_state_ar.py](archive/src/genpu/models/tracker_state_ar.py):
  adds a supervised direction state + a STOP head (no truth `n_hits`). Same residual position head.
- **Wrapper/trainer**: [tracker_model.py](src/genpu/models/tracker_model.py),
  [scripts/baselines/tracker_v1/train_tracker.py](scripts/baselines/tracker_v1/train_tracker.py). Count head:
  [src/genpu/models/count_head.py](src/genpu/models/count_head.py).

## Evaluation

Quality metric is a **two-sample event gate**: an MLP classifier separating generated vs real
events on per-event features (rank-AUC; **0.5 = indistinguishable**, 1.0 = trivially separable).
Tracker: [scripts/tracker/tracker_honest_gate_module.py](scripts/tracker/tracker_honest_gate_module.py)
(v3) and the held-out suite [scripts/tracker/tracker_metrics.py](scripts/tracker/tracker_metrics.py).
Current honest tracker gate **0.61** (shard 0, a training shard) / **0.617** held-out (shard 5), vs v1
0.77 ([scripts/baselines/tracker_v1/tracker_honest_gate.py](scripts/baselines/tracker_v1/tracker_honest_gate.py)).
Calo: [scripts/calo/calo_metrics.py](scripts/calo/calo_metrics.py) with `--max_cells 4096 --snap_cells`.
Current state per component: [HANDOVER.md](HANDOVER.md) §3.

## Working conventions

- **Read [PIPELINE.md](PIPELINE.md) first** — what the code actually does at each stage, what it
  keeps and DROPS, what the models really output, and a "known gaps" list. It is separate from
  `pileup_generator_plan.md` (intent) and `STATUS.md` (what we tried), and the gap between intent
  and implementation is where this project's long-lived bugs have lived.

- Research-memory workflow: **STATUS.md** (rolling) + **experiment-memory/** (append-only, one
  file per run). Read STATUS.md before proposing experiments; maintain via start-experiment /
  log-experiment skills. Regenerate diagnostic plots after any retrain.
