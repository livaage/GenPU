# GenPU — Generative Pileup Simulation

On-demand generation of realistic pileup detector responses (tracker hits + calorimeter deposits) using hierarchical generative models. Replaces stored pre-mixed pileup samples with a compact generative model, targeting the HL-LHC storage challenge.

See [METHODS.md](METHODS.md) for an introduction to the generative modelling techniques used in this project.

## Motivation

At the HL-LHC, experiments need ~200 simultaneous minimum-bias interactions overlaid per hard-scatter event. These are currently pre-simulated with Geant4 and stored as "premixed" samples, creating a major storage burden — CMS projects a factor-of-7 shortfall in disk budget. GenPU generates pileup on-demand, replacing disk I/O with inference from a learned model.

**Prior work:** Arjona Martínez et al. (2019, [arXiv:1912.02748](https://arxiv.org/abs/1912.02748)) demonstrated a proof-of-concept GAN for particle-level pileup. GenPU extends this to **detector-hit-level** generation.

## Dataset

**CERN/ColliderML-Release-1** ([HuggingFace](https://huggingface.co/datasets/CERN/ColliderML-Release-1))
- **Detector:** Open Data Detector (ODD) — generic HL-LHC-style geometry
- **Simulation:** MadGraph5 + Pythia8 → Geant4 via DD4hep → ACTS reconstruction
- **Training data:** `pileup_only_pu0` — single minimum-bias interactions with full detector response
- **Format:** Apache Arrow shards (~1000 shards, ~6.5M particles per shard)
- **License:** CC-BY-4.0

### Key data facts

| Property | Value |
|----------|-------|
| Tracker layers | 48 unique (volume_id, layer_id): 10 barrel + 38 endcap |
| Calorimeter subsystems | 6 detector codes (9-14): ECAL barrel/endcap + HCAL barrel/endcap |
| ECAL hit fraction | ~89.5% |
| HCAL hit fraction | ~10.5% |
| Null events (no hits) | ~26% |
| Secondary particles | ~83% of tracked particles |
| Mean tracker hits/particle | ~2.0 |
| Mean calo hits/particle | ~7.1 |

## Architecture

GenPU uses a **two-stage hierarchical** architecture:

```
Stage 1: Particle Set Generator (planned)
    Event-level -> set of particles {(pT, eta, phi, pdg, charge, mass, vertex)}

Stage 2: Detector Response Decoder (current focus)
    Per-particle -> tracker hits + calorimeter hits
```

### Stage 2: Hybrid Detector Decoder

The Stage 2 model generates detector hits for each particle independently. It combines several sub-models:

```
                    +------------------+
  particle features |  Particle        |
  (pT,eta,phi,pdg,  |  Encoder         |--> embedding (128-dim)
   charge,mass,     |  (MLP + PDG emb) |
   vertex,primary)  +--------+---------+
                             |
              +--------------+--------------+
              v              v              v
     +------------+  +-------------+  +--------------+
     | Hit Count  |  | Tracker AR  |  | Calo AR      |
     | Head       |  | (tokenized) |  | (tokenized)  |
     | (Poisson)  |  |             |  | or Calo Set  |
     +------------+  +-------------+  +--------------+
     n_trk, n_cal    (layer, r,phi,   (det_code,
                       z,time tokens)  eta,phi,logE
                                       tokens)
```

**Hit Count Head** — Poisson regression predicting log(lambda) for tracker and calo hit counts separately. Clamped to prevent numerical explosion.

**Tracker AR Model** — Autoregressive transformer decoder generating hits inside-out (by increasing r). At each step predicts:
1. Layer class (categorical over 48 detector layers, CE loss)
2. Tokenized residuals for (r, phi, z, time): each coordinate is binned into 64-128 discrete bins and predicted with cross-entropy

Residuals are currently standardized per-layer so they are ~N(0,1) regardless of layer. For barrel layers, the r residual is tiny (r is fixed by geometry to <1%) while the z residual is large. For endcap layers, z is fixed and r varies. Tokenized CE loss avoids the mean-regression failure mode that killed earlier MSE-based tracker heads.

At generation time, bin centers are converted back to physical units: `physical = bin_center * layer_std + layer_mean`. See the "Planned: helix-residual tracker" section below for the next iteration.

**Calo AR Model** — Autoregressive transformer decoder generating calo hits ordered by descending log-energy (shower core first). At each step predicts tokens for:
1. Detector code (categorical over 6 subsystems: ECAL/HCAL × barrel/endcap)
2. Binned (eta, phi, log_energy) as 128-bin cross-entropy heads

Replaced the earlier diffusion-based calo generator (see "What We've Tried").

**Calo Set Model** (alternative, DETR-style) — Parallel set predictor. Learned "slot queries" cross-attend to the particle conditioning in a single forward pass; loss is permutation-invariant via Hungarian matching (scipy `linear_sum_assignment`). No imposed ordering, no exposure bias. Swappable with the AR calo via `calo_model: "ar" | "set"` in the Stage 2 config. Motivated by the observation that calo hits are an unordered set — forcing an energy ordering fights the data.

### Particle Encoder

Encodes particle kinematics and auxiliary info:
- **Continuous:** log_pT, eta, phi, charge, mass, primary flag, vertex r/z, energy (9 features)
- **Categorical:** PDG class (17 classes, learned embedding)
- **Output:** 128-dim conditioning vector via 3-layer MLP

## What We've Tried

### Approach 1: Direct regression (baseline)
Simple MLP/transformer predicting all hit features directly from particle embedding. Poor spatial structure — produced averaged-out distributions.

### Approach 2: Physics-informed models (helix + shower)
- **Helix model:** Parameterized track propagation through magnetic field with layer intersections. Physically correct (validated geometry), but training was unstable — loss went NaN after warmup, likely due to discontinuities in the helix-layer intersection computation.
- **Shower model:** Parameterized electromagnetic/hadronic shower development for calorimeter. Training was noisy and didn't converge well.

**Verdict:** Correct physics but not trainable end-to-end. The physics functions had gradient issues.

### Approach 3: Hybrid AR + Diffusion (v1-v4)

**v1 — Basic hybrid:**
Categorical layer prediction + continuous (phi, z, time) with r looked up from geometry. The layer CE was hard to learn; r lookup worked for barrel but not for endcap layers where r varies.

**v2 — Continuous r prediction:**
Changed tracker AR to predict r as a 4th continuous feature instead of geometry lookup. Added position-aware calo detector head conditioned on (eta, phi, log_energy) with inverse-frequency class weights.
- Tracker count: 62% exact match
- Calo count: 35.5% exact match
- Calo detector assignment: now predicts all 6 codes (9-14), but HCAL over-produced due to aggressive weighting
- Tracker spatial: r still averaged to ~450mm blob — model ignoring layer class for r prediction

**v3 — Layer-conditioned continuous + balanced weights:**
Added layer embedding as input to the continuous prediction head. Switched calo class weights from raw inverse frequency to sqrt inverse frequency.
- Tracker continuous loss improved: 0.39 -> 0.22
- Calo detector fractions now well-balanced (within a few percent of true)
- Tracker spatial: still mean-regressing for r — the layer conditioning (32-dim embedding concatenated to 128-dim hidden state) was too weak. The MSE loss was dominated by predicting the global mean.

**v4 — Per-layer standardization:**
Instead of globally normalizing (r, phi, z, time), each hit is normalized relative to its own detector layer's statistics. The model predicts ~N(0,1) residuals, and the geometry is encoded in the normalization constants rather than learned by the model. Continuous loss at initialization dropped from ~4.5 (global norm) to ~1.0 (per-layer), confirming the targets are much easier. Tracker marginals (r, z, φ distributions) became correct. Mean regression problem solved at the *marginal* level.

### Approach 4: Fully tokenized AR (v5-v6)

**v5 — Tokenized calo AR:**
Diffusion-based calo plateaued at `cal_diff ≈ 0.53` and never cleanly separated detector subsystems. Replaced with an autoregressive transformer that tokenizes `(detector_code, eta, phi, log_energy)`. Hits are ordered by descending log-energy (shower core first) so the AR has the highest-signal hit as its first token. Trained with CE on all four token heads.

**v6 — Full tokenized AR (`stage2_v6_full_tokenized`, current eval checkpoint):**
Both tracker and calo use tokenized AR with per-layer / global CE heads. 3 shards (~19M particles), 36k+ steps on 1×A100.
- Tracker count: 70.5% exact, 82% within ±1, means 2.03 → 2.05 (near-perfect)
- Calo count: 36.6% exact, 48% within ±1, means 7.15 → 8.53 (over-produced)
- Tracker `trk_ar` loss converged to ~1.88 (lay=0.47, cont=1.40); calo `cal_ar` to ~1.24
- Tracker marginal r-z/r-φ distributions populate the correct layer bands
- **Per-particle tracks are not reco-realistic**: generated hits land on correct layers but *not* on a coherent trajectory — `true z_mean ≈ 0`, `generated z_mean ≈ -403 mm`. The AR decoder sees per-layer-standardized residuals, which hide the absolute physical position, so it can't efficiently propagate trajectory coherence through self-attention.
- **Calo AR underperforms**: marginal detector fractions are close, but per-particle views show hits far from the true shower core. Likely because calo hits are an unordered set and the imposed energy ordering fights the data.

### Approach 5: Helix-residual tracker + set-prediction calo (v7, planned)

Motivated by the v6 per-track-coherence diagnosis and by thinking about what Geant4 actually spends its time on. A particle's nominal trajectory in a 3T solenoid is fully determined analytically from `(pT, η, φ, charge, vertex)` — no previous hits needed. Analytic helix propagation is microseconds per track; the expensive part of full-sim is the *stochastic deviations* from that trajectory (multiple scattering, bremsstrahlung, δ-rays, energy loss) plus calorimeter showers. These are exactly what a learned *residual-on-top-of-helix* model should capture.

**Tracker (helix-residual):**
- Compute analytic helix-layer intersection per (particle, layer): circle-circle intersect for barrels, solve `s = (Z_L - z_vtx) / cot(θ)` then plug into helix xy for endcaps. Neutrals (q=0) degenerate to a straight line.
- Replace "layer mean" with "helix prediction" as the reference point; residuals are the learned stochastic smearing. Residual distributions are much tighter than layer-wide residuals, so new per-layer stds must be recomputed for the token bin ranges.
- Coherence is enforced by physics, not by self-attention. Hit 1 is just as easy as hit 10 because the helix is determined by the particle, not by previous hits.
- Fallback for low-pT loopers that never reach a layer: use the layer mean (current behavior).

**Calo (set predictor, A/B):**
- Added [src/genpu/models/calo_set.py](src/genpu/models/calo_set.py): DETR-style parallel set prediction with learned slot queries cross-attending to the particle conditioning + injected hit count. Hungarian matching loss (`scipy.optimize.linear_sum_assignment`) over per-slot token NLLs makes the loss permutation-invariant.
- Swappable via `calo_model: "ar" | "set"` in [stage2.py](src/genpu/models/stage2.py) and [train_stage2.py](scripts/train_stage2.py). Attribute name kept as `self.calo_ar` so v6 AR checkpoints still load.
- Smoke-tested end-to-end (forward, Hungarian loss, backward, generate).

### Key Findings

1. **Poisson regression >> categorical** for hit count prediction. Categorical cross-entropy was near random (~3.0 loss); Poisson achieves ~70% exact match for tracker counts with means matching exactly.

2. **Per-layer standardization >> global normalization.** The tracker has extreme heterogeneity: barrel r has std 0.6mm, endcap r has std 130mm. Global normalization forces the model to learn 48 different distributions from a single normalized space. Per-layer standardization makes all targets ~N(0,1) so the model only needs to learn residuals.

3. **Tokenized CE >> continuous MSE for hit positions.** MSE pulls the model toward the conditional mean, producing averaged-out "blobs." Binning the target and using CE forces the model to represent the full distribution. This is what Novak & Kershevan ([arXiv:2512.24254](https://arxiv.org/abs/2512.24254)) do for GPT-like tracker simulation on ODD.

4. **Detector geometry is a strong prior.** Barrel layers have r determined to <1% by geometry. Endcap discs have z similarly constrained. Encoding this in the normalization (rather than trying to learn it) dramatically simplifies the learning problem.

5. **Class imbalance matters for calo detectors.** ECAL is 89.5% of hits. Without class weighting, the model never predicts HCAL. Raw inverse frequency overcompensates; sqrt inverse frequency gives balanced predictions.

6. **Weak conditioning gets ignored.** Concatenating a small embedding to condition continuous predictions on the layer class (v3) didn't work — the model found it easier to predict the global mean. The conditioning needs to be structural (per-layer normalization) rather than learned.

7. **Marginal correctness ≠ per-particle correctness.** v6 tracker marginals (r-z / r-φ layer occupancy) look fine, but individual tracks are not coherent trajectories because the AR sees only per-layer-standardized residuals — the absolute physical position of the previous hit is hidden from the decoder. CE on marginals saturates long before the model learns to propagate coherence. Fix: anchor the trajectory with an analytic helix and let the model learn the stochastic residual.

8. **Helix-residual is physically the right decomposition.** Fast-sim cost is dominated by calo showers (~80%) and tracker material interactions (scattering, brem). Nominal helix propagation is free. Separating "deterministic trajectory" (analytic) from "stochastic smearing" (learned) narrows the learned distribution dramatically and solves per-track coherence by construction.

9. **Calo showers are unordered sets.** Imposing an energy-descending order on the AR model helps slightly (gives the shower core as first token) but ultimately fights the data. Hungarian-matched set prediction is the principled alternative and is now wired as a swappable option.

## Current Results (v6 `stage2_v6_full_tokenized`, 36k steps, 3 shards)

| Metric | Tracker | Calo |
|--------|---------|------|
| Count exact match | 70.5% | 36.6% |
| Count within ±1 | 81.8% | 48.1% |
| Count within ±3 | 91.6% | 64.4% |
| Mean (true → gen) | 2.03 → 2.05 | 7.15 → 8.53 |

Calo detector fractions (true → gen):
| Subsystem | True % | Gen % |
|-----------|--------|-------|
| ECAL endcap − (9) | 37.3% | 42.0% |
| ECAL barrel (10) | 17.3% | 10.7% |
| ECAL endcap + (11) | 34.6% | 29.8% |
| HCAL endcap − (12) | 5.8% | 9.7% |
| HCAL barrel (13) | 0.2% | 1.4% |
| HCAL endcap + (14) | 4.7% | 6.4% |

**Tracker spatial** (all generated tracker hits aggregated):
- True `r_mean = 375.8 mm`, generated `r_mean = 495.3 mm` (+32%)
- True `z_mean ≈ 0`, generated `z_mean = -403 mm` — the model isn't using previous-hit context strongly enough to keep a track on one side of the detector. This is the per-track coherence problem that motivates v7.

## Open Questions / Next Steps

- **v7 helix-residual tracker** — implement `src/genpu/helix.py` with analytic `helix_intersect(particle, layer_class) → (r, phi, z)`, recompute per-layer residual stats via a SLURM CPU job, then plug into `tracker_ar.py`. Expect a sharp drop in tracker CE *and* coherent per-particle tracks in the eval plots.
- **v7 calo set model A/B** — train `calo_model=set` for the same step budget as v6 and compare calo marginals + per-particle views. Decide based on both calo count accuracy and detector-fraction balance.
- **Scale to more shards** — v6 used 3 shards (~19M particles); full dataset has ~1000. Scale once the v7 architecture is validated.
- **Stage 1** — Particle set generator (event-level model producing realistic minimum-bias particle sets).
- **End-to-end validation** — Overlay generated pileup on hard-scatter events and compare reconstructed physics objects (jets, MET, tracks) against full-simulation pu200 samples. This is the real figure of merit; CE numbers are a proxy.

### Alternative Approaches Considered

Documented for future reference, in case v7 underperforms:

1. **FiLM / AdaLN conditioning:** Instead of concatenating a layer embedding, use the layer class to produce (scale, shift) parameters that modulate the hidden state — as in DiT and CaloDREAM ([arXiv:2405.09629](https://arxiv.org/abs/2405.09629)). Stronger conditioning than concatenation if per-layer standardization proves insufficient.

2. **Mixture Density Networks:** Replace the continuous head with Gaussian mixture parameters. Can model heteroscedastic distributions (tight barrel r, broad endcap r). Training can be finicky; tokenization already gives most of the benefit.

3. **Mixture-of-Experts:** Route barrel vs endcap layers to separate specialized heads, as in ExpertSim ([arXiv:2508.20991](https://arxiv.org/abs/2508.20991)).

4. **Flow matching / rectified flow** for calo set: if Hungarian-matched set prediction doesn't scale, flow matching over a fixed-cardinality latent set is another permutation-invariant alternative.

## Project Structure

```
src/genpu/
|-- data.py                    # Arrow shard loading from HF cache
|-- dataset.py                 # PyTorch Dataset with per-layer normalization
|-- preprocessing.py           # Vectorized particle->hit mapping
|-- detector_geometry.py       # 48 tracker layers: per-layer stats + barrel/endcap tag
+-- models/
    |-- stage2.py              # Stage 2 model (tokenized AR tracker + AR/set calo)
    |-- particle_encoder.py    # MLP + PDG embedding encoder
    |-- hit_count_head.py      # Poisson regression for hit counts
    |-- tracker_ar.py          # Autoregressive tokenized tracker generator
    |-- calo_ar.py             # Autoregressive tokenized calo generator (v5+)
    |-- calo_set.py            # DETR-style parallel calo set predictor (v7)
    |-- diffusion.py           # (legacy) DDPM/DDIM schedule + sampling
    |-- hit_denoiser.py        # (legacy) transformer denoiser from calo diffusion era
    |-- helix.py               # (early experimental) end-to-end helix model
    +-- shower.py              # (early experimental) shower parameterization

scripts/
|-- train_stage2.py            # Training loop (wandb/tensorboard/stdout), --calo_model ar|set
|-- eval_stage2.py             # Evaluation + plot generation
|-- preprocess_shard.py        # Arrow -> preprocessed .npz
|-- analyze_preprocessing_params.py
|-- submit_train_stage2.slurm  # SLURM: 1xA100, 12hr
|-- submit_eval_stage2.slurm   # SLURM: 1xA100, 1hr
|-- submit_preprocess.slurm    # SLURM: CPU array job
+-- run_env.sh                 # Environment setup (micromamba genpu2 env)
```

## Setup

```bash
# Environment (Princeton della HPC)
micromamba create -n genpu2 python=3.12 pytorch pytorch-cuda=12.4 -c pytorch -c nvidia
micromamba activate genpu2
pip install -e .

# Preprocess data (SLURM)
sbatch scripts/submit_preprocess.slurm

# Train Stage 2
sbatch --export=ALL,EXTRA_ARGS="--n_shards 1 --max_steps 200000 --run_name my_run" \
    scripts/submit_train_stage2.slurm

# Evaluate
sbatch --export=ALL,CKPT=/path/to/checkpoint.pt scripts/submit_eval_stage2.slurm
```

## References

- Arjona Martinez et al., "Pileup mitigation at the Large Hadron Collider with graph neural networks", [arXiv:1912.02748](https://arxiv.org/abs/1912.02748) (2019)
- CERN ColliderML Release-1, [HuggingFace](https://huggingface.co/datasets/CERN/ColliderML-Release-1) and dataset paper [arXiv:2512.15230](https://arxiv.org/abs/2512.15230) (confirms 3T solenoid, OpenDataDetector geometry, pileup overlay conventions)
- Carion et al., "End-to-End Object Detection with Transformers" (DETR), [arXiv:2005.12872](https://arxiv.org/abs/2005.12872) (2020) — inspiration for the `calo_set` Hungarian-matched set predictor
- Ho et al., "Denoising Diffusion Probabilistic Models", [arXiv:2006.11239](https://arxiv.org/abs/2006.11239) (2020)
- Song et al., "Denoising Diffusion Implicit Models", [arXiv:2010.02502](https://arxiv.org/abs/2010.02502) (2020)
- Novak & Kershevan, "GPT-like transformer for tracker simulation", [arXiv:2512.24254](https://arxiv.org/abs/2512.24254) (2025)
- CaloDREAM, [arXiv:2405.09629](https://arxiv.org/abs/2405.09629) (2024)
- ExpertSim, [arXiv:2508.20991](https://arxiv.org/abs/2508.20991) (2025)
