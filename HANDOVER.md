# GenPU handover

This document is for whoever continues the project. It covers where the research stands, what has
been tried and why it failed, and what to do next. [README.md](README.md) covers setup, data, and
how to rerun the models.

**Citations.** "EM: *name*" refers to `experiment-memory/*-name.md`. Those entries are append-only,
so a later entry can overturn an earlier one. Where they disagree, this document follows the
latest. Paths inside the entries predate the repository reorganisation; [archive/README.md](archive/README.md)
maps old paths to new ones.

---

## 0. Summary

- **What exists.** Given a list of truth particles, the code generates each particle's detector
  response: hits in the tracker and energy deposits in calorimeter cells.
  - Tracker: an autoregressive model that emits a particle's hits one at a time, from the inside
    out. Each hit is a choice of detector module plus a position on that module.
  - Calorimeter: a flow-matching model that generates each shower as a cloud of points. The points
    are then snapped onto the real calorimeter cells.
  - Both models are conditioned on the full simulated particle list, including secondary particles
    at their true production points.
- **What does not exist yet.** There is no generator for the particles themselves, no coupling
  between the tracker and calorimeter models, and no assembly of full events at realistic pileup.
- **Best results.** These come from a classifier that tries to tell real events from generated
  ones (§1). An AUC of 0.5 means it cannot tell them apart; lower is better.
  - Tracker: 0.617 on held-out data, down from 0.77 for the first working version.
  - Calorimeter: 0.90 to 0.94, or 0.79 with a post-processing step whose legitimacy is an open
    decision (§6.1).
- **Three most valuable next steps:**
  1. Calorimeter: decide whether to accept the collision resolver, or build cell exclusion into
     the model (§6.1).
  2. Tracker: rotate each module's local coordinate frame so generated hits lie on the silicon
     (§6.2).
  3. Connect the already-trained incidence model to both subsystems (§6.3).
- **Read §5 before trusting any number.** Several results in this project's history were artefacts
  of data-handling mistakes.

---

## 1. Goal, terms, and measurement

### Goal

The end goal is a fast, learned replacement for the detector-simulation step of **pileup**
production. Pileup is the many low-energy proton–proton collisions that happen alongside the
interesting one in each LHC bunch crossing.

- **Input:** generator-level particles from minimum-bias collisions.
- **Output:** tracker hits and calorimeter cell deposits, to overlay on simulated hard-scatter
  events.
- **Pileup level:** set by superposing a Poisson-distributed number (mean μ) of single collisions.
- **Training data:** the pre-simulated ColliderML `pileup_only_pu0` sample (one collision per
  event, no pileup). No new Geant4 simulation is needed.

**What the code does today** is narrower: detector response *given the true particle list*. The
gate numbers below are valid for that task only. They are not fast-simulation performance numbers.
A fast-simulation claim needs a generator for secondary particles (§3.5), because about 74% of the
particles in an event are secondaries.

### Terms

**Physics and detector**

| term | meaning |
|---|---|
| ODD | Open Data Detector, the simulated detector ColliderML uses. |
| Geant4 | The standard full detector simulation. It is what this project aims to replace. |
| ACTS | Track-reconstruction software. Reconstructing generated hits with it is the eventual, stronger validation. |
| primary / secondary | A primary comes straight from the collision. A secondary is produced later, for example when a photon converts to e⁺e⁻ or a pion hits a nucleus in the detector material. |
| cascade | The tree of secondaries that a primary produces. |
| module | One silicon sensor in the tracker. There are 18,824, each identified by (volume, layer, surface). |
| ECAL / HCAL | Electromagnetic and hadronic calorimeters. ECAL has fine layers (5 mm pitch) and receives 72% of the energy; HCAL has coarse layers (51 mm). |
| shower | All calorimeter deposits from one incoming particle. |
| pT, η, φ | Transverse momentum, pseudorapidity (a measure of polar angle), and azimuthal angle. |
| helix | The path of a charged particle in the detector's magnetic field. |
| zero-suppression threshold | Cells below 50 keV are not recorded. The code calls this "the floor". |

**Models and code names**

| term | meaning |
|---|---|
| tracker v1 | First working tracker. Each step predicts a detector layer plus a position offset within that layer. |
| tracker v3 | Current tracker. Each step predicts a module plus a position relative to that module. The code calls it "surface-local". |
| tracker v4 | Experimental tracker. Each step predicts the deviation from an analytic helix. Pions only. |
| count head | Predicts how many hits a particle leaves (1 to 48). |
| incidence head | Predicts whether a particle leaves any trace at all, in the tracker and in the calorimeter. |
| calo v1 / v2 | Two versions of the calorimeter training data, not two models. v1 was 2-D and split showers into fragments. v2 is 3-D, and each shower is assigned to the particle that entered the calorimeter. |
| baseline (calo) | The calorimeter model in which each cell is drawn independently, given the particle and a per-shower summary. |
| A-prime | A calorimeter model in which a shower's cells attend to one another (set attention), and each cell's energy is generated jointly with its position. It has two variants: *cross*, where cells see each other, and *self-only*, where each cell sees only itself (a matched control). |

**Evaluation**

| term | meaning |
|---|---|
| gate | The classifier test described below. |
| count-sampled gate | The tracker gate with hit counts drawn from the count head instead of taken from truth. Scripts call it "honest". |
| snap / collision / merge | Generated calorimeter points are moved onto the nearest real cell (snap). When two points from one shower land in the same cell, that is a collision, and the two are summed (merge). Real showers almost never collide (0.03% of cells). |
| resolver | Post-processing that moves each colliding point to the nearest free neighbouring cell. |
| marginals vs dependence | The gate's error can be split in two: each feature's own distribution is wrong (marginals), or the relationships between features are wrong (dependence, also called the copula). `scripts/calo/calo_gate_diagnose.py` measures each. |
| coherence | Whether a shower's cells are spatially correlated with each other, as real hadron showers are. |
| `frac_near_floor` | The fraction of a shower's cells just above the zero-suppression threshold. For a long time it was the feature that best separated real from generated calorimeter events. |
| seed | The random seed of one training run. Different seeds of the same configuration give different gate values (see the noise floor below). |

### How it is measured

ACTS-level validation was deferred, so the working measure is a classifier two-sample test:

1. For each real event, generate a response for every particle in it, using the same particle list.
2. Compute summary features for each event, for both the real and the generated version.
3. Train a small MLP (2×64, SiLU, 800 Adam steps, 50/50 split) to tell real from generated
   (`scripts/baselines/tracker_v1/tracker_honest_gate.py:107-117`; the calorimeter uses the same
   classifier).
4. Report the AUC on the test half.

**Gate features**
- **Tracker:** hit count, mean and spread of layer and radius, spread of z, fraction of hits in the
  inner layers, and hits per particle.
- **Calorimeter:** 8 to 12 energy, multiplicity, width, and depth features. Near an AUC of 0.95 the
  composite number saturates; in that range, quote the marginals/dependence split instead.

**Noise floor.** Treat smaller single-run differences as noise:
- Tracker, retraining from scratch: about 0.05.
- Calorimeter, pooled all-species models on calo v2 data: 0.02 to 0.05.
- Calorimeter seeds have differed by as much as 0.11 on calo v1 data. Every A-prime variant has
  only one seed.

**Not yet built:** full-event assembly at μ = 30 to 200 with a noise model; a two-sample test on
overlaid full events; and any gate that scores the tracker and calorimeter together.

---

## 2. How the approach got here

The project went through three approaches. Each change was a response to a specific failure.

1. **Whole-event generation.** The first attempt was a two-stage set-diffusion model (git tag
   `diffusion-baseline`). It was followed by a series of models (branch `v7-caloset`) that
   tokenised whole events and generated them autoregressively, with a diffusion model over voxels
   for the calorimeter.
   - Direct regression and explicit physics models (helix and shower parameterisations) did not
     train stably.
   - The calorimeter diffusion model stopped improving.
   - The fully tokenised model got the number of tracks exactly right 72% of the time, but the
     tracks themselves were incoherent.
   - **Lesson:** generating whole events spends the model's capacity on bookkeeping. That led to
     the move to per-particle models. None of these numbers can be compared with the gate.

2. **Per-particle models** (branch `flow-response`, carried into `main`).
   - **Tracker.** v1 reached 0.77, then stalled because generated hits drifted steadily outward.
     The fix was a change of representation, not a training trick: v3 predicts a module (a
     discrete choice, so the radius cannot drift) plus a bounded position on it. The remaining
     drift was then shown to be exposure bias. The model is trained on true hit histories but
     generates from its own, so its errors compound. Training on partly self-generated histories
     (scheduled sampling) fixed it and brought the gate to 0.61.
   - **Calorimeter.** A point-cloud flow model in the style of CaloClouds worked well for photons
     early on. Extending it to all particle types exposed problems with the training data rather
     than the model: showers had been split into fragments, the depth coordinate had been dropped,
     and electrons and positrons (48% of the energy) were not modelled. Rebuilding the data
     (calo v2) changed every number.

3. **Calorimeter cell structure.** Snapping generated points onto the real cell grid showed that
   generated cells collide far more often than real ones. The collisions come from the model
   drawing cells independently, not from cells being packed too densely: generated cells are
   actually *more* spread out than real ones. That motivated A-prime, in which cells attend to each
   other. A-prime reproduces real cell spacing and hadron coherence for the first time, but it
   collides 4× more often. The collision resolver recovers the gate. Whether the resolver is
   acceptable is the main open decision.

The incidence head and the secondary-particle studies were built along the way. Their state is in
§3.4 and §3.5.

---

## 3. Current state per component

Checkpoint paths are relative to `$GENPU_DATA/checkpoints/`.

### 3.1 Tracker

- **Best model:** v3 with scheduled sampling, `tracker/surface_ms_v3_ss/checkpoint_050000.pt`,
  with the count head `tracker/count_head_d0_selfnorm.pt`.
- **Gate:** 0.617 on held-out shard 5 (`jobs/tracker/tracker_metrics.sh`). Quote this figure.
  - The often-cited 0.6105 (`jobs/tracker/gate_ms_honest.sh`) is scored on shard 0, which was part
    of the training data.
  - Pions only: 0.596.
- **Caveats:**
  - v1's 0.77 was never re-run through the current gate code, so the comparison is assumed to be
    like-for-like but has not been checked.
  - Training had not converged: 25k steps gave 0.66 and 50k gave 0.61.
- **v4 (helix-based, pions only):** `tracker/helix_pion_v4/checkpoint_050000.pt`. Its tracks are
  coherent by construction, but its gate is worse (0.78) because 18.5% of low-pT tracks are clipped.
- **Open questions:**
  - The module frame is not rotated (§6.2).
  - The position heads never see which module was sampled. The effect of that is untested.
  - Choosing between v3 and v4 needs ACTS reconstruction, which needs the `tracks` data subset
    (not yet downloaded).
  - 44.7% of modelled charged particles leave exactly one hit. Should they be in scope?

### 3.2 Count head

- Predicts the number of hits as a category from 1 to 48. The distribution matches: for pions the
  mean is 10.06 generated vs 9.97 real.
- It **cannot predict 0**. Particles with no hits have to come from the incidence head; 59.6% of
  particles leave no tracker trace.
- The checkpoint stores its own input normalisation. Recipe: `jobs/tracker/count_head.sh`.

### 3.3 Calorimeter

All results below use calo v2 data, all 17 particle types, held-out shard 5,
`--max_cells 4096 --snap_cells`, and one seed each.

| model | checkpoint | gate (cells merged) | gate with resolver |
|---|---|---|---|
| baseline | `calo_flow/multispecies_v2_s0/checkpoint_060000.pt` | 0.945 | 0.935 |
| A-prime self-only | `calo_flow/ms_aprime_selfonly_s0/checkpoint_060000.pt` | **0.905** | 0.894 |
| A-prime cross | `calo_flow/ms_aprime_cross_s0/checkpoint_060000.pt` | 0.936 | **0.787** |

- A-prime cross is the only model that reproduces real cell spacing and hadron coherence. Its
  higher collision rate (13% of points, vs 3.6% for baseline) accounts for the whole gap between
  0.936 and 0.787 (EM: *calo-aprime-merge-explains-cross-gate-CONFIRMED*).
- The resolver result has a limit. The gate's features are per-event sums and widths, and moving a
  point one cell over changes none of them. So the gate cannot say whether the resolver's
  placements are realistic.
- Models trained on electrons and positrons alone do better on those particles than the pooled
  model: `electron_v2_s{0,1}` score 0.81, and `ele_noatom_s0` scores 0.817 with the best
  per-cell energy match recorded.
- A-prime is about 6× slower than baseline (about 205 vs 36 µs per particle).
- **ECAL vs HCAL** (EM: *calo-ecal-hcal-step-vs-shower-physics*):
  - The ECAL cell geometry is solved and validated against the ODD description.
  - HCAL snapping is 97.4% consistent; the remainder is cell assignment at the boundaries between
    detector faces.
  - Electromagnetic showers need only the average shower profile. Cell-to-cell correlation
    matters only for hadrons.
- **Defect shared by every model:** the spread of shower widths (`width_std`, about 0.67 AUC on its
  own).

### 3.4 Incidence head

- Two probabilities from a shared network: does the particle leave a tracker trace, and does it
  leave a calorimeter trace. Checkpoint: `incidence/incidence_s0.pt`.
- AUC 0.999 and 0.989, well calibrated (ECE below 0.001).
- **One seed, and not yet used in generation.**
- Only 9.2% of particles are seen by both subsystems. The outcome is about 94% determined by
  energy, vertex position, and particle type.

### 3.5 Secondary particles

- **Size of the gap:** 74% of particles are secondaries. They produce 60% of tracker hits, and 46%
  of calorimeter energy is deposited by particles conditioned on a secondary.
- **Prototypes match the truth at one level of the cascade:**
  - photon conversion fraction: 0.615 generated vs 0.615 real;
  - pion nuclear-interaction fraction: 0.438 vs 0.439, with daughter multiplicity 3.07 vs 3.09;
  - conversions were passed through the tracker model end to end.
  - Code: `scripts/spikes/cascade/`; design notes: `scoping_secondary_cascade.md`.
- **Chosen design:** generate primaries only, then apply one learned recursive model, conditioned
  on [log E, η, production radius, production z, particle type], about 3 to 4 times. Three levels
  of the cascade account for 96.5% of tracker hits, and depth in the cascade adds nothing once
  energy and position are known (EM: *cascade-one-recursive-model-CONFIRMED*). The argument for
  this design is a self-contained generator, not speed.
- **Untested:** running more than one level, and how errors compound across levels.
- **Missing conditioning:** φ is not used in `build_conversion_slice.py:54`, and the charged
  particle's helix path is not captured.

### 3.6 Full-event assembly

- Not started.
- The calorimeter gate double-counts cells shared between particles: 3.5% of cells with one
  collision per event, more at higher pileup.

---

## 4. Ideas that were tried and failed

Each idea below was a reasonable thing to try, was tested, and did not work. They are listed so
they are not repeated without a new argument.

### Tracker

| idea | result | why it failed |
|---|---|---|
| Fix v1's outward drift with training or sampling changes: lower sampling temperature, a learned bias placing the first hit, random noise on the fed-back history, the helix-expected z as an extra input, or longer training (150k steps). | None got the gate below 0.77. The z input reduced drift by only 10%. | The drift came from the representation. v1 predicts a radial offset within a layer that can grow without bound. Changing the representation (v3) fixed it. |
| Place one-hit particles with a separate physics rule instead of the autoregressive model. | No better than the model it was added to. | It fixed each feature's distribution but broke the relationships between them. |
| Carry an explicit direction state from step to step (tracker v2). | Worse. | Feeding back its own state amplified errors. Its training data also had the event-join error (§5), so the result is not clean. |
| Anchor the start of the v3 hit sequence on the vertex. | Dropped. | The "first hit too far in" symptom came from mixing populations (tracks that start in the endcap), not from a real defect. |
| Predict the deviation from an analytic helix (v4). | Coherent tracks, but gate 0.78. | The analytic helix breaks down for low-pT curling tracks, and 18.5% of them are clipped. Fixable, and still open (§6.6). |

### Calorimeter: energy and the zero-suppression threshold

| idea | result | why it failed |
|---|---|---|
| Condition cell energies on the sampled shower total, or rescale cells to add up to it ("partition"). | Photon gate went from 0.557 to 0.82–0.94. | Each cell's energy becomes a sharp function of a noisy input. Totals improve, but each cell's energy distribution gets worse. |
| Express point positions in units of each shower's own width. | Worse. | 83–93% of the width variation comes from where the shower core lands, not from the shower itself. |
| Give each output head its own conditioning network. | Helped pions and e±; photons got worse (0.558 to 0.680, confirmed with longer training). | Not a failure overall, but not a universal improvement. |
| Choose the helix anchor point by pT, or feed the anchor type to the shower model. | Gate worse. | It made the target discontinuous. |
| Make cells depend on each other to fix `frac_near_floor`. | Rejected at the time. | Real data shows almost no extra variance in this quantity for such a model to capture. The defect was in showers of one or two cells. Cell-to-cell dependence later returned for a different reason (spatial coherence) and became A-prime. |
| Rescale cell energies after generation to fix one-cell showers. | Mechanism confirmed, rejected as a fix. | It changes every cell's energy to fix a defect that lives in the smallest showers. |
| A separate point mass placing cells exactly at the threshold ("floor atom"). | Removing it changed nothing and improved the per-cell energy fit. | Real cells never sit exactly at the threshold, so its premise was wrong. The replacement is a distribution truncated at the threshold (§6.4). |
| Bin the probability of near-threshold cells by cell count. | The apparent gain was seed noise. | |

### Calorimeter: conditioning and structure

| idea | result | why it failed |
|---|---|---|
| Condition the calorimeter on where the generated track ended. This was the original plan's intended novel contribution ("Phase 4"). | Not built. | At best a 1.2× improvement in η and none in φ, for a minority of particles. That is an upper bound measured with the *real* track endpoint; a generated endpoint adds the tracker's own error. |
| Fix collisions by making shower cores less dense. | Ruled out. | Generated cells are already 2.1× *more* spread out than real ones. Collisions come from cells being independent, not from density. |
| Generate cell IDs directly with a classifier over all cells. | Ruled out. | There are about 2×10⁷ cells. |
| Send EM and hadron showers to separate models. | Ruled out. | Coherence varies continuously across particle types. One attention model conditioned on particle type covers both. |
| A mixture of per-species experts; a separate flow (ShowerFlow) for the per-shower summary. | Planned, never run. | Superseded by the pooled, type-conditioned model and by A-prime. |

---

## 5. Traps in the data and code

Each of these has produced at least one wrong result. Check new work against this list.

**Data**
1. **Join source tables by `event_id`, never by row index.** Joining by row index gives 0%
   agreement and raises no error. `preprocessing.py` does it correctly.
2. **Hit order inside the preprocessed shards is arbitrary.** Only the slice builders sort hits from
   inner to outer (`scripts/data/build_tracker_surface_slice.py:85`). Anything that reads
   `tracker_hits_flat` directly must sort first: the last stored hit is not the outermost.
3. **A module is identified by (volume, layer, surface).** `surface_id` alone repeats across
   layers.
4. **The preprocessed shards lack each particle's own ID**, so the parent–child tree cannot be
   rebuilt from them. Use the `shard_XXXX_pids.npz` files from `scripts/data/build_cascade_graph.py`.
5. **Almost every particle has a parent field set.** That does not make it a secondary: about 27%
   are primaries. `pileup_generator_plan.md:363` still quotes the wrong figure (91.6% secondaries).
6. **`perigee_d0` and `perigee_z0` are non-finite for 56% of charged particles.** A run that went
   NaN because of this still wrote a checkpoint and reported perfect calibration.
7. **In calo v2 data, column 2 is depth and energy is the last column.** In v1 data column 2 is
   energy. Always read energy as `pts[:, -1]`.

**Evaluation**

8. **Pass `--max_cells 4096 --snap_cells` to every calorimeter evaluation.** Older checkpoints
   default to 128 cells per shower, which silently drops 7% of cells, mostly from hadrons.
9. **Wrap Δφ into (−π, π].** Unwrapped Δφ made the width metrics wrong (`width_std` read 0.50 when
   it was 0.70).
10. **Gate features depend on how showers are defined.** Never compare calo v1 and calo v2 gate
    numbers.
11. **Normalise each model's inputs with its own training statistics.** A count head fed inputs
    normalised with another dataset's statistics appeared to undercount pions. Saved checkpoints
    now carry their own normalisation.
12. **Check the noise floor** (§1) before reading a small difference as a result.

**Tooling and compatibility**

13. A lazily loaded `NpzFile` decompresses on every access, about 150× slower. Load each array
    once.
14. Preprocessing writes 6-column tracker hits, but the training shards have 5 columns. Shard 5 was
    converted by hand.
15. `--pos_transform quantile` crashes on 3-D calorimeter data.
16. The old `pion_v1` and `pion_v2_long` checkpoints cannot be loaded. Old calorimeter checkpoints
    load with the floor atom switched on.

---

## 6. Open problems and next steps

These are in priority order. Where the project's own notes disagree, that is stated; resolving it
is your call.

1. **Calorimeter collisions** (EM: *calo-aprime-collision-resolver-recovers-full-gate*).
   1. Measure cell spacing and coherence on A-prime cross after the resolver has run.
   2. If they hold up, accept the resolver as part of cell snapping. If not, make the model avoid
      occupied cells itself, for example by generating cell tokens without replacement. That
      option depends on the HCAL endcap grid being accurate.
   3. Either way, train a second seed of both A-prime variants.
   4. Explain why self-only shows partial coherence (1.29, where about 1.0 was expected).
   - *Disagreement:* an earlier rule says not to post-process merged cells, and one entry keeps
     0.936 as the reportable number. The resolver entry calls cross plus resolver the best
     calorimeter model.
2. **Rotate the tracker's module frames** (EM: *tracker-v3-local-frame-is-not-rotated*).
   - v3's positions are centred and scaled per module, but on the global axes; they are not rotated
     into each sensor's plane. As a result, generated hits sit 2 to 7 mm off the silicon, where
     real hits sit exactly on it.
   - To fix: rebuild `module_geometry.npz` with per-module rotations, rebuild the slice, and
     retrain. This is also needed before any ACTS comparison.
   - *Disagreement:* PIPELINE.md §5 reports no within-module correlation (0.001), and the entry
     above reports perfect correlation (1.000). The first is for standardised offsets, the second
     for raw barrel coordinates. Reconcile them before building.
3. **Connect the incidence head** to both subsystems, so that particles with no trace are generated
   rather than taken from truth. Train a second seed first.
4. **Calorimeter energy near the threshold.**
   - Replace the removed floor atom with an energy distribution truncated at the threshold.
   - Make near-threshold behaviour depend on the shower's energy scale and on particle type.
   - Recover the e± accuracy lost by pooling all particle types into one model.
5. **Calorimeter geometry follow-ups:** cell assignment at face boundaries; snapping endcap depths
   to the layer planes; layer-by-layer energy and cell-level metrics; asking ColliderML to restore
   the `cellID` field.
6. **Tracker follow-ups:** fix v4's low-pT tail; run ACTS reconstruction to choose between v3 and
   v4; re-run v1 through the current gate; train v3 for longer.
7. **Secondary-particle generator.** Needed before any fast-simulation claim.
   - *Disagreement on ordering:* `scoping_secondary_cascade.md` §5 and STATUS.md put it after event
     assembly; EM: *cascade-depth-and-primaries-in-scoping* puts it first.
8. **Full-event assembly** (superposition, noise, μ) and a full-event two-sample test. Not started.

---

## 7. Which documents to trust

| document | status |
|---|---|
| PIPELINE.md | Most reliable: derived from the code, with file and line references. Known stale points: §5 says A-prime has no trained model (it has), and it names `tracker_ar.py` for v3 (it is `tracker_module_ar.py`). |
| experiment-memory/ | Reliable per entry, but check for a later entry on the same topic. |
| STATUS.md | Running log. Parts are stale (below). |
| TRACKER_GATE_FINDINGS.md | Accurate for tracker v1 only. |
| pileup_generator_plan.md | The original intent, not what was built. The calorimeter is built as (η, φ, depth) plus snapping, not as continuous (x, y, z, E). |
| archive/docs/ | Superseded plans. History only. |
| CLAUDE.md | Notes for AI coding assistants. Its tracker number (0.77) and two-stage framing are out of date. |

**Stale parts of STATUS.md:**
- The "Open threads" section still lists:
  - "count head is wrong for pions" (it was a normalisation mismatch);
  - "generalise v3" (done);
  - the original Phase 4 framing (corrected);
  - HCAL "12% off-grid" (mostly retracted after cell snapping).
- The early calorimeter sections present calo v1 results as the best.
- The "NOT committed to git" and `particle_ids` "BLOCKER" notes are stale.

**Unresolved inconsistencies:**
- The calo v2 and A-prime evaluations do not consistently record whether energy rescaling
  ("partition") was on or off.
- Two values are recorded for `frac_near_floor` on pooled v2 (0.56 and 0.73–0.74).
- Two values are recorded for cells per shower (17.9 and 19.8).

---

## 8. Practical notes

**Compute.** Most jobs finish within an hour on one A100 80 GB GPU. The `#SBATCH` lines in `jobs/`
show what each step needed.

**Storage.**
- `$GENPU_DATA` totals 28 GB: checkpoints 2.2 GB, slices about 10 GB, preprocessed shards 4 GB,
  particle tables 8.8 GB.
- The raw cache on Della holds **two complete copies** of the ColliderML download (about 3.6 TB
  each): `genpu_cache/CERN___collider_ml-release-1/` and
  `genpu_cache/datasets/CERN___collider_ml-release-1/`. Some jobs read one copy and some the other.
  After checking they are identical, one copy can be deleted.

**Checkpoints.** `checkpoints/` holds every model ever trained. The current best ones are listed in
§3 and in the README.

**Files with no job that produces them:**
- `gate_features/aprime_nosnap10_{baseline,cross,selfonly}.npz`, needed by
  `jobs/calo/calo_aprime_resolve.sh`;
- the preprocessed shards 0–2;
- several measurements made interactively and cited in PIPELINE.md (§5, §7 2a, §7 4a) and in
  EM: *tracker-v3-local-frame-is-not-rotated*.

**Archive.** Code in `archive/` is unmaintained and may not run from its new location. To run it,
check out the tag `pre-handover-reorg`. [archive/README.md](archive/README.md) lists every move.
