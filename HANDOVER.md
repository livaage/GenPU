# GenPU handover — research state as of 2026-11-28

For whoever continues this work. [README.md](README.md) covers setup, data and how to rerun things;
this document covers **where the research stands**:

1. what the project is trying to do and how it is measured;
2. how it got here;
3. the current state of each component;
4. what failed, and why;
5. the bugs that already produced wrong results once;
6. what to do next;
7. which documents to trust.

Citations:
- "EM/…" means a file in `experiment-memory/`. Entries are dated and append-only, so a later entry can overturn an earlier one; this document follows the latest.
- Paths inside entries predate the 2026-11-28 reorganisation. [archive/README.md](archive/README.md) maps old paths to new ones.
- Gate AUCs: 0.5 is perfect, lower is better.

---

## 0. The short version

- **What exists:** per-particle detector response given *truth* particles.
  - Tracker: tokenised autoregressive model over detector modules.
  - Calorimeter: flow-matching point cloud, snapped to ODD cells.
  - Both condition on the full Geant4 particle list, secondaries included.
  - There is no particle-level (Stage-1) generator, no tracker–calo coupling and no full-event assembly yet.
- **Best numbers:**
  - Tracker honest gate: 0.61, down from 0.77 for v1. 0.617 held-out.
  - Calo all-species gate: 0.90–0.94. 0.79 with an attention model plus a collision resolver whose legitimacy is an open decision.
- **The three most valuable next steps**, as the documents rank them:
  1. Calo: decide on or replace the A-prime collision resolver (§6.1).
  2. Tracker: rotate the v3 module frame so generated hits stay on the silicon plane (§6.2).
  3. Wire the already-trained incidence head into both subsystems (§6.3).
- **Before trusting any number, read §5.** At least five results in this project's history were artefacts of joins, sort order, wrap-around or normalisation bugs.

---

## 1. Goal and how it is measured

**Goal** (`pileup_generator_plan.md`, "Goal"):
- **Input:** generator-level min-bias particles.
- **Output:** tracker hits plus calorimeter cell deposits, at hit level, for overlay onto hard-scatter events.
- **Pileup:** enters only by superposing K ~ Poisson(μ) PU0 vertices.
- **Training data:** the pre-simulated ColliderML `pileup_only_pu0` sample. No new Geant4 production. "Single-particle" samples are isolated-particle slices made by truth association.

**What it is today** (PIPELINE.md §0, §7 gap 4a): detector response *given a truth particle list*.
- PIPELINE.md says the gate numbers "are honest for that object and only that object. Do not report them as fast-simulation performance."
- A fast-sim claim needs the cascade generator (§3.5). About 73% of particles are non-primary.

**The acceptance gate.** ACTS reco-level validation was deferred (plan kickoff decision 1). The working gate is a **classifier two-sample test**:
1. Superpose per-particle generated responses into events.
2. Compute per-event summary features, for real events and for generated events built from the *same* events' particle lists.
3. Train a 2×64 SiLU MLP: 50/50 split, 800 Adam steps (`scripts/baselines/tracker_v1/tracker_honest_gate.py:107-117`; the calo gate uses the same classifier).
4. Report the test-half AUC.

**"Honest"** means no truth crutches. On the tracker, the count head *samples* n_hits instead of using the true count. Example: pions honest 0.806 vs truth-count 0.757.

**Gate features:**
- **Tracker base-8:** n_hits, layer mean/std, r mean/std, z std, frac_inner (layer<12), hits per particle.
- **Calo:** `event_gate_auc`, 8 energy/multiplicity features, plus width (2026-08-13) and depth (v2). Since 2026-08-25 it is decomposed into marginals vs dependence (`scripts/calo/calo_gate_diagnose.py`). Near ~0.95 the composite saturates, so quote the decomposition (PIPELINE.md §6).

**Noise floor.** Treat single-run deltas below these as noise:
- Tracker, from-scratch retrains: ~0.05.
- Calo e± seed spread: ~0.11 on v1 (EM/2026-08-24-floor-band-decomposition-and-seed-replicate.md), 0.003 single-species v2, 0.023–0.046 pooled v2.
- A-prime model-seed noise: has reached 0.11 (EM/2026-09-28).

**Not yet done:**
- **M3:** event assembly, with superposition, a noise process and μ ∈ {30, 60, 140, 200}.
- **M4:** two-sample test on overlaid full events, eventually ACTS.
- **No combined tracker+calo event gate exists.**

---

## 2. How it got here

**Branches:**
- `main` was the April 2026 two-stage set-diffusion baseline, now tag `diffusion-baseline` (described in `archive/docs/pileup_generation_plan.md`).
- `v7-caloset` is the v1–v7 tokenized-AR line.
- Since 2026-07-06 all work has been on `flow-response`: per-particle heads, tracker AR, calo flow matching.

**Before the pivot (v-line,** `v7-caloset:README.md`**):**
- Direct regression and physics helix/shower models were untrainable (NaNs).
- v1–v4: hybrid AR + voxel-diffusion calo. The diffusion calo plateaued (loss ≈ 0.53, not an AUC).
- v5/v6: fully tokenised. Track count matched exactly 71.7% of the time, but the tracks were incoherent.
- None of these numbers are comparable with the gate.

**Tracker line (flow-response)**

| date | step | headline | source |
|---|---|---|---|
| 07-08 | first event gate (pions, truth counts) | 0.997 (exposure bias) | plan M1 |
| 07-09 | absolute positions + vertex-anchored seed; 128 → 512 bins | 0.855 → 0.756 | git 9e4e128, d29de96 |
| 07-12–14 | tracker v2 (state-carrying AR + stop head) | direction supervision 0.58 → 0.65; state feedback backfires | `archive/docs/tracker_v2_impl.md` |
| 07-14 | **event-join bug found** (§5.1); honest pion gate | 0.806 | git f362ca3 |
| 07-15 | **v1 milestone**: honest, all charged species | **0.77** | TRACKER_GATE_FINDINGS.md |
| Jul | v1 drift fixes: temperature, single-hit placement, vertex anchoring ×2, jitter, momentum-z, 150k steps | all failed | TRACKER_GATE_FINDINGS.md "What we tried" |
| 08-06 | **v3 surface-local**: token = one of 18,824 (volume, layer, surface) modules + local coordinates | matched pion 0.9996 → 0.80 | EM/2026-08-06-surface-local-tracker-v3.md |
| 08-10 | teacher-forcing test proves exposure bias → **scheduled sampling** | pion honest 0.596 | EM/2026-08-10-v3-exposure-bias-scheduled-sampling.md |
| 08-10 | **all-species v3 + SS** | **0.6105** (shard 0) | EM/2026-08-10-all-species-v3-ss-beats-deliverable.md |
| 08-10 | v4 helix anchor (layer + deviation from analytic helix) | coherence fixed, gate regressed to 0.78 | EM/2026-08-10-helix-anchor-prebuild.md |
| 09-07 | v3 "local" frame found to be **not rotated**; generated hits sit off the silicon plane | 2.35 / 6.54 mm off-plane vs real 0 | EM/2026-09-07-tracker-v3-local-frame-is-not-rotated.md |

**Calo line (flow-response)**

| date | step | headline | source |
|---|---|---|---|
| 07-06 → 07-09 | CaloClouds-style flow spike; photon gate 0.994 → ~0.55 (energy mixture, quantile norm, count dither) | GO | plan M2 |
| 08-12/13 | held-out audit (shard 5); species census (e± = 48% of energy, unmodelled) → 17-class multispecies; width added to gate | photon 0.557 → 0.805 once width is visible | EM/2026-08-12-*, 2026-08-13-* |
| 08-14 | `helix_at_z` sign bug fixed; **Phase 1** truth-helix-anchored core | e⁻ 0.746, π 0.806 (v1, 2-D) | EM/2026-08-14-phase1-helix-anchored-core-RESULT.md |
| 08-14 → 08-16 | anchor conditioning, auto-anchor, separate trunks, log-n, floor buckets, partition | all failed or partial (§4) | |
| 08-24 | **data-contract audit**: calo pipeline was 2-D, "showers" were over-split fragments, depth discarded → **v2 slice** (re-attributed to the calo-incident ancestor, 3-D) | e± 0.81 (not comparable to v1) | EM/2026-08-24-calo-v2-first-3d-model.md |
| 08-25 | gate decomposition: the defect is mostly *dependence* (copula 0.70 vs marginals 0.60); pooling species costs 0.08–0.10 on e± | | EM/2026-08-25-* |
| 08-27 | ECAL/HCAL step; coherence is hadron-only; the "floor pile" does not exist | | EM/2026-08-27-* |
| 09-07 | floor atom removed; `--energy_pos` mechanism confirmed | | EM/2026-09-07-* |
| 09-15/16 | ODD cell geometry derived and confirmed against the XML; snap-to-cell; cell-cap and wrap bugs found; generated cells *sparser* than real | snapped all-species 0.946 | EM/2026-09-15-*, 09-16 |
| 09-28/29 | **A-prime** (set attention + joint log-E flow): cross-attention gives coherence but 13% cell collisions; a collision resolver recovers the gate | cross 0.936 merged / **0.787** resolved; self-only 0.905 | EM/2026-09-28-*, 2026-09-29-* |

**Other heads:**
- **Count head**, built 07-14. The 08-06 "pions undercounted" result was a normalisation mismatch; fixed 08-10.
- **Incidence head**, 08-24.
- **Cascade spikes**, 07-08; direction set 08-24.

---

## 3. Current state per component

### 3.1 Tracker

**Best: v3 surface-local + scheduled sampling.**
- Checkpoint: `checkpoints/tracker/surface_ms_v3_ss/checkpoint_050000.pt`. Count head: `count_head_d0_selfnorm.pt`.
- Honest gate **0.6105** vs v1 0.77; pion-only 0.596.

**Caveats:**
- **The 0.6105 is in-sample.** `jobs/tracker/gate_ms_honest.sh` scores `--shard 0`, and the slice was built from shards 0–2. "Honest" there means count-driven, not held-out.
  - The held-out metric suite on shard 5 (`jobs/tracker/tracker_metrics.sh`) gives **0.617**, so the result holds. Quote the held-out figure.
- **v1's 0.77 was never re-run through the current gate.** Like-for-like is claimed but unverified (EM/2026-08-10 caveat).
- Training was not converged (val_surf 2.62; 25k steps gave 0.66, 50k gave 0.61).

**Best coherence: v4 helix** (`helix_pion_v4/checkpoint_050000`, pions only, gate 0.78). An 18.5% clipped low-pT tail inflates r_std.

**Open:**
- **(a)** Rotated module frame, see §6.2.
- **(b)** The position heads never see the sampled module embedding. Untested.
- **(c)** v3 vs v4 needs reco-level ACTS. That needs the `tracks` subset, which is not downloaded.
- **(d)** Fix v4's tail.
- **(e)** Longer v3 training.
- **(f)** Tracker incidence is not wired in.
- **(g)** 44.7% of modelled charged particles are 1-hit stubs. In scope?

### 3.2 Count head

- Categorical P(n_hits | particle) over 1..48. Matches the n_hits shape (mean 10.06 vs real 9.97 for pions; EM/2026-08-10).
- It **cannot emit 0**, so zero-hit particles must come from the incidence head. The tracker zero-trace rate is 59.6%.
- **Fixed during handover:** the trainer did not bake the input normalisation into the model, so the checkpoint in use had been patched by hand.
  - `scripts/tracker/count_head_experiment.py` now does it.
  - Applied to the original `count_head_d0.pt`, the new save logic reproduces `count_head_d0_selfnorm.pt` exactly.
  - `jobs/tracker/count_head.sh` is the recipe.

### 3.3 Calorimeter

There are two incomparable eras. Gate features are partition-dependent, so v1 and v2 numbers cannot be compared (EM/2026-08-24-gate-features-are-partition-dependent.md).

- **v1 (2-D, fragment "showers"), superseded:** Phase 1 anchored models (`pion_anchor`, `electron_anchor`). Its "e± core solved" headline was carried by born-inside fragments (EM/2026-08-24-phase1-headline-carried-by-fragments.md).
- **v2 (3-D, re-attributed), current.** All 17 species, held-out shard 5, `--max_cells 4096 --snap_cells`, one model seed each:

| arm | checkpoint | merged gate | resolved (diagnostic) |
|---|---|---|---|
| baseline | `calo_flow/multispecies_v2_s0/checkpoint_060000.pt` | 0.9451 | 0.9346 |
| A-prime self-only | `calo_flow/ms_aprime_selfonly_s0/checkpoint_060000.pt` | **0.9045** | 0.8942 |
| A-prime cross | `calo_flow/ms_aprime_cross_s0/checkpoint_060000.pt` | 0.9361 | **0.7867** |

- Dedicated single-species e± v2 models do better than pooled: `electron_v2_s{0,1}` 0.81, and `ele_noatom_s0` 0.817 with the best cell-energy match on record.
- A-prime is opt-in and ~5.8× slower (36 → ~205 µs per particle).

**ECAL vs HCAL** (EM/2026-08-27-calo-ecal-hcal-step-vs-shower-physics.md; PIPELINE.md §3):
- ECAL is 71.5% of the energy, at 5.05 mm layer pitch. HCAL is 28.5%, at 51 mm, with a 3.06× cell-energy step.
- ECAL cell geometry is closed and validated. HCAL is confirmed against the ODD XML and snaps at 0.974; the residual is face-boundary assignment.
- Coherence is a hadron property: EM showers need only the one-point profile.
- `width_std` (~0.67) is a standing defect on every arm.

### 3.4 Incidence head

- Two Bernoullis, P(tracker trace) and P(calo trace), on a shared trunk: `checkpoints/incidence/incidence_s0.pt`.
- AUC 0.9993 / 0.9890, ECE < 0.001. It reproduces the 3-way joint to ~1e-4 (EM/2026-08-24-incidence-head-WORKS.md).
- **One seed; not wired into generation.**
- Only 9.2% of particles are seen by both subsystems, and the outcome is ~94% deterministic in (log E, |vz|, species, vr) (EM/2026-08-24-subsystem-visibility-census.md).

### 3.5 Cascade / secondary generation

- **Gap:** 73.8% of particles are non-primary. They deposit 59.7% of tracker hits; 45.7% of calo energy is conditioned on a secondary (PIPELINE.md §7 4a).
- **Spikes matched truth** at one level:
  - conversion fraction 0.6153 → 0.6148;
  - pion nuclear interaction fraction 0.4384 → 0.4391, multiplicity 3.07 → 3.09;
  - the conversion loop closed through the tracker head.
  - Sources: `scoping_secondary_cascade.md`; scripts in `scripts/spikes/cascade/`.
- **Direction set 2026-08-24: primaries in, with a learned cascade.**
  - One recursive model on [log E, η, vr, vz, pdg].
  - The cascade is shallow: 3 levels carry 96.5% of tracker hits.
  - Sources: EM/2026-08-24-cascade-depth-and-primaries-in-scoping.md, …-cascade-one-recursive-model-CONFIRMED.md.
  - Note: the case for it is *architectural* (a self-contained generator), not speed.
- **Untested:** depth 2–4 and error compounding.
- **Conditioning gaps:** no φ in `build_conversion_slice.py:54`, and the charged helix path is not captured.

### 3.6 Full-event assembly

- Not started (PIPELINE.md §7 gap 5).
- The calo gate double-counts cells shared between particles: 3.5% at PU0, more at higher μ.

---

## 4. What failed, and why

**Tracker**
- **v1 drift fixes**, none of which beat 0.77 (TRACKER_GATE_FINDINGS.md):
  - sampling temperature: worse, 0.865;
  - count-routed single-hit placement: 0.888, breaks the joint distribution;
  - vertex anchoring (two retrains): an additive logit bias cannot move the seed, and the seed was not the lever;
  - zero-mean input jitter vs a *directional* bias;
  - momentum-z feature: −10% drift only;
  - helix-z reparametrisation: retired 07-09;
  - 150k vs 70k steps: no gain.
- **The root cause took three tries.**
  1. Blamed the seed, then later-hit drift.
  2. Then shown to be an artefact of the unbounded ±60 mm layer residual (fixed by v3; EM/2026-08-06).
  3. Then, in v3, exposure bias (fixed by scheduled sampling; EM/2026-08-10).
- **Tracker v2 state feedback** backfires, and its slice used the buggy source join.
- **v3 vertex seeding** was dropped: the "too-inner seed" was a population artefact.

**Calo: energy and floor**
- **Energy head conditioned on the sampled global latent or partition:** much worse (photon 0.557 → 0.82–0.94). Cause: a sharp function of a noisy input (EM/2026-08-13-calo-energy-fix-2x2…).
  - The claim that "the energy tail drives pion 0.81" was falsified: physical bounds moved the gate by 0.000.
- **Width normalisation:** width is 83–93% core, not intrinsic (EM/2026-08-13-calo-width-in-global-FAILED.md).
- **Separate trunks:** photon regressed 0.558 → 0.680, and this was real, not undertraining.
- **Anchor conditioning and the auto pT-split anchor:** the mechanism was fixed but the gate got worse, from a discontinuous target (EM/2026-08-14-anchor-cond-and-auto-anchor-FAILED.md). The "missing multiplicity" explanation was itself later overturned.
- **The "cells need to know about each other" floor hypothesis:** falsified (EM/2026-08-16-floor-iid-test-FALSIFIED…), then reopened for *cross-feature* dependence on 2026-08-25.
- **Partition as the n=1 fix:** mechanism confirmed, delivery rejected.
- **Floor buckets:** the gain was seed noise.
- **The floor atom itself:** its premise was false (zero cells sit at log(5e-5), not in a zero-suppression pile). Removed, and it was not load-bearing (EM/2026-09-07-calo-floor-atom-removed…).

**Calo: conditioning and structure**
- **Phase 4, calo conditioned on the generated track's end state:** the plan's "novel contribution".
  - Falsified 08-16, reopened 08-24 (the premise pooled fragments), then re-settled 08-24: at most a 1.16–1.20× gain in η and nothing in φ.
  - Not built (EM/2026-08-24-q3-clean-phase4-resettled.md).
- **"frac_near_floor resolved by v2":** overturned. The marginal is right but the correlations are wrong, and pooling re-breaks it.
- **"Bremsstrahlung not needed"** (Phase 0) was reversed by Phase 1.
- **Collisions:**
  - "Tune the core density" was ruled out: generated cells are *sparser* than real (EM/2026-09-16).
  - "The generator under-merges" was reversed: it over-concentrates (EM/2026-09-15-…OVER-concentrates…).
- **Discrete cell-ID head:** off the table, vocabulary ~2×10⁷.
- **Decay head:** not needed in the truth-conditioned scope.

---

## 5. Bugs and pitfalls that already produced wrong results

Each of these happened at least once. Check new results against this list.

1. **Joining source tables by row index instead of `event_id`.** Agreement is 0.000.
   - It invalidated all July source-read diagnostics and resurfaced in a later probe as a fake ~12% π⁰ tracker rate.
   - `preprocessing.py` is correct. The scripts that did it are in `archive/dead/`.
2. **Hit order in stage2 shards is arbitrary.** An unstable sort, now fixed in code, but the shards on disk keep it.
   - The inner→outer r-sort happens only in the slice builders (`scripts/data/build_tracker_surface_slice.py:85` for v3, `scripts/baselines/tracker_v1/build_tracker_slice.py:87` for v1). Anything reading `tracker_hits_flat` directly must sort itself; "the last stored hit" is not the outermost.
3. **`surface_id` is reused across layers.** The module key is (volume, layer, surface). An arithmetic key collided and faked a ~500 mm tail.
4. **Stage2 lacked the particle's own id**, so the parent→child graph could not be rebuilt.
   - Fixed in code (`preprocessing.py:258`). Existing shards rely on the `shard_XXXX_pids.npz` sidecar from `scripts/data/build_cascade_graph.py`.
5. **Calo Δφ not wrapped** in `calo_metrics.py`. Every width/Δφ number before 2026-09-15 is affected: `width_std` 0.50 was really 0.70.
6. **v2 calo column order:** index 2 is depth and energy is last. This was silently misread twice (PIPELINE.md §3).
7. **`calo_metrics` recomputed the anchor from stage2**, which silently undid re-attribution. It now reads the slice.
8. **`--pdg_class` was ignored with `--real_slice`.**
9. **`helix_at_z` endcap sign bug:** every Phase 0b number was wrong. A silent fallback hid curlers (EM/2026-08-14-helix-endcap-sign-bug…).
10. **`sample_showers` cap of `max_cells=128`** destroyed 6.87% of cells, hadron-selectively.
    - Checkpoints made before 2026-09-15 still default to 128, so always pass `--max_cells 4096`.
11. **Count-head normalisation mismatch** faked "pion undercounting". An earlier one faked r_mean 162 / AUC 0.96. The trainer now bakes the normalisation (§3.2).
12. **Over-split calo showers:** grouping by direct depositor made 64.8% of "showers" into fragments, inflated further by a double count.
13. **The calo pipeline was 2-D despite a 3-D plan.** Depth was dropped in preprocessing.
14. **Gate features are partition-dependent**, so no v1↔v2 comparison is valid.
15. **Metric/mechanism conflation:** the frac_near_floor band is 92% mixture draws.
16. **"Has a parent" is true for ~100% of particles.** The 91.6% secondaries figure is wrong; ~27% are primaries. The wrong figure still appears in `pileup_generator_plan.md:363`.
17. **Non-finite `perigee_d0/z0`** for 56% of charged particles. A NaN run still wrote a checkpoint reporting "ECE 0.0000".
18. **Seed noise:** most single-run August calo deltas are uninterpretable (§1).
19. **Tooling traps:**
    - a lazy `NpzFile` decompresses on every access (~150× slower);
    - lattice-diagonal pitch estimates;
    - fixed-phase symmetry scans: "32 sectors" is really 16;
    - non-injective merge keys;
    - a double standardisation once faked 28% collisions.
20. **Format and compatibility:**
    - preprocessing writes 6-column tracker hits, but training shards are 5-column (shard 5 was converted by hand);
    - `--pos_transform quantile` crashes on 3-D slices;
    - old `pion_v1` / `pion_v2_long` checkpoints are unloadable;
    - old calo checkpoints load with the floor atom on.

---

## 6. Open problems and recommended next steps

In the order the documents rank them. Where documents disagree, this section says so; resolving that is your call.

1. **Calo A-prime collision handling** (EM/2026-09-29-calo-aprime-collision-resolver…; STATUS.md open threads).
   - First measure NN spacing and coherence on resolved cross-attention cells.
   - If they hold up, accept the resolver as the projection step. Otherwise learn exclusion (cell tokens without replacement); that is gated by HCAL-endcap grid quality.
   - Add a second seed, and explain self-only's coherence of 1.29.
   - *Disagreement:* a 09-15 rule says "do not fix the merge", and EM/2026-09-29-merge… keeps 0.936 as the deliverable, while the resolver entry calls cross + resolver the best calo generator on record.
2. **Tracker rotated module frame** (EM/2026-09-07-tracker-v3-local-frame-is-not-rotated.md; STATUS.md calls it the highest-value tracker item).
   - Rebuild `module_geometry.npz` with per-module rotation, then the slice, then retrain. It is also a precondition for ACTS.
   - *Disagreement:* PIPELINE.md §5 reports within-module correlation ρ = 0.001 and says not to fix the degenerate endcap z, while EM/2026-09-07 reports barrel |corr(x,y)| = 1.000. These are different statistics (standardised residuals vs raw plane geometry). Reconcile them before building.
3. **Wire in the incidence head** for both subsystems. That gives a genuinely honest full event. Replicate its seed first.
4. **Calo energy floor and edge.**
   - The truncated mixture at log(5e-5) was deferred until cell projection landed, and that has happened (09-15).
   - Floor coupling to the shower energy scale; per-species floor; the shared head's lost e± fidelity.
   - *Disagreement:* STATUS.md (09-07) says not to build truncation yet; the author's notes say to delete the dead floor code and build it.
5. **Calo geometry follow-ups:**
   - face-boundary assignment;
   - snapping endcap depths to planes (PIPELINE gap 3e);
   - layer-wise energy-fraction and cell-level metrics;
   - fixing the sector scan;
   - asking ColliderML to restore `cellID`.
6. **Tracker follow-ups:**
   - fix v4's tail;
   - ACTS reco to decide v3 vs v4 (needs the `tracks` subset);
   - re-run v1 through the current gate;
   - a longer v3 run.
7. **Cascade generator:** needed before any fast-sim claim.
   - *Sequencing disagreement:* `scoping_secondary_cascade.md` §5 and STATUS.md say build it after M3; EM/2026-08-24-cascade-depth… deliberately moves it ahead of M3.
8. **M3 assembly** (superposition, noise, μ) and **M4**: not started.

**Do not follow these stale next steps:**
- ShowerFlow for the GlobalHead (in `archive/docs/calo_tracker_coupling_plan.md` Phase 2; never run).
- Phase 4 as the "novel contribution" (refuted, §4).
- The multi-species mixture-of-experts (Phase 5).

---

## 7. Which documents to trust

| document | status |
|---|---|
| PIPELINE.md | Most reliable: derived from code, with file:line references. Its "last verified 2026-08-24" header predates later edits. §5 says A-prime has "no trained model yet" (trained 09-28) and maps v3 to `tracker_ar.py` (it is `tracker_module_ar.py`). Gap 3d is answered by EM/2026-09-07-calo-energy-pos-mechanism-CONFIRMED.md, and gap 4b's revisit trigger has fired. |
| experiment-memory/ | Reliable per entry, but later entries overturn earlier ones; always check for a newer entry on the same topic. |
| STATUS.md | Rolling log; parts are stale (list below). |
| TRACKER_GATE_FINDINGS.md | Accurate for v1. Its "bank the tracker at 0.77" and "count head undercounts pions" are superseded (v3 + SS; normalisation fix). |
| pileup_generator_plan.md | Intent, not implementation. Line 363 (91.6% secondaries) is wrong. The calo is built as (η, φ, depth) + snap, not continuous (x, y, z, E). |
| archive/docs/* | Superseded plans; read for history only. |
| CLAUDE.md | Practical notes for AI assistants. Its "current tracker 0.77" and "two-stage" framing are out of date. |

**Stale parts of STATUS.md:**
- "Current best" was corrected during the handover (2026-11-28): it now states the in-sample caveat and has a calo line. Other sections were left as written.
- "Open threads" still lists:
  - "count head is wrong for pions" (overturned 08-10);
  - "generalise v3" (done);
  - the 81% / 93% Phase 4 framing (corrected 08-24);
  - HCAL "12% off-grid" (largely retracted by snap-to-cell 0.974).
- The "CALO STATE OF PLAY after 2026-08-14" and "Calo" sections present v1 Phase 1 as best.
- "NOT committed to git" is stale.
- `particle_ids` is no longer a "BLOCKER".

**Unresolved inconsistencies worth a look:**
- Whether the v2 and A-prime evaluations ran with `partition=True` (the default) or `--no_partition` is not recorded consistently.
- frac_near_floor 0.5605 vs 0.73–0.74 on pooled v2.
- Cells per re-attributed shower: 17.9 vs 19.8.

---

## 8. Practical notes

**Compute.** Della A100 80 GB jobs are mostly under an hour (`gpu-test` QoS). The `#SBATCH` lines in `jobs/` show what each step needed.

**Storage.**
- `$GENPU_DATA` is 28 GB: checkpoints 2.2 GB, slices ~10 GB, preprocessed 4 GB, particle tables 8.8 GB.
- The raw cache on Della holds **two complete copies** of the ColliderML download, `genpu_cache/CERN___collider_ml-release-1/` and `genpu_cache/datasets/CERN___collider_ml-release-1/`, ~3.6 TB each. Some jobs read one, some the other. One can be freed after checking the copies are identical.

**Checkpoints.** `checkpoints/` holds every arm ever trained: 21 stage2 variants, ~20 calo-flow variants, and tracker and incidence models. The current-best ones are listed in §3 and in the README.

**Hand-made artefacts with no producing job:**
- `gate_features/aprime_nosnap10_{baseline,cross,selfonly}.npz`, needed by `jobs/calo/calo_aprime_resolve.sh`.
- Shards 0–2 preprocessing.
- Several login-node measurements cited in PIPELINE.md (§5 factorisation, §7 2a cell vocabulary, §7 4a re-measurements) and in EM/2026-09-07-tracker-v3-local-frame-is-not-rotated.md.

**Archive.** Code in `archive/` is not maintained and may not run from its new location. To run it, check out tag `pre-handover-reorg`. [archive/README.md](archive/README.md) lists every move.
