# GenPU Methods Guide

A plain-language introduction to the generative modelling techniques used in this project, aimed at readers who are familiar with neural networks but not necessarily with generative models.

## The Problem

We want to generate realistic detector hits (positions, energies, timing) for particles passing through a collider detector. Each particle produces a variable number of hits in both the tracker (position measurements) and calorimeter (energy deposits). The challenge is that these hits have complex, physics-driven distributions that depend on the particle type, momentum, and the detector geometry.

## Overview of Our Approach

We break the generation into pieces, each handled by a different technique:

| What to generate | Technique | Why this technique |
|-----------------|-----------|-------------------|
| How many hits? | Poisson regression | Hit counts are non-negative integers with a natural rate |
| Which tracker layers? | Categorical (tokenized AR) | 48 discrete detector layers, emitted one per step |
| Tracker hit positions | Tokenized AR + (planned) helix residual | Binned CE avoids mean regression; helix anchors per-track coherence |
| Calorimeter hit positions + energy | Tokenized AR **or** set prediction | AR orders by shower core; set model is permutation-invariant |
| Which calo subsystem | Tokenized in the same AR/set step | Same head emits detector code alongside position tokens |

Earlier versions used a diffusion model for the calorimeter and MSE regression for tracker residuals. Both were replaced — see "Historical: what we tried first" at the end.

## Technique 1: Poisson Regression

**What it does:** Predicts how many tracker hits and how many calorimeter hits a particle will produce.

**How it works:** A neural network looks at the particle's properties (momentum, type, vertex position) and outputs a single number: log(lambda), where lambda is the expected hit count. To get an actual count, we sample from a Poisson distribution with that rate.

**Why Poisson?** Hit counts are non-negative integers, and the Poisson distribution naturally models "how many events happen given a rate." A high-energy pion might have lambda=8 tracker hits on average, while a soft photon might have lambda=0.5.

**The loss function:** Poisson negative log-likelihood. If the model predicts log(lambda) and the true count is n, the loss is: `exp(log_lambda) - n * log_lambda`. This is the mathematically correct way to train a model that outputs Poisson rates.

**Alternative we tried:** Treating hit count as a classification problem (predict a probability for 0, 1, 2, ... up to 32 hits). This performed near random because the classes are ordered but cross-entropy doesn't know that — predicting 5 when the answer is 6 is penalised the same as predicting 0.

## Technique 2: Autoregressive Transformer (Tracker)

**What it does:** Generates tracker hits one at a time, in order from the innermost detector layer outward. Each new hit is conditioned on all previously generated hits.

### What "autoregressive" means

Autoregressive means generating a sequence one element at a time, where each new element depends on all previous ones. It's the same principle behind language models like GPT: to generate a sentence, you predict one word at a time, each word conditioned on all the words before it.

For tracker hits, the "sentence" is a sequence of detector hits ordered by their distance from the beam line (r). The model generates:

```
hit_1 (innermost layer) -> hit_2 -> hit_3 -> ... -> hit_n (outermost layer)
```

At each step, the model sees all previously generated hits and decides:
1. **Which detector layer** is hit next (out of 48 possible layers)
2. **Where exactly** in that layer (the continuous position coordinates)

### What the transformer does

A transformer is a neural network architecture that processes sequences using "attention" — a mechanism that lets each element in a sequence look at and weigh information from other elements.

In our case, we use a **transformer decoder** with **causal (masked) self-attention**. "Causal" means each hit can only attend to hits that came before it (earlier in the sequence), not future hits. This is what makes it autoregressive — when generating hit 3, the model can see hits 1 and 2 but not hits 4, 5, etc.

The transformer also receives a **conditioning vector** — a 128-dimensional summary of the particle's properties (momentum, type, vertex). This tells the model what kind of particle it's generating hits for, which determines the overall pattern of hits.

```
                  Particle embedding
                        |
                        v
  [hit_1] -> [hit_2] -> [hit_3] -> [???]
                                     |
                              Predict: layer class + position
```

### Per-layer standardization

A key challenge: the 48 detector layers have very different geometries. Barrel layers are cylinders at a fixed radius (r is nearly constant, z varies over meters). Endcap layers are discs at a fixed z position (z is nearly constant, r varies over hundreds of mm).

If we ask the model to predict raw (r, phi, z, time) coordinates, it has to somehow learn 48 different distributions with wildly different scales. In practice, it gives up and predicts the average across all layers.

Our solution: **per-layer standardization**. For each of the 48 layers, we precompute the mean and standard deviation of each coordinate from the training data. Every residual is expressed as `(actual_position − layer_mean) / layer_std`, so it is always approximately standard normal regardless of the layer. At generation time we reverse the transformation. The detector geometry is encoded in the normalization constants, not learned by the model.

### Tokenized cross-entropy

Earlier versions of the tracker predicted those standardized residuals with MSE. That *averages* — when a target distribution has multiple modes or heavy tails, MSE pulls the prediction to the conditional mean. Visually, every predicted hit ended up at the center of its layer.

The current tracker fixes this by **tokenizing** each residual. We bin the standardized r, φ, z into 128 bins each (time into 64) and replace the MSE head with a cross-entropy classifier over the bins. CE forces the model to represent the full distribution as a discrete probability vector — no mean regression by construction. At generation time the model samples a bin and we look up its center, then convert back to physical units.

This is the same trick Novak & Kershevan use in their GPT-like tracker simulator on the Open Data Detector.

### Training: teacher forcing

During training we use **teacher forcing** — instead of feeding the model its own predictions, we feed it the true previous hits. Standard AR practice, makes training stable.

The model sees the true sequence `[hit_1, hit_2, ..., hit_n]` and at each position i predicts tokens for position i+1. The loss is cross-entropy on all five token heads (layer class, r bin, φ bin, z bin, time bin), summed.

### Planned: helix residuals for reco-realistic tracks

Tokenized CE on per-layer-standardized residuals gives **correct marginal distributions** — layer occupancy, overall r-z/r-φ densities — but **not coherent per-particle trajectories**. A particle's hits should trace a smooth helix; the v6 AR model produces hits on the right layers but not on the same track. The root cause is that the decoder only sees per-layer-standardized residuals at each step: absolute physical positions are never inputs, so the self-attention can't efficiently enforce trajectory smoothness.

The fix is to anchor the prediction with physics. A charged particle in a 3T solenoid follows an analytically-known helix, fully determined by `(pT, η, φ, charge, vertex)` — all of which are already in the particle conditioning. For each layer the hit lands on, we compute the helix-layer intersection:

- **Barrel layer** (fixed radius R): solve the circle-circle intersection between the helix's xy projection and the layer cylinder, then plug the arc length into `z = z_vtx + s · cot(θ)`.
- **Endcap disk** (fixed z position Z): solve `s = (Z − z_vtx) / cot(θ)`, then plug into the helix xy formulas.
- **Neutral particle** (q=0): curvature → 0, straight line from the vertex — same code path.

The learned residual is then the difference between the actual hit and the analytic helix intersection. Physically this residual captures exactly the stochastic parts of Geant4 that cost CPU — multiple scattering, bremsstrahlung, δ-ray production, energy loss. The deterministic part (the trajectory) is free.

Per-track coherence is enforced by the analytic helix, not by self-attention. Hit 1 is just as easy as hit 10 — the helix is determined by the particle, not by previous hits, so there's no "bootstrap problem." Low-pT loopers that never reach a given layer fall back to the current layer-mean prediction.

## Technique 3: Tokenized AR for the Calorimeter

**What it does:** Generates calorimeter hits one at a time, in order of descending energy (shower core first). At each step the model emits tokens for the detector code *and* binned (eta, phi, log_energy).

This is structurally similar to the tracker AR (Technique 2) but with different tokens. Each hit is described by four categorical heads:
1. **Detector code** (6 classes: ECAL/HCAL × barrel/endcap ±)
2. **eta bin** (128 bins over the normalized range)
3. **phi bin** (128 bins)
4. **log-energy bin** (128 bins)

The AR decoder uses the same transformer-decoder-with-causal-attention setup, conditioned on the particle embedding. Loss is cross-entropy summed over all four heads.

**Why energy ordering?** A shower's highest-energy hit is the "shower core" — it carries the most information about where the shower started. Putting it first gives the AR the strongest signal as its initial context, and subsequent lower-energy hits are effectively satellites around the core.

**Why tokenized?** Same reason as the tracker: MSE-regressed continuous heads mean-collapse, and CE on binned targets represents the full distribution cleanly. The detector code is naturally discrete so it was always tokenized.

## Technique 4: Set Prediction for the Calorimeter (planned alternative)

Calorimeter hits are conceptually an **unordered set**, not a sequence. The AR model in Technique 3 gets around this by imposing an energy ordering, but this fights the data: the model wastes capacity learning "what's the second-highest energy hit?" which has no physical meaning beyond statistics.

The alternative is DETR-style **set prediction**. We replace the causal decoder with a parallel one:

1. Create `max_hits` learned "slot queries" — one embedding per output slot, with no inherent meaning.
2. The slots cross-attend to the particle conditioning (and each other) in parallel — no causal mask, no ordering.
3. Each slot emits the same four tokens (detector code, eta, phi, logE) as the AR version.
4. All slots are produced in a single forward pass.

### Hungarian matching loss

Since the slots have no canonical ordering, we can't match slot `i` to target hit `i` when computing the loss. Instead we solve a **bipartite assignment**: for a sample with `n` true hits, build an `n_slots × n` cost matrix where `cost[i, j] = -log p(true token j | slot i)`, then use `scipy.optimize.linear_sum_assignment` (the Hungarian algorithm) to find the slot-to-target assignment that minimizes total cost. Once we have the assignment, we compute the usual CE loss on the matched pairs.

This is permutation-invariant by construction. The model can emit hits in any order and only their *content* is scored. Training should be more sample-efficient and there is no exposure bias at inference.

### Why might this be better?

- **No ordering artifact.** The AR model can't undo a bad early prediction; a set model decides all slots jointly.
- **Single-shot generation.** Parallel forward pass, so inference is faster.
- **Physically honest.** Calo hits really are a set.

### Why might it *not* be better?

- **Slot-query capacity has to be large enough.** If the true set size can reach 64, all 64 query embeddings have to learn distinct niches.
- **Hungarian matching is O(n³) per sample.** Cheap here (max_hits ≤ 64), but this would matter at different scales.
- **DETR in vision needed tricks** (auxiliary losses at every decoder layer, careful query init) to converge. Our calo decoder may need similar tuning.

Both models are wired in [stage2.py](src/genpu/models/stage2.py) behind a `calo_model: "ar" | "set"` config switch so we can A/B them on identical training runs.

## Putting It All Together

Generation proceeds in this order:

1. **Encode** the particle features into a 128-dim embedding
2. **Sample hit counts** from the Poisson heads: `n_tracker` and `n_calo`
3. **Generate tracker hits** autoregressively (inner-to-outer):
   - Predict which layer is hit next
   - Predict tokenized residuals (r, φ, z, time bins)
   - Convert residuals to physical coordinates using layer geometry (or, in the planned v7, using analytic helix intersection)
4. **Generate calorimeter hits**, either:
   - **AR mode** (v6, current): emit hits one at a time in descending energy order, token heads for (detector, η, φ, logE)
   - **Set mode** (v7, planned): emit all hits in parallel from learned slot queries, loss is Hungarian-matched CE
5. **Output** the complete set of hits in physical units

## Historical: what we tried first

For context on decisions we've since revised:

**Diffusion model for the calorimeter (v1-v4).** The earlier calo generator was a DDPM/DDIM-style denoising diffusion model. It learned to reverse a noise-corruption process: a forward schedule gradually adds Gaussian noise to a real hit over ~1000 steps, and a learned transformer denoiser predicts and subtracts that noise to recover clean samples. Inference used DDIM to skip steps (20-50 instead of 1000). It plateaued at a validation loss around 0.53 and never cleanly separated detector subsystems — sample quality on per-particle views was poor. Replaced in v5 by tokenized AR, which gave better marginals and subsystem separation on identical data.

**MSE-regressed tracker continuous head (v1-v3).** Earlier tracker versions predicted continuous (r, φ, z, time) residuals with an MSE loss. The model consistently collapsed to the conditional mean (generated a central "blob" per layer rather than the layer's full distribution). No amount of loss weighting or auxiliary conditioning fixed it. Replaced in v4 by tokenized cross-entropy on binned residuals.

**End-to-end physics parameterization (pre-v1).** An initial attempt used analytic helix propagation *inside* the training graph (predicting helix parameters from particle features and computing hits via differentiable helix-layer intersection). Training went NaN after warmup, likely due to discontinuities in the intersection math. The v7 helix-residual plan is different: the helix is computed **outside** the learned part as a fixed target, and the model only predicts the stochastic residual — so there's no tricky gradient flowing through helix math.

## Glossary

| Term | Meaning |
|------|---------|
| **Autoregressive** | Generating a sequence one element at a time, each conditioned on previous elements |
| **Causal attention** | Attention mechanism where each position can only look at earlier positions |
| **Cross-entropy loss** | Loss function for classification: measures how well predicted probabilities match true classes |
| **Conditioning** | Providing additional information (like particle properties) to guide generation |
| **DETR** | "DEtection TRansformer" — parallel set prediction with learned queries and Hungarian-matched loss |
| **Diffusion model** | Generative model that learns to reverse a gradual noise-adding process (used in v1-v4 calo) |
| **Embedding** | A learned dense vector representation of a discrete category (e.g., particle type) |
| **Exposure bias** | AR failure mode where the model only sees true previous tokens at training but its own predictions at inference, causing errors to compound |
| **FiLM** | Feature-wise Linear Modulation — conditioning by applying learned scale and shift to features |
| **Helix residual** | Predicted deviation of a hit from the analytic helix-layer intersection (v7 tracker approach) |
| **Hungarian matching** | Bipartite assignment algorithm (O(n³)) used to match predicted slots to target hits in set-prediction losses |
| **Mean regression** | Failure mode where a model predicts the average value instead of the correct value |
| **MSE loss** | Mean Squared Error — average of (prediction - target)² |
| **Per-layer standardization** | Normalizing each feature relative to its specific detector layer's statistics |
| **Permutation-invariant loss** | A loss that does not depend on the ordering of predicted elements — required for set prediction |
| **Poisson distribution** | Probability distribution for count data, parameterized by a rate λ |
| **Set prediction** | Predicting an unordered set of elements in a single forward pass (see DETR, Hungarian matching) |
| **Teacher forcing** | Training technique where the model receives true previous outputs instead of its own predictions |
| **Tokenization** | Binning a continuous variable into discrete bins so it can be predicted with cross-entropy instead of MSE |
| **Transformer** | Neural network architecture based on self-attention, good at processing sequences and sets |
