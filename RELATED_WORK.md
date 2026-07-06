# Related Work and Novelty

A survey of generative models for detector simulation and where GenPU fits in the landscape.

## Tracker Hit Generation

This is a **nearly empty field**. Only one published work exists:

### Novak & Kershevan (Dec 2025) — GPT-like Tracker Simulation
[arXiv:2512.24254](https://arxiv.org/abs/2512.24254)

The closest work to our tracker component. A decoder-only transformer generating sequences of tracker hits on the Open Data Detector (same detector as GenPU).

| Aspect | Novak & Kershevan | GenPU |
|--------|-------------------|-------|
| **Detector** | ODD (same) | ODD (same) |
| **Architecture** | Decoder-only transformer (8 layers, 256/512-dim, 9-35M params) | Decoder transformer (4 layers, 128-dim, ~2M params) + Poisson count head |
| **Coordinates** | Local 2D surface coords per module | Global (r, phi, z, time) with per-layer standardization |
| **Tokenization** | Fully discretized: round to 2 decimal places, cross-entropy loss | Continuous: predict ~N(0,1) residuals, MSE loss |
| **Layer handling** | Geometry ID token per module; local coords sidestep barrel/endcap issue | Categorical layer class prediction + per-layer normalization |
| **Hit count** | End-of-sequence token | Separate Poisson regression head |
| **Conditioning** | "Virtual start hit" with momentum + beamspot z; trained on narrow phase-space windows | Full kinematics (pT, eta, phi, pdg, charge, mass, vertex, energy) via learned 128-dim embedding |
| **Training data** | Single-particle samples (1M-100M events per particle type) | Full minimum-bias events (~6.5M particles, all types mixed) |
| **Particle types** | Separate models per species (muons, electrons, pions) | Single model for all particle types |
| **Scope** | Tracker only | Tracker + calorimeter in unified model |
| **Results** | Muons: seeding efficiency 99.4-99.7% (vs 99.9% Geant4). Electrons/pions: poor — rare processes underrepresented | In development (v4 showing correct detector geometry structure) |

**Key insights from their work:**
- Full discretization eliminates mean-regression by construction (our v1-v3 biggest struggle)
- Local surface coordinates provide a uniform representation for barrel/endcap (we use per-layer standardization instead, achieving a similar effect)
- Electron and pion generation was poor — rare physics processes (bremsstrahlung, hadronic interactions, decays) are hard to learn. This may affect us too since we train on all particle types together
- End-of-sequence tokens for hit count didn't work well for them either; they note it as a limitation

**What GenPU does differently:**
- Richer conditioning (vertex, pdg, energy — not just momentum)
- All particle types in one model (they train separate models per species)
- Combined tracker + calorimeter (they only do tracker)
- Continuous predictions with per-layer standardization (vs tokenization)
- Trained on realistic multi-particle events (vs single-particle guns)

## Calorimeter Shower Generation

This is a **mature and active field** with many published approaches. The key distinction from GenPU: almost all existing work generates showers for a **single calorimeter subsystem** conditioned on **incident energy and angle only**.

### Benchmark: CaloChallenge (2022)
[arXiv:2410.21611](https://arxiv.org/abs/2410.21611)

Community benchmark for fast calorimeter simulation. Three datasets of increasing complexity (photons/pions into calorimeter blocks). All entries handle one calorimeter at a time. Established standard metrics for evaluating generative calo models.

### Key approaches (chronological):

**CaloFlow** (normalizing flows) — [SciPost 2024](https://scipost.org/10.21468/SciPostPhys.16.5.126)
Voxel-based generation using normalizing flows. Single calorimeter, conditioned on incident energy. Good fidelity but limited to fixed voxel grids.

**CaloScore v2** (diffusion) — [arXiv:2308.03847](https://arxiv.org/abs/2308.03847)
Single-shot diffusion on CaloChallenge datasets. Demonstrated that diffusion models can match or exceed flow-based approaches for shower generation.

**CaloDREAM** (flow matching + transformer) — [arXiv:2405.09629](https://arxiv.org/abs/2405.09629)
Decouples layer energies from shower shape using an autoregressive energy network + shape network with affine modulation (FiLM/AdaLN). Single calorimeter. Demonstrates the value of structural decomposition for shower generation.

**CaloClouds 1/2/3** (point-cloud diffusion) — [arXiv:2305.04847](https://arxiv.org/abs/2305.04847), [arXiv:2511.01460](https://arxiv.org/abs/2511.01460)
Geometry-independent approach generating showers as point clouds rather than fixed voxel grids. Angle-conditioned. Single calorimeter subsystem.

**CaloDiT-2** (diffusion transformer) — [arXiv:2509.07700](https://arxiv.org/abs/2509.07700)
Pre-trains across multiple detector geometries via the LEMURS dataset. Demonstrates transfer learning across calorimeters, but still one subsystem per model.

**AllShowers** (Jan 2026)
First model to generate ECAL + HCAL jointly for both electromagnetic and hadronic showers. Closest to our multi-subsystem approach.

**CaloHadronic** (Jan 2026)
Two coupled diffusion models for joint ECAL + HCAL hadronic shower generation.

### How GenPU's calorimeter component compares:

| Aspect | Typical calo papers | GenPU |
|--------|-------------------|-------|
| **Subsystems** | Single (ECAL or HCAL) | All 6 codes (ECAL + HCAL, barrel + endcap) |
| **Conditioning** | Incident energy, angle | Full particle properties (pT, eta, phi, pdg, charge, mass, vertex) |
| **Particle types** | Usually one (photon or pion) | All 17 PDG classes in one model |
| **Representation** | Voxel grid or point cloud | Point cloud: (eta, phi, log_energy, detector_code) per hit |
| **Geometry** | Single block/cylinder | Full detector with barrel + endcap regions |
| **Context** | Standalone shower | Part of full tracker + calo pipeline |

**What's novel about our calo component:**
- Multi-subsystem (ECAL+HCAL, barrel+endcap) in one model
- Conditioned on PDG class and vertex (not just energy/angle)
- Position-aware detector code assignment (not just classifying the particle)
- Integrated with tracker generation from the same particle encoder

**What we could learn from the literature:**
- CaloDREAM's structural decomposition (separate energy and shape networks) could improve our shower quality
- CaloClouds' geometry-independent point cloud approach is similar to ours
- CaloChallenge metrics could be adapted for more rigorous evaluation

## Combined Tracker + Calorimeter Generation

**No published work** generates both tracker hits and calorimeter deposits from a single model or unified per-particle pipeline. This is a clear gap that GenPU fills.

## Pileup Generation

### Arjona Martinez et al. (2019) — the only prior work
[arXiv:1912.02748](https://arxiv.org/abs/1912.02748)

Proof-of-concept GAN generating **particle-level** 4-vectors for pileup. Did not attempt detector-level generation.

All subsequent pileup-related work focuses on **mitigation** (removing pileup effects from reconstructed events), not generation:
- PUMiNet (2025) — pileup mitigation with graph neural networks
- PUPPI, SoftKiller, etc. — algorithmic pileup subtraction

**No one has generated detector-hit-level pileup.** GenPU's full pipeline (particle set generator -> detector response decoder -> pileup overlay) is uncontested at detector level.

## Summary: Where GenPU is Novel

1. **Joint tracker + calorimeter generation** from a shared per-particle encoder — no prior work
2. **Detector-hit-level pileup generation** — only prior work was particle-level (2019)
3. **Per-layer standardization for tracker** — a different approach from tokenization, solving the same heterogeneous-geometry problem
4. **Multi-subsystem calorimeter** with PDG/vertex conditioning — only very recent work (AllShowers, Jan 2026) does multi-subsystem, and without the rich conditioning we use
5. **Full minimum-bias training** — Novak trains on single-particle guns; we train on realistic multi-particle events with all species

The tracker generation has one concurrent competitor (Novak & Kershevan). The calorimeter is in a crowded field but our multi-subsystem + rich conditioning approach is differentiated. The pileup application and the combined tracker+calo pipeline are entirely novel.
