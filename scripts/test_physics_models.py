#!/usr/bin/env python
"""Quick sanity check for the helix and shower physics models.

Tests:
1. Helix intersection with barrel layers for a known particle
2. Shower sampling produces hits in correct detector regions
3. Loss computation doesn't crash and produces reasonable values
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from genpu.models.helix import (
    HelixPredictor, intersect_helix_barrel, helix_radius_from_qopt,
    BARREL_RADII, B_FIELD
)
from genpu.models.shower import ShowerPredictor
from genpu.models.particle_encoder import ParticleEncoder
from genpu.models.hit_count_head import HitCountHead
from genpu.models.stage2 import Stage2Model

print("=" * 60)
print("TEST 1: Helix physics")
print("=" * 60)

# A 2 GeV pion (charge +1) going straight forward (eta=0, phi=0)
# Helix radius: R = pT / (0.3 * B) = 2 / (0.3 * 2) = 3.33 m = 3333 mm
# This particle should reach all barrel layers (max r = 1020 mm < 2*R = 6666 mm)

q_over_pt = torch.tensor([0.5])  # q=1, pT=2 GeV -> q/pT = 0.5 /GeV
R = helix_radius_from_qopt(q_over_pt)
print(f"pT=2 GeV, q=+1: helix radius R = {R.item():.1f} mm (expect ~3333)")

d0 = torch.tensor([0.0])
z0 = torch.tensor([0.0])
phi0 = torch.tensor([0.0])
cot_theta = torch.tensor([0.0])  # eta=0, perpendicular to beamline

phi_hits, z_hits, reachable = intersect_helix_barrel(
    d0, z0, phi0, cot_theta, q_over_pt, BARREL_RADII
)

print(f"\nBarrel layer intersections:")
print(f"{'Layer':>5s} {'R [mm]':>8s} {'phi [rad]':>10s} {'z [mm]':>8s} {'reach':>6s}")
for i, r in enumerate(BARREL_RADII):
    print(f"{i:>5d} {r.item():>8.1f} {phi_hits[0, i].item():>10.4f} {z_hits[0, i].item():>8.1f} {reachable[0, i].item():>6}")

assert reachable[0].all(), "2 GeV pion should reach all barrel layers!"
assert z_hits[0].abs().max() < 1.0, "eta=0 particle should have z≈0 at all layers"
print("\n✓ Helix intersection looks correct")

# Test a low-pT particle that shouldn't reach outer layers
q_over_pt_low = torch.tensor([5.0])  # q=1, pT=0.2 GeV -> R = 333 mm
R_low = helix_radius_from_qopt(q_over_pt_low)
print(f"\npT=0.2 GeV: R = {R_low.item():.1f} mm (expect ~333)")

_, _, reachable_low = intersect_helix_barrel(
    d0, z0, phi0, cot_theta, q_over_pt_low, BARREL_RADII
)
n_reachable = reachable_low[0].sum().item()
print(f"Reaches {n_reachable}/{len(BARREL_RADII)} barrel layers")
assert n_reachable < len(BARREL_RADII), "Low pT should NOT reach all layers"
print("✓ Low pT correctly doesn't reach outer layers")


print("\n" + "=" * 60)
print("TEST 2: Helix predictor model")
print("=" * 60)

predictor = HelixPredictor(cond_dim=128)
cond = torch.randn(4, 128)  # batch of 4 particles

# Test forward pass
helix = predictor.predict_helix(cond)
print(f"Helix parameters for batch of 4:")
for k, v in helix.items():
    print(f"  {k}: shape={v.shape}, range=[{v.min():.3f}, {v.max():.3f}]")

# Test barrel hit generation
barrel_hits, reachable = predictor.get_barrel_hits(helix, cond)
print(f"\nBarrel hits: shape={barrel_hits.shape}")  # expect (4, 10, 4)
print(f"Reachable: {reachable.sum(dim=1).tolist()} layers per particle")
print(f"Hit r range: [{barrel_hits[:,:,0].min():.1f}, {barrel_hits[:,:,0].max():.1f}]")

# Test loss with fake true hits
true_hits = torch.randn(4, 5, 4) * torch.tensor([300, 1.8, 1000, 100])  # physical units
true_hits[:, :, 0] = true_hits[:, :, 0].abs() + 50  # r must be positive
true_mask = torch.ones(4, 5, dtype=torch.bool)
n_hits = torch.tensor([5, 5, 5, 5])

result = predictor(cond, true_hits=true_hits, true_mask=true_mask, n_hits=n_hits)
print(f"\nHelix loss: {result['tracker_helix_loss'].item():.4f}")
print("✓ Helix predictor forward/loss works")


print("\n" + "=" * 60)
print("TEST 3: Shower predictor model")
print("=" * 60)

shower_model = ShowerPredictor(cond_dim=128)
cond = torch.randn(4, 128)

# Test shower params
shower = shower_model.predict_shower_params(cond)
print("Shower parameters:")
for k, v in shower.items():
    print(f"  {k}: shape={v.shape}, range=[{v.min():.3f}, {v.max():.3f}]")

# Test hit generation
n_hits = torch.tensor([10, 5, 8, 3])
hits = shower_model.sample_hits(cond, shower, n_hits)
print(f"\nGenerated hits: shape={hits.shape}")  # expect (4, 10, 5)
print(f"  eta range: [{hits[:,:,0].min():.2f}, {hits[:,:,0].max():.2f}]")
print(f"  phi range: [{hits[:,:,1].min():.2f}, {hits[:,:,1].max():.2f}]")
print(f"  log_e range: [{hits[:,:,2].min():.2f}, {hits[:,:,2].max():.2f}]")
print(f"  contrib_frac range: [{hits[:,:,3].min():.2f}, {hits[:,:,3].max():.2f}]")
print(f"  detector range: [{hits[:,:,4].min():.0f}, {hits[:,:,4].max():.0f}]")

# Test loss
true_calo = torch.zeros(4, 10, 5)
true_calo[:, :, 0] = torch.randn(4, 10) * 2      # eta
true_calo[:, :, 1] = torch.randn(4, 10) * 1.5    # phi
true_calo[:, :, 2] = torch.randn(4, 10) * 0.9 - 8  # log_energy
true_calo[:, :, 3] = torch.rand(4, 10)             # contrib_frac
true_calo[:, :, 4] = torch.randint(9, 15, (4, 10)).float()  # detector
true_mask = torch.arange(10).unsqueeze(0) < n_hits.unsqueeze(1)

losses = shower_model.loss(cond, true_calo, true_mask, n_hits)
print(f"\nShower losses:")
for k, v in losses.items():
    print(f"  {k}: {v.item():.4f}")
print("✓ Shower model forward/loss works")


print("\n" + "=" * 60)
print("TEST 4: Full Stage2Model with real data batch")
print("=" * 60)

from genpu.dataset import ParticleHitDataset

data_dir = "/scratch/gpfs/IOJALVO/lv7805/genpu_data/preprocessed"
try:
    ds = ParticleHitDataset(data_dir, shard_indices=[0], max_tracker_hits=32, max_calo_hits=64)
    # Get a small batch
    loader = torch.utils.data.DataLoader(
        ds, batch_size=8, collate_fn=ParticleHitDataset.collate_fn, shuffle=True
    )
    batch = next(iter(loader))

    model = Stage2Model(embed_dim=128)
    losses = model.training_step(batch)

    print("Training step losses:")
    for k, v in losses.items():
        print(f"  {k}: {v.item():.4f}")

    # Test generation
    gen = model.generate(batch["particle_features"], particle_aux=batch.get("particle_aux"))
    print(f"\nGenerated tracker hits: shape={gen['tracker_hits'].shape}")
    print(f"  n_tracker: {gen['n_tracker'].tolist()}")
    print(f"  r range: [{gen['tracker_hits'][:,:,0].min():.1f}, {gen['tracker_hits'][:,:,0].max():.1f}]")
    print(f"\nGenerated calo hits: shape={gen['calo_hits'].shape}")
    print(f"  n_calo: {gen['n_calo'].tolist()}")
    if gen['n_calo'].max() > 0:
        print(f"  eta range: [{gen['calo_hits'][:,:,0].min():.2f}, {gen['calo_hits'][:,:,0].max():.2f}]")

    print("✓ Full model training step and generation work")

except FileNotFoundError:
    print("(Skipping real data test — no preprocessed data found)")


print("\n" + "=" * 60)
print("ALL TESTS PASSED")
print("=" * 60)
