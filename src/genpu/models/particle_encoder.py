"""Shared particle feature encoder.

Encodes particle features into a conditioning vector used by the hit count
heads, tracker AR model, and calo diffusion denoiser.

Input features:
  particle_features: (B, 6) — log_pt, eta, phi, pdg_class, charge, mass
  particle_aux: (B, 6) — primary, parent_id, vx, vy, vz, energy

The vertex position (vx, vy, vz) is critical for hit count prediction —
a particle produced at r=500mm from a decay can't hit inner tracker layers.
"""

import torch
import torch.nn as nn

from genpu.preprocessing import N_PDG_CLASSES


class ParticleEncoder(nn.Module):
    """Encode particle features + auxiliary info into a dense conditioning vector."""

    def __init__(self, embed_dim: int = 128, pdg_embed_dim: int = 16, use_aux: bool = True):
        super().__init__()
        self.use_aux = use_aux
        self.pdg_embedding = nn.Embedding(N_PDG_CLASSES, pdg_embed_dim)

        # Continuous features from particle_features: log_pt, eta, phi, charge, mass = 5
        # Continuous features from particle_aux: primary, vr, vz, energy = 4
        # (parent_id is an integer ID, not useful as a continuous feature)
        n_continuous = 5 + (4 if use_aux else 0)

        self.encoder = nn.Sequential(
            nn.Linear(n_continuous + pdg_embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(
        self,
        particle_features: torch.Tensor,
        particle_aux: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            particle_features: (B, 6) — log_pt, eta, phi, pdg_class, charge, mass
            particle_aux: (B, 6) — primary, parent_id, vx, vy, vz, energy (optional)

        Returns:
            (B, embed_dim) conditioning vector
        """
        continuous = torch.cat([
            particle_features[:, :3],   # log_pt, eta, phi
            particle_features[:, 4:6],  # charge, mass
        ], dim=1)

        if self.use_aux and particle_aux is not None:
            vx = particle_aux[:, 2:3]
            vy = particle_aux[:, 3:4]
            vz = particle_aux[:, 4:5]
            vr = torch.sqrt(vx**2 + vy**2)  # radial vertex position
            aux_continuous = torch.cat([
                particle_aux[:, 0:1],   # primary flag
                vr,                      # vertex r (more useful than vx, vy separately)
                vz,                      # vertex z
                particle_aux[:, 5:6],   # energy
            ], dim=1)
            continuous = torch.cat([continuous, aux_continuous], dim=1)

        pdg_class = particle_features[:, 3].long().clamp(0, N_PDG_CLASSES - 1)
        pdg_emb = self.pdg_embedding(pdg_class)

        x = torch.cat([continuous, pdg_emb], dim=1)
        return self.encoder(x)
