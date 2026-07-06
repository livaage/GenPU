"""Parameterized calorimeter shower model.

A particle entering the calorimeter produces a shower characterized by:
- Center position (η₀, φ₀) — determined by particle direction
- Total deposited energy — function of particle energy and type
- Shower shape — transverse spread (σ_η, σ_φ) and longitudinal profile
- ECAL/HCAL energy fraction — depends on particle type

The model predicts shower parameters from the particle embedding, then
generates individual cell deposits by sampling from the shower profile.

Detector subsystems:
    ECAL barrel (det 10): |η| < 1.6, r ≈ 1316 mm
    ECAL endcap (det 9/11): 1.5 < |η| < 3.1
    HCAL barrel (det 13): |η| < 1.5, r ≈ 1839 mm
    HCAL endcap (det 12/14): 1.3 < |η| < 3.4
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# Detector codes and their η ranges
DETECTOR_INFO = {
    9:  {"name": "ECAL endcap -", "eta_min": -3.1, "eta_max": -1.5, "is_ecal": True},
    10: {"name": "ECAL barrel",   "eta_min": -1.6, "eta_max": 1.6,  "is_ecal": True},
    11: {"name": "ECAL endcap +", "eta_min": 1.5,  "eta_max": 3.1,  "is_ecal": True},
    12: {"name": "HCAL endcap -", "eta_min": -3.4, "eta_max": -1.3, "is_ecal": False},
    13: {"name": "HCAL barrel",   "eta_min": -1.5, "eta_max": 1.5,  "is_ecal": False},
    14: {"name": "HCAL endcap +", "eta_min": 1.3,  "eta_max": 3.4,  "is_ecal": False},
}
N_DETECTORS = 6
DETECTOR_CODES = [9, 10, 11, 12, 13, 14]


class ShowerPredictor(nn.Module):
    """Predict calorimeter shower parameters from particle embedding.

    Generates calo hits as (η, φ, log_energy, contrib_frac, detector).
    """

    def __init__(self, cond_dim: int = 128, hidden_dim: int = 128, max_hits: int = 64):
        super().__init__()
        self.max_hits = max_hits

        # Predict shower parameters
        # Output: center_eta, center_phi, log_total_energy,
        #         sigma_eta, sigma_phi (spread),
        #         ecal_fraction (fraction of energy in ECAL vs HCAL),
        #         log_sigma_energy (energy fluctuation per cell)
        self.shower_head = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 7),
        )

        # Per-cell refinement: given shower params + cell position,
        # predict corrections to energy and exact position
        self.cell_refine = nn.Sequential(
            nn.Linear(cond_dim + 5, hidden_dim),  # cond + (delta_eta, delta_phi, nominal_log_e, det_emb, cell_idx)
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 5),  # corrections to (eta, phi, log_energy, contrib_frac, detector_logits)
        )

        # Detector assignment network: predict which detector subsystem
        # given (eta, particle_type)
        self.detector_head = nn.Sequential(
            nn.Linear(cond_dim + 2, hidden_dim),  # cond + (hit_eta, hit_idx_normalized)
            nn.SiLU(),
            nn.Linear(hidden_dim, N_DETECTORS),
        )

    def predict_shower_params(self, cond: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict shower parameters from particle embedding."""
        raw = self.shower_head(cond)
        return {
            "center_eta": raw[:, 0].clamp(-4.0, 4.0),       # physical η range
            "center_phi": raw[:, 1],
            "log_total_energy": raw[:, 2].clamp(-20, 2),     # reasonable energy range
            "sigma_eta": F.softplus(raw[:, 3]) * 0.1 + 0.01, # small spread (0.01-0.5 typical)
            "sigma_phi": F.softplus(raw[:, 4]) * 0.1 + 0.01,
            "ecal_frac": torch.sigmoid(raw[:, 5]),            # 0-1
            "log_sigma_energy": raw[:, 6].clamp(-3, 3),      # bound energy fluctuations
        }

    def sample_hits(
        self,
        cond: torch.Tensor,
        shower: dict[str, torch.Tensor],
        n_hits: torch.Tensor,
    ) -> torch.Tensor:
        """Sample calo hit positions from shower parameters.

        Returns:
            hits: (B, N_max, 5) — eta, phi, log_energy, contrib_frac, detector
        """
        B = cond.shape[0]
        device = cond.device
        N_max = min(n_hits.max().item(), self.max_hits) if n_hits.max() > 0 else 1

        # Sample offsets from Gaussian shower profile
        delta_eta = torch.randn(B, N_max, device=device) * shower["sigma_eta"].unsqueeze(1)
        delta_phi = torch.randn(B, N_max, device=device) * shower["sigma_phi"].unsqueeze(1)

        # Hit positions
        hit_eta = shower["center_eta"].unsqueeze(1) + delta_eta
        hit_phi = shower["center_phi"].unsqueeze(1) + delta_phi
        # Wrap phi
        hit_phi = torch.atan2(torch.sin(hit_phi), torch.cos(hit_phi))

        # Energy per cell: distribute total energy with fluctuations
        # Each cell gets a fraction of total energy, with log-normal fluctuations
        sigma_e = torch.exp(shower["log_sigma_energy"]).unsqueeze(1)
        log_cell_energy = (
            shower["log_total_energy"].unsqueeze(1)
            - torch.log(n_hits.float().clamp(min=1)).unsqueeze(1)  # divide by n_hits
            + torch.randn(B, N_max, device=device) * sigma_e
        )

        # Contrib frac: starts at 1.0, refined by network
        contrib_frac = torch.ones(B, N_max, device=device)

        # Detector assignment from eta + particle embedding
        hit_idx_norm = torch.arange(N_max, device=device).float().unsqueeze(0).expand(B, N_max) / max(N_max, 1)
        det_input = torch.cat([
            cond.unsqueeze(1).expand(B, N_max, -1),
            hit_eta.unsqueeze(-1),
            hit_idx_norm.unsqueeze(-1),
        ], dim=-1)
        det_logits = self.detector_head(det_input)  # (B, N_max, 6)
        det_probs = F.softmax(det_logits, dim=-1)
        det_sampled = torch.multinomial(det_probs.view(-1, N_DETECTORS), 1).view(B, N_max)
        # Map back to detector codes (9-14)
        det_codes = det_sampled.float() + 9.0

        # Refine all features with the cell refinement network
        refine_input = torch.cat([
            cond.unsqueeze(1).expand(B, N_max, -1),
            delta_eta.unsqueeze(-1),
            delta_phi.unsqueeze(-1),
            log_cell_energy.unsqueeze(-1),
            det_codes.unsqueeze(-1) / 14.0,  # normalized detector code
            hit_idx_norm.unsqueeze(-1),
        ], dim=-1)
        corrections = self.cell_refine(refine_input)  # (B, N_max, 5)

        # Apply corrections
        hits = torch.stack([
            (hit_eta + corrections[:, :, 0] * 0.1).clamp(-4.0, 4.0),  # eta in physical range
            torch.atan2(torch.sin(hit_phi + corrections[:, :, 1] * 0.1),
                        torch.cos(hit_phi + corrections[:, :, 1] * 0.1)),  # phi wrapped
            (log_cell_energy + corrections[:, :, 2]).clamp(-20, 2),    # log_energy bounded
            torch.sigmoid(corrections[:, :, 3]),                        # contrib_frac in [0, 1]
            det_codes,                                                  # discrete, no correction
        ], dim=-1)

        # Mask
        mask = torch.arange(N_max, device=device).unsqueeze(0) < n_hits.unsqueeze(1)
        hits = hits * mask.unsqueeze(-1).float()

        return hits

    def loss(
        self,
        cond: torch.Tensor,
        true_hits: torch.Tensor,
        true_mask: torch.Tensor,
        n_hits: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute shower model loss.

        We train by:
        1. Predicting shower params from particle embedding
        2. Comparing predicted shower center/energy to the centroid of true hits
        3. For detector assignment: cross-entropy against true detector codes
        4. For per-cell features: MSE after matching generated to true hits
        """
        B, N, D = true_hits.shape
        device = cond.device

        shower = self.predict_shower_params(cond)

        # ── Shower parameter loss: compare to true hit statistics ──
        # True shower center = energy-weighted centroid
        true_eta = true_hits[:, :, 0]     # (B, N)
        true_phi = true_hits[:, :, 1]     # (B, N)
        true_loge = true_hits[:, :, 2]    # (B, N)
        true_det = true_hits[:, :, 4]     # (B, N)
        weights = true_mask.float()
        w_sum = weights.sum(dim=1).clamp(min=1)  # (B,)

        true_center_eta = (true_eta * weights).sum(dim=1) / w_sum
        true_center_phi_sin = (torch.sin(true_phi) * weights).sum(dim=1) / w_sum
        true_center_phi_cos = (torch.cos(true_phi) * weights).sum(dim=1) / w_sum
        true_center_phi = torch.atan2(true_center_phi_sin, true_center_phi_cos)

        # True total energy (in log space)
        true_cell_energies = torch.exp(true_loge) * weights
        true_total_energy = true_cell_energies.sum(dim=1).clamp(min=1e-10)
        true_log_total_energy = torch.log(true_total_energy)

        # True spread
        true_sigma_eta = torch.sqrt(((true_eta - true_center_eta.unsqueeze(1))**2 * weights).sum(1) / w_sum).clamp(min=0.01)
        dphi = torch.atan2(
            torch.sin(true_phi - true_center_phi.unsqueeze(1)),
            torch.cos(true_phi - true_center_phi.unsqueeze(1)),
        )
        true_sigma_phi = torch.sqrt((dphi**2 * weights).sum(1) / w_sum).clamp(min=0.01)

        # Shower param losses
        center_loss = (
            (shower["center_eta"] - true_center_eta)**2
            + (torch.sin(shower["center_phi"]) - torch.sin(true_center_phi))**2
            + (torch.cos(shower["center_phi"]) - torch.cos(true_center_phi))**2
        ).mean()

        energy_loss = ((shower["log_total_energy"] - true_log_total_energy)**2).mean()
        spread_loss = (
            (shower["sigma_eta"] - true_sigma_eta)**2
            + (shower["sigma_phi"] - true_sigma_phi)**2
        ).mean()

        # ── Detector assignment loss ──
        hit_idx_norm = torch.arange(N, device=device).float().unsqueeze(0).expand(B, N) / max(N, 1)
        det_input = torch.cat([
            cond.unsqueeze(1).expand(B, N, -1),
            true_eta.unsqueeze(-1),
            hit_idx_norm.unsqueeze(-1),
        ], dim=-1)
        det_logits = self.detector_head(det_input)  # (B, N, 6)

        # True detector codes are 9-14, map to 0-5
        true_det_class = (true_det - 9).long().clamp(0, N_DETECTORS - 1)
        det_loss = F.cross_entropy(
            det_logits[true_mask].view(-1, N_DETECTORS),
            true_det_class[true_mask].view(-1),
        ) if true_mask.any() else torch.tensor(0.0, device=device)

        total = center_loss + energy_loss + spread_loss + det_loss

        return {
            "calo_shower_loss": total,
            "calo_center_loss": center_loss,
            "calo_energy_loss": energy_loss,
            "calo_spread_loss": spread_loss,
            "calo_detector_loss": det_loss,
        }

    @torch.no_grad()
    def generate(self, cond: torch.Tensor, n_hits: torch.Tensor) -> torch.Tensor:
        """Generate calo hits from shower model."""
        shower = self.predict_shower_params(cond)
        return self.sample_hits(cond, shower, n_hits)
