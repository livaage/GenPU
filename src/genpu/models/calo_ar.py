"""Autoregressive calorimeter hit generator with tokenized predictions.

Generates calo hits one at a time, ordered by descending energy (shower core first).
At each step, the model predicts tokens for:
1. Detector code (categorical over 6 subsystems: ECAL/HCAL x barrel/endcap)
2. Binned globally-normalized features: eta, phi, log_energy

The energy ordering gives the AR model useful context — the highest-energy
deposit (shower core) comes first, then lower-energy surrounding cells.

Replaces the diffusion-based calo generator which plateaued at cal_diff ~0.53.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

N_DETECTORS = 6  # detector codes 9-14

# Bin configuration
N_BINS_ETA = 128
N_BINS_PHI = 128
N_BINS_LOGE = 128

ETA_RANGE = (-2.0, 2.0)
PHI_RANGE = (-2.0, 2.0)
LOGE_RANGE = (-5.0, 4.0)

# Calo normalization constants (must match dataset.py)
CALO_MEAN = [0.036, -0.005, -8.037, 0.831, 0.0]
CALO_STD = [2.367, 1.820, 0.893, 0.314, 1.0]


def _make_bin_centers(n_bins: int, lo: float, hi: float) -> torch.Tensor:
    edges = torch.linspace(lo, hi, n_bins + 1)
    return (edges[:-1] + edges[1:]) / 2


def _digitize(values: torch.Tensor, n_bins: int, lo: float, hi: float) -> torch.Tensor:
    clamped = values.clamp(lo, hi)
    normalized = (clamped - lo) / (hi - lo)
    bins = (normalized * (n_bins - 1)).round().long()
    return bins.clamp(0, n_bins - 1)


class CaloARModel(nn.Module):
    """Autoregressive calo: tokenized detector + eta + phi + logE."""

    def __init__(
        self,
        cond_dim: int = 128,
        model_dim: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        max_hits: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.model_dim = model_dim
        self.max_hits = max_hits

        # Token embeddings: detector + eta + phi + logE
        # +1 for BOS token on detector
        self.det_embedding = nn.Embedding(N_DETECTORS + 1, model_dim // 4)
        self.eta_embedding = nn.Embedding(N_BINS_ETA, model_dim // 4)
        self.phi_embedding = nn.Embedding(N_BINS_PHI, model_dim // 4)
        self.loge_embedding = nn.Embedding(N_BINS_LOGE, model_dim // 4)

        # Learned position embedding
        self.pos_embedding = nn.Embedding(max_hits, model_dim)

        # Particle conditioning
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, model_dim),
            nn.SiLU(),
            nn.Linear(model_dim, model_dim),
        )

        # Causal transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=model_dim,
            nhead=n_heads,
            dim_feedforward=model_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)

        # Output heads
        self.det_head = nn.Linear(model_dim, N_DETECTORS)
        self.eta_head = nn.Linear(model_dim, N_BINS_ETA)
        self.phi_head = nn.Linear(model_dim, N_BINS_PHI)
        self.loge_head = nn.Linear(model_dim, N_BINS_LOGE)

        # Bin centers for denormalization
        self.register_buffer("_eta_centers", _make_bin_centers(N_BINS_ETA, *ETA_RANGE))
        self.register_buffer("_phi_centers", _make_bin_centers(N_BINS_PHI, *PHI_RANGE))
        self.register_buffer("_loge_centers", _make_bin_centers(N_BINS_LOGE, *LOGE_RANGE))

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)

    def _tokenize(self, calo_hits: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Convert normalized calo hits to token indices.

        Args:
            calo_hits: (B, N, 5) — normalized (eta, phi, logE, contrib, detector)

        Returns:
            det_bins, eta_bins, phi_bins, loge_bins: each (B, N) long
        """
        # Detector code: shift from 9-14 to 0-5
        det_bins = (calo_hits[:, :, 4].round().long() - 9).clamp(0, N_DETECTORS - 1)
        eta_bins = _digitize(calo_hits[:, :, 0], N_BINS_ETA, *ETA_RANGE)
        phi_bins = _digitize(calo_hits[:, :, 1], N_BINS_PHI, *PHI_RANGE)
        loge_bins = _digitize(calo_hits[:, :, 2], N_BINS_LOGE, *LOGE_RANGE)
        return det_bins, eta_bins, phi_bins, loge_bins

    def _embed_hits(
        self,
        det_bins: torch.Tensor,
        eta_bins: torch.Tensor,
        phi_bins: torch.Tensor,
        loge_bins: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat([
            self.det_embedding(det_bins),
            self.eta_embedding(eta_bins),
            self.phi_embedding(phi_bins),
            self.loge_embedding(loge_bins),
        ], dim=-1)

    def forward(
        self,
        calo_hits: torch.Tensor,
        cond: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Teacher-forced forward pass.

        Args:
            calo_hits: (B, N, 5) normalized, sorted by descending logE
            cond: (B, cond_dim) particle embedding
            mask: (B, N) bool
        """
        B, N, _ = calo_hits.shape
        device = calo_hits.device

        det_bins, eta_bins, phi_bins, loge_bins = self._tokenize(calo_hits)

        h = self._embed_hits(det_bins, eta_bins, phi_bins, loge_bins)
        pos = self.pos_embedding(torch.arange(N, device=device)).unsqueeze(0)
        h = h + pos

        memory = self.cond_proj(cond).unsqueeze(1)
        causal_mask = self._causal_mask(N, device)
        tgt_key_padding_mask = ~mask

        h = self.decoder(
            tgt=h, memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )

        return {
            "det_logits": self.det_head(h),
            "eta_logits": self.eta_head(h),
            "phi_logits": self.phi_head(h),
            "loge_logits": self.loge_head(h),
        }

    def loss(
        self,
        calo_hits: torch.Tensor,
        cond: torch.Tensor,
        mask: torch.Tensor,
        n_hits: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """CE loss for all token types. At position i, predict tokens for i+1."""
        B, N, _ = calo_hits.shape
        device = calo_hits.device

        out = self.forward(calo_hits, cond, mask)
        det_bins, eta_bins, phi_bins, loge_bins = self._tokenize(calo_hits)

        # Targets: shifted by 1
        target_det = torch.zeros_like(det_bins)
        target_det[:, :-1] = det_bins[:, 1:]
        target_eta = torch.zeros_like(eta_bins)
        target_eta[:, :-1] = eta_bins[:, 1:]
        target_phi = torch.zeros_like(phi_bins)
        target_phi[:, :-1] = phi_bins[:, 1:]
        target_loge = torch.zeros_like(loge_bins)
        target_loge[:, :-1] = loge_bins[:, 1:]

        # Valid prediction mask: positions 0..n_hits-2
        pred_mask = torch.zeros(B, N, dtype=torch.bool, device=device)
        for b in range(B):
            nh = n_hits[b].item()
            if nh > 1:
                pred_mask[b, :nh - 1] = True

        if not pred_mask.any():
            zero = torch.tensor(0.0, device=device)
            return {
                "calo_detector_loss": zero,
                "calo_position_loss": zero,
                "calo_ar_loss": zero,
            }

        flat_mask = pred_mask.view(-1)

        det_loss = F.cross_entropy(
            out["det_logits"].view(-1, N_DETECTORS)[flat_mask],
            target_det.view(-1)[flat_mask],
        )
        eta_loss = F.cross_entropy(
            out["eta_logits"].view(-1, N_BINS_ETA)[flat_mask],
            target_eta.view(-1)[flat_mask],
        )
        phi_loss = F.cross_entropy(
            out["phi_logits"].view(-1, N_BINS_PHI)[flat_mask],
            target_phi.view(-1)[flat_mask],
        )
        loge_loss = F.cross_entropy(
            out["loge_logits"].view(-1, N_BINS_LOGE)[flat_mask],
            target_loge.view(-1)[flat_mask],
        )

        position_loss = (eta_loss + phi_loss + loge_loss) / 3

        return {
            "calo_detector_loss": det_loss,
            "calo_position_loss": position_loss,
            "calo_ar_loss": det_loss + position_loss,
        }

    @torch.no_grad()
    def generate(
        self,
        cond: torch.Tensor,
        n_hits: torch.Tensor,
    ) -> torch.Tensor:
        """Generate calo hits in physical units.

        Returns:
            hits: (B, N_max, 5) — physical (eta, phi, log_energy, contrib_frac, detector_code)
        """
        B = cond.shape[0]
        device = cond.device
        max_n = n_hits.max().item()
        if max_n == 0:
            return torch.zeros(B, 1, 5, device=device)

        # BOS: use N_DETECTORS as BOS token for detector, 0 for others
        gen_det = torch.full((B, max_n), N_DETECTORS, dtype=torch.long, device=device)
        gen_eta = torch.zeros(B, max_n, dtype=torch.long, device=device)
        gen_phi = torch.zeros(B, max_n, dtype=torch.long, device=device)
        gen_loge = torch.zeros(B, max_n, dtype=torch.long, device=device)

        memory = self.cond_proj(cond).unsqueeze(1)

        for step in range(max_n):
            active = n_hits > step
            if not active.any():
                break

            seq_len = step + 1
            h = self._embed_hits(
                gen_det[:, :seq_len],
                gen_eta[:, :seq_len],
                gen_phi[:, :seq_len],
                gen_loge[:, :seq_len],
            )
            pos = self.pos_embedding(torch.arange(seq_len, device=device)).unsqueeze(0)
            h = h + pos

            causal_mask = self._causal_mask(seq_len, device)
            h = self.decoder(tgt=h, memory=memory, tgt_mask=causal_mask)

            last_h = h[:, -1]

            next_det = torch.distributions.Categorical(logits=self.det_head(last_h)).sample()
            next_eta = torch.distributions.Categorical(logits=self.eta_head(last_h)).sample()
            next_phi = torch.distributions.Categorical(logits=self.phi_head(last_h)).sample()
            next_loge = torch.distributions.Categorical(logits=self.loge_head(last_h)).sample()

            gen_det[:, step] = torch.where(active, next_det, gen_det[:, step])
            gen_eta[:, step] = torch.where(active, next_eta, gen_eta[:, step])
            gen_phi[:, step] = torch.where(active, next_phi, gen_phi[:, step])
            gen_loge[:, step] = torch.where(active, next_loge, gen_loge[:, step])

        hit_mask = torch.arange(max_n, device=device).unsqueeze(0) < n_hits.unsqueeze(1)

        # Convert bins to normalized values, then to physical
        eta_norm = self._eta_centers[gen_eta]
        phi_norm = self._phi_centers[gen_phi]
        loge_norm = self._loge_centers[gen_loge]

        # Denormalize to physical units
        eta_phys = eta_norm * CALO_STD[0] + CALO_MEAN[0]
        phi_phys = phi_norm * CALO_STD[1] + CALO_MEAN[1]
        loge_phys = loge_norm * CALO_STD[2] + CALO_MEAN[2]
        contrib = torch.ones(B, max_n, device=device)
        det_codes = (gen_det.clamp(0, N_DETECTORS - 1) + 9).float()

        hits = torch.stack([eta_phys, phi_phys, loge_phys, contrib, det_codes], dim=-1)
        hits = hits * hit_mask.unsqueeze(-1).float()

        return hits
