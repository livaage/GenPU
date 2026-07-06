"""Parallel (non-autoregressive) set predictor for calorimeter hits.

Alternative to calo_ar: rather than generating hits one-by-one in an imposed
energy ordering, this model produces all hits in a single forward pass using
learned "slot queries" that cross-attend to the particle conditioning, DETR-
style. Training uses Hungarian matching so the loss is permutation-invariant —
no artificial ordering, no exposure bias.

Outputs are tokenized the same way as calo_ar (detector + binned eta/phi/logE)
so bin centers, ranges, and normalization constants can be shared.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

N_DETECTORS = 6  # detector codes 9-14

N_BINS_ETA = 128
N_BINS_PHI = 128
N_BINS_LOGE = 128

ETA_RANGE = (-2.0, 2.0)
PHI_RANGE = (-2.0, 2.0)
LOGE_RANGE = (-5.0, 4.0)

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


class CaloSetModel(nn.Module):
    """Parallel set predictor: learned queries -> tokenized hit attributes."""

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

        # Learned slot queries — each slot learns its own "specialty"
        self.query_embedding = nn.Embedding(max_hits, model_dim)

        # Particle conditioning (+ optional n_hits scalar injection)
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim + 1, model_dim),
            nn.SiLU(),
            nn.Linear(model_dim, model_dim),
        )

        # Transformer decoder: queries cross-attend to particle memory and
        # self-attend among themselves (no causal mask — all slots see all).
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=model_dim,
            nhead=n_heads,
            dim_feedforward=model_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)

        # Output heads (same as calo_ar)
        self.det_head = nn.Linear(model_dim, N_DETECTORS)
        self.eta_head = nn.Linear(model_dim, N_BINS_ETA)
        self.phi_head = nn.Linear(model_dim, N_BINS_PHI)
        self.loge_head = nn.Linear(model_dim, N_BINS_LOGE)

        self.register_buffer("_eta_centers", _make_bin_centers(N_BINS_ETA, *ETA_RANGE))
        self.register_buffer("_phi_centers", _make_bin_centers(N_BINS_PHI, *PHI_RANGE))
        self.register_buffer("_loge_centers", _make_bin_centers(N_BINS_LOGE, *LOGE_RANGE))

    def _tokenize(self, calo_hits: torch.Tensor) -> tuple[torch.Tensor, ...]:
        det_bins = (calo_hits[:, :, 4].round().long() - 9).clamp(0, N_DETECTORS - 1)
        eta_bins = _digitize(calo_hits[:, :, 0], N_BINS_ETA, *ETA_RANGE)
        phi_bins = _digitize(calo_hits[:, :, 1], N_BINS_PHI, *PHI_RANGE)
        loge_bins = _digitize(calo_hits[:, :, 2], N_BINS_LOGE, *LOGE_RANGE)
        return det_bins, eta_bins, phi_bins, loge_bins

    def forward(
        self,
        cond: torch.Tensor,
        n_hits: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Parallel forward: returns logits for all slots.

        Args:
            cond: (B, cond_dim) particle embedding
            n_hits: (B,) long — injected as conditioning scalar (normalized)
        """
        B = cond.shape[0]
        device = cond.device

        n_norm = (n_hits.float() / self.max_hits).unsqueeze(-1)
        memory = self.cond_proj(torch.cat([cond, n_norm], dim=-1)).unsqueeze(1)

        queries = self.query_embedding(torch.arange(self.max_hits, device=device))
        queries = queries.unsqueeze(0).expand(B, -1, -1)

        h = self.decoder(tgt=queries, memory=memory)

        return {
            "det_logits": self.det_head(h),
            "eta_logits": self.eta_head(h),
            "phi_logits": self.phi_head(h),
            "loge_logits": self.loge_head(h),
        }

    def _hungarian_match(
        self,
        pred_logits: dict[str, torch.Tensor],
        target_bins: tuple[torch.Tensor, ...],
        n_hits: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Per-sample Hungarian assignment of slots to ground-truth hits.

        Returns list of (nh,) long tensors giving the slot index matched to
        each of the sample's nh ground-truth hits.
        """
        B = pred_logits["det_logits"].shape[0]
        device = pred_logits["det_logits"].device

        det_logp = F.log_softmax(pred_logits["det_logits"], dim=-1)
        eta_logp = F.log_softmax(pred_logits["eta_logits"], dim=-1)
        phi_logp = F.log_softmax(pred_logits["phi_logits"], dim=-1)
        loge_logp = F.log_softmax(pred_logits["loge_logits"], dim=-1)

        det_b, eta_b, phi_b, loge_b = target_bins
        matches: list[torch.Tensor] = []

        for b in range(B):
            nh = int(n_hits[b].item())
            if nh == 0:
                matches.append(torch.empty(0, dtype=torch.long, device=device))
                continue

            # Cost[i, j] = -logp of true token j under slot i (summed attrs)
            cost = -(
                det_logp[b][:, det_b[b, :nh]]
                + eta_logp[b][:, eta_b[b, :nh]]
                + phi_logp[b][:, phi_b[b, :nh]]
                + loge_logp[b][:, loge_b[b, :nh]]
            )  # (max_hits, nh)

            cost_np = cost.detach().cpu().numpy()
            row_idx, col_idx = linear_sum_assignment(cost_np)
            # We want: for each target j (0..nh-1), which slot was matched.
            # linear_sum_assignment returns rows=slots, cols=targets; since
            # the cost matrix is (max_hits, nh), every column gets a unique row.
            slot_for_target = torch.full((nh,), -1, dtype=torch.long, device=device)
            for r, c in zip(row_idx, col_idx):
                slot_for_target[c] = int(r)
            matches.append(slot_for_target)

        return matches

    def loss(
        self,
        calo_hits: torch.Tensor,
        cond: torch.Tensor,
        mask: torch.Tensor,
        n_hits: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Permutation-invariant set loss via Hungarian matching.

        Args:
            calo_hits: (B, N, 5) normalized — ordering is irrelevant here
            cond: (B, cond_dim)
            mask: (B, N) bool — unused (kept for API parity with calo_ar)
            n_hits: (B,) long
        """
        del mask  # parity with calo_ar.loss signature

        device = calo_hits.device
        out = self.forward(cond, n_hits)
        target_bins = self._tokenize(calo_hits)

        matches = self._hungarian_match(out, target_bins, n_hits)

        # Gather matched predictions and targets across the batch
        pred_slots: list[tuple[int, int]] = []  # (batch_idx, slot_idx)
        tgt_positions: list[tuple[int, int]] = []  # (batch_idx, target_idx)
        for b, slot_for_target in enumerate(matches):
            for j, s in enumerate(slot_for_target.tolist()):
                pred_slots.append((b, s))
                tgt_positions.append((b, j))

        if not pred_slots:
            zero = torch.tensor(0.0, device=device)
            return {
                "calo_detector_loss": zero,
                "calo_position_loss": zero,
                "calo_set_loss": zero,
                "calo_ar_loss": zero,  # alias for stage2 total_loss wiring
            }

        b_idx = torch.tensor([p[0] for p in pred_slots], device=device)
        s_idx = torch.tensor([p[1] for p in pred_slots], device=device)
        t_idx = torch.tensor([p[1] for p in tgt_positions], device=device)

        det_logits = out["det_logits"][b_idx, s_idx]
        eta_logits = out["eta_logits"][b_idx, s_idx]
        phi_logits = out["phi_logits"][b_idx, s_idx]
        loge_logits = out["loge_logits"][b_idx, s_idx]

        det_b, eta_b, phi_b, loge_b = target_bins
        det_t = det_b[b_idx, t_idx]
        eta_t = eta_b[b_idx, t_idx]
        phi_t = phi_b[b_idx, t_idx]
        loge_t = loge_b[b_idx, t_idx]

        det_loss = F.cross_entropy(det_logits, det_t)
        eta_loss = F.cross_entropy(eta_logits, eta_t)
        phi_loss = F.cross_entropy(phi_logits, phi_t)
        loge_loss = F.cross_entropy(loge_logits, loge_t)

        position_loss = (eta_loss + phi_loss + loge_loss) / 3
        total = det_loss + position_loss

        return {
            "calo_detector_loss": det_loss,
            "calo_position_loss": position_loss,
            "calo_set_loss": total,
            "calo_ar_loss": total,  # alias so stage2.total_loss wiring is unchanged
        }

    @torch.no_grad()
    def generate(
        self,
        cond: torch.Tensor,
        n_hits: torch.Tensor,
    ) -> torch.Tensor:
        """Generate calo hits in physical units.

        Takes the first n_hits[b] slots per sample (slots are exchangeable at
        inference, so any nh of them is fine — position has no physical meaning).
        """
        B = cond.shape[0]
        device = cond.device
        max_n = int(n_hits.max().item()) if n_hits.numel() > 0 else 0
        if max_n == 0:
            return torch.zeros(B, 1, 5, device=device)

        out = self.forward(cond, n_hits)

        det_bins = torch.distributions.Categorical(logits=out["det_logits"]).sample()
        eta_bins = torch.distributions.Categorical(logits=out["eta_logits"]).sample()
        phi_bins = torch.distributions.Categorical(logits=out["phi_logits"]).sample()
        loge_bins = torch.distributions.Categorical(logits=out["loge_logits"]).sample()

        # Keep only the first max_n slots (all slots are exchangeable)
        det_bins = det_bins[:, :max_n]
        eta_bins = eta_bins[:, :max_n]
        phi_bins = phi_bins[:, :max_n]
        loge_bins = loge_bins[:, :max_n]

        hit_mask = torch.arange(max_n, device=device).unsqueeze(0) < n_hits.unsqueeze(1)

        eta_norm = self._eta_centers[eta_bins]
        phi_norm = self._phi_centers[phi_bins]
        loge_norm = self._loge_centers[loge_bins]

        eta_phys = eta_norm * CALO_STD[0] + CALO_MEAN[0]
        phi_phys = phi_norm * CALO_STD[1] + CALO_MEAN[1]
        loge_phys = loge_norm * CALO_STD[2] + CALO_MEAN[2]
        contrib = torch.ones(B, max_n, device=device)
        det_codes = (det_bins.clamp(0, N_DETECTORS - 1) + 9).float()

        hits = torch.stack([eta_phys, phi_phys, loge_phys, contrib, det_codes], dim=-1)
        hits = hits * hit_mask.unsqueeze(-1).float()

        return hits
