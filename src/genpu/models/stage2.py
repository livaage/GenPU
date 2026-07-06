"""Stage 2: Per-particle detector response model.

Architecture:
- Particle encoder with vertex features -> embedding
- Zero-inflated Poisson hit count heads for tracker and calo
- Tracker: tokenized autoregressive (layer class + binned r, phi, z, time)
- Calo: tokenized autoregressive (detector code + binned eta, phi, log_energy)
"""

import torch
import torch.nn as nn

from genpu.models.particle_encoder import ParticleEncoder
from genpu.models.hit_count_head import HitCountHead
from genpu.models.tracker_ar import TrackerARModel
from genpu.models.calo_ar import CaloARModel
from genpu.models.calo_set import CaloSetModel


class Stage2Model(nn.Module):
    """Stage 2: tokenized AR tracker + {AR or set-prediction} calo."""

    def __init__(
        self,
        embed_dim: int = 128,
        max_tracker_hits: int = 32,
        max_calo_hits: int = 64,
        n_denoiser_layers: int = 4,
        n_heads: int = 4,
        diffusion_timesteps: int = 1000,  # kept for config compatibility
        dropout: float = 0.0,
        calo_model: str = "ar",  # "ar" | "set"
        # Legacy params kept for API compatibility
        calo_hit_dim: int = 5,
    ):
        super().__init__()

        if calo_model not in ("ar", "set"):
            raise ValueError(f"calo_model must be 'ar' or 'set', got {calo_model!r}")
        self.calo_model = calo_model

        self.encoder = ParticleEncoder(embed_dim=embed_dim)

        self.hit_count = HitCountHead(
            embed_dim=embed_dim,
            max_tracker_hits=max_tracker_hits,
            max_calo_hits=max_calo_hits,
        )

        self.tracker_ar = TrackerARModel(
            cond_dim=embed_dim,
            model_dim=embed_dim,
            n_layers=n_denoiser_layers,
            n_heads=n_heads,
            max_hits=max_tracker_hits,
            dropout=dropout,
        )

        calo_cls = CaloARModel if calo_model == "ar" else CaloSetModel
        # Attribute name kept as `calo_ar` so existing AR checkpoints still load.
        self.calo_ar = calo_cls(
            cond_dim=embed_dim,
            model_dim=embed_dim,
            n_layers=n_denoiser_layers,
            n_heads=n_heads,
            max_hits=max_calo_hits,
            dropout=dropout,
        )

    def training_step(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        pf = batch["particle_features"]
        pa = batch.get("particle_aux")
        device = pf.device

        emb = self.encoder(pf, pa)

        # Hit count loss
        count_losses = self.hit_count.loss(emb, batch["n_tracker"], batch["n_calo"])
        losses = dict(count_losses)

        # ── Tracker: tokenized AR ──
        trk_has_hits = batch["n_tracker"] > 0
        if trk_has_hits.any():
            trk_emb = emb[trk_has_hits]
            trk_hits = batch["tracker_hits"][trk_has_hits]
            trk_mask = batch["tracker_mask"][trk_has_hits]
            n_trk = batch["n_tracker"][trk_has_hits]

            trk_layer_classes = trk_hits[:, :, 0].long()
            trk_continuous = trk_hits[:, :, 1:]  # per-layer residuals

            # Sort by physical r (ascending)
            _lm = self.tracker_ar._layer_means
            _ls = self.tracker_ar._layer_stds
            for b in range(trk_continuous.shape[0]):
                nh = n_trk[b].item()
                if nh > 1:
                    lc = trk_layer_classes[b, :nh].clamp(0, 47)
                    r_phys = trk_continuous[b, :nh, 0] * _ls[lc, 0] + _lm[lc, 0]
                    sort_idx = r_phys.argsort()
                    trk_layer_classes[b, :nh] = trk_layer_classes[b, :nh][sort_idx]
                    trk_continuous[b, :nh] = trk_continuous[b, :nh][sort_idx]

            ar_losses = self.tracker_ar.loss(
                trk_layer_classes, trk_continuous, trk_emb, trk_mask, n_trk,
            )
            losses.update(ar_losses)
        else:
            losses["tracker_layer_loss"] = torch.tensor(0.0, device=device)
            losses["tracker_continuous_loss"] = torch.tensor(0.0, device=device)
            losses["tracker_ar_loss"] = torch.tensor(0.0, device=device)

        # ── Calo: tokenized AR (sorted by descending logE) ──
        cal_has_hits = batch["n_calo"] > 0
        if cal_has_hits.any():
            cal_emb = emb[cal_has_hits]
            cal_hits = batch["calo_hits"][cal_has_hits]  # (B', N, 5) normalized
            cal_mask = batch["calo_mask"][cal_has_hits]
            n_cal = batch["n_calo"][cal_has_hits]

            # AR model needs shower-core-first ordering; set model is
            # permutation-invariant so ordering is irrelevant.
            if self.calo_model == "ar":
                for b in range(cal_hits.shape[0]):
                    nh = n_cal[b].item()
                    if nh > 1:
                        sort_idx = cal_hits[b, :nh, 2].argsort(descending=True)
                        cal_hits[b, :nh] = cal_hits[b, :nh][sort_idx]

            calo_losses = self.calo_ar.loss(cal_hits, cal_emb, cal_mask, n_cal)
            losses.update(calo_losses)
        else:
            losses["calo_detector_loss"] = torch.tensor(0.0, device=device)
            losses["calo_position_loss"] = torch.tensor(0.0, device=device)
            losses["calo_ar_loss"] = torch.tensor(0.0, device=device)

        losses["total_loss"] = (
            losses["total_count_loss"]
            + losses["tracker_ar_loss"]
            + losses["calo_ar_loss"]
        )
        return losses

    @torch.no_grad()
    def generate(
        self,
        particle_features: torch.Tensor,
        particle_aux: torch.Tensor | None = None,
        n_steps: int = 50,  # kept for API compatibility (unused now)
        eta: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        B = particle_features.shape[0]
        device = particle_features.device

        emb = self.encoder(particle_features, particle_aux)

        # Sample hit counts
        n_trk, n_cal = self.hit_count.sample(emb)

        # ── Tracker ──
        trk_out, trk_layers = self.tracker_ar.generate(emb, n_trk)
        max_trk = trk_out.shape[1]
        trk_mask = torch.arange(max_trk, device=device).unsqueeze(0) < n_trk.unsqueeze(1)

        # ── Calo ──
        cal_hits = self.calo_ar.generate(emb, n_cal)
        max_cal = cal_hits.shape[1]
        cal_mask = torch.arange(max_cal, device=device).unsqueeze(0) < n_cal.unsqueeze(1)

        return {
            "tracker_hits": trk_out,
            "tracker_mask": trk_mask,
            "calo_hits": cal_hits,
            "calo_mask": cal_mask,
            "n_tracker": n_trk,
            "n_calo": n_cal,
        }
