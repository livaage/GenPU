"""Hit count prediction via Zero-Inflated Poisson (ZIP) regression.

Predicts two things per hit type (tracker, calo):
1. p_zero: probability of exactly 0 hits (does the particle reach this detector?)
2. log(lambda): Poisson rate for the non-zero case (how many hits if it does?)

This addresses the highly zero-inflated distributions in the data. For example,
77% of protons produce 0 tracker hits (they're low-pT secondaries that don't
reach the tracker), but those that do produce ~5 hits on average. A plain Poisson
with lambda=1.2 can't capture this bimodality.

ZIP NLL:
  P(n=0) = p_zero + (1 - p_zero) * exp(-lambda)
  P(n>0) = (1 - p_zero) * Poisson(n; lambda)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HitCountHead(nn.Module):
    """Predict tracker and calo hit counts via Zero-Inflated Poisson."""

    def __init__(
        self,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        max_tracker_hits: int = 32,
        max_calo_hits: int = 64,
    ):
        super().__init__()
        self.max_tracker_hits = max_tracker_hits
        self.max_calo_hits = max_calo_hits

        self.shared = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        # Each head outputs 2 values: (logit_p_zero, log_lambda)
        self.tracker_head = nn.Linear(hidden_dim, 2)
        self.calo_head = nn.Linear(hidden_dim, 2)

    def forward(self, particle_emb: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.shared(particle_emb)
        trk = self.tracker_head(h)
        cal = self.calo_head(h)
        return {
            "tracker_logit_p_zero": trk[:, 0],
            "tracker_log_lambda": trk[:, 1],
            "calo_logit_p_zero": cal[:, 0],
            "calo_log_lambda": cal[:, 1],
        }

    def _zip_nll(
        self,
        logit_p_zero: torch.Tensor,
        log_lambda: torch.Tensor,
        n: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-Inflated Poisson negative log-likelihood.

        P(n=0) = p_zero + (1 - p_zero) * exp(-lambda)
        P(n>0) = (1 - p_zero) * lambda^n * exp(-lambda) / n!

        We compute in log space for numerical stability.
        """
        log_lambda = log_lambda.clamp(-3, 4.5)
        lam = torch.exp(log_lambda)

        # Log-probabilities
        log_p_zero = F.logsigmoid(logit_p_zero)
        log_p_nonzero = F.logsigmoid(-logit_p_zero)  # log(1 - p_zero)

        is_zero = (n == 0).float()

        # For n=0: log P(0) = log(p_zero + (1-p_zero)*exp(-lambda))
        #        = log(exp(log_p_zero) + exp(log_p_nonzero - lambda))
        log_prob_zero = torch.logaddexp(log_p_zero, log_p_nonzero - lam)

        # For n>0: log P(n) = log(1-p_zero) + n*log(lambda) - lambda - log(n!)
        # We drop log(n!) since it's constant w.r.t. parameters
        log_prob_nonzero = log_p_nonzero + n.float() * log_lambda - lam

        nll = -(is_zero * log_prob_zero + (1 - is_zero) * log_prob_nonzero)
        return nll.mean()

    def loss(
        self,
        particle_emb: torch.Tensor,
        n_tracker: torch.Tensor,
        n_calo: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out = self.forward(particle_emb)

        trk_loss = self._zip_nll(
            out["tracker_logit_p_zero"], out["tracker_log_lambda"], n_tracker,
        )
        cal_loss = self._zip_nll(
            out["calo_logit_p_zero"], out["calo_log_lambda"], n_calo,
        )

        return {
            "tracker_count_loss": trk_loss,
            "calo_count_loss": cal_loss,
            "total_count_loss": trk_loss + cal_loss,
        }

    @torch.no_grad()
    def sample(self, particle_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample hit counts from ZIP distributions."""
        out = self.forward(particle_emb)

        # Sample: first decide zero/nonzero, then sample count
        trk_p_zero = torch.sigmoid(out["tracker_logit_p_zero"])
        cal_p_zero = torch.sigmoid(out["calo_logit_p_zero"])

        trk_is_zero = torch.bernoulli(trk_p_zero).bool()
        cal_is_zero = torch.bernoulli(cal_p_zero).bool()

        trk_lambda = torch.exp(out["tracker_log_lambda"].clamp(-3, 4))
        cal_lambda = torch.exp(out["calo_log_lambda"].clamp(-3, 4.5))

        # Sample from Poisson (for non-zero case, need at least 1)
        n_trk = torch.poisson(trk_lambda).long()
        n_trk = torch.where(trk_is_zero, torch.zeros_like(n_trk), n_trk.clamp(min=1))

        n_cal = torch.poisson(cal_lambda).long()
        n_cal = torch.where(cal_is_zero, torch.zeros_like(n_cal), n_cal.clamp(min=1))

        n_trk = n_trk.clamp(max=self.max_tracker_hits)
        n_cal = n_cal.clamp(max=self.max_calo_hits)

        return n_trk, n_cal
