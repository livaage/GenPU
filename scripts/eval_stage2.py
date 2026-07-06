#!/usr/bin/env python
"""Evaluate Stage 2 model: generate hits for held-out particles, produce validation plots.

Usage:
    python scripts/eval_stage2.py --checkpoint PATH [--n_samples 5000] [--n_steps 50]

Produces plots in {checkpoint_dir}/eval/:
1. Hit count distributions (predicted vs true)
2. Tracker hit spatial distributions (r, phi, z, time)
3. Calo hit distributions (eta, phi, energy, contrib_frac, detector)
4. Per-particle hit count accuracy by PDG class and pT bin
5. Example event displays
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from genpu.dataset import ParticleHitDataset, TRACKER_MEAN, TRACKER_STD, CALO_MEAN, CALO_STD
from genpu.detector_geometry import LAYER_MEANS, LAYER_STDS, N_LAYERS
from genpu.models.stage2 import Stage2Model
from genpu.preprocessing import N_PDG_CLASSES, PDG_TO_CLASS

# Reverse map for plot labels
CLASS_TO_NAME = {
    0: "e-", 1: "e+", 2: "γ", 3: "π+", 4: "π-",
    5: "K+", 6: "K-", 7: "p", 8: "p̄",
    9: "n", 10: "n̄", 11: "μ-", 12: "μ+",
    13: "K0L", 14: "K0S", 15: "π0", 16: "other",
}


def denorm_tracker(hits_norm, layer_classes=None):
    """Denormalize tracker hits from per-layer-standardized to physical units.

    Args:
        hits_norm: (N, 4) per-layer-standardized (r, phi, z, time) residuals
        layer_classes: (N,) int layer class indices. If None, falls back to global normalization.
    """
    out = hits_norm.copy()
    if layer_classes is not None:
        lc = np.clip(layer_classes.astype(int), 0, N_LAYERS - 1)
        out = out * LAYER_STDS[lc] + LAYER_MEANS[lc]
    else:
        # Legacy global normalization
        out = out * TRACKER_STD[1:] + TRACKER_MEAN[1:]
    return out


def denorm_calo(hits_norm):
    """Denormalize calo hits from normalized to physical units."""
    # hits_norm is (N, 5): normalized eta, phi, log_energy, contrib_frac, detector
    out = hits_norm.copy()
    out[:, :4] = out[:, :4] * CALO_STD[:4] + CALO_MEAN[:4]
    return out


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = Stage2Model(
        embed_dim=cfg["embed_dim"],
        max_tracker_hits=cfg["max_tracker_hits"],
        max_calo_hits=cfg["max_calo_hits"],
        n_denoiser_layers=cfg["n_denoiser_layers"],
        n_heads=cfg["n_heads"],
        diffusion_timesteps=cfg["diffusion_timesteps"],
    ).to(device)

    # Handle renamed keys from older checkpoints
    state = ckpt["model_state_dict"]
    remapped = {}
    for k, v in state.items():
        new_k = k.replace("calo_count_head.", "hit_count.")
        remapped[new_k] = v
    model.load_state_dict(remapped, strict=False)
    model.eval()
    return model, cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="/scratch/gpfs/IOJALVO/lv7805/genpu_data/preprocessed")
    parser.add_argument("--n_samples", type=int, default=5000, help="Number of particles to evaluate")
    parser.add_argument("--n_steps", type=int, default=50, help="DDIM sampling steps")
    parser.add_argument("--eval_shards", type=int, nargs="+", default=[0], help="Shard indices for eval")
    parser.add_argument("--batch_size", type=int, default=256)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Output dir
    ckpt_path = Path(args.checkpoint)
    eval_dir = ckpt_path.parent / "eval"
    eval_dir.mkdir(exist_ok=True)

    # Load model
    print(f"Loading model from {ckpt_path}...")
    model, cfg = load_model(ckpt_path, device)

    # Load eval data
    print(f"Loading eval data (shards {args.eval_shards})...")
    dataset = ParticleHitDataset(
        args.data_dir,
        shard_indices=args.eval_shards,
        max_tracker_hits=cfg["max_tracker_hits"],
        max_calo_hits=cfg["max_calo_hits"],
    )

    n_eval = min(args.n_samples, len(dataset))
    print(f"  Evaluating {n_eval} particles")

    # Collect ground truth and generated hits
    true_n_trk, true_n_cal = [], []
    gen_n_trk, gen_n_cal = [], []
    true_trk_features, gen_trk_features = [], []
    true_cal_features, gen_cal_features = [], []
    particle_pdg_classes = []
    particle_log_pt = []

    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, range(n_eval)),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=ParticleHitDataset.collate_fn,
        num_workers=2,
    )

    for batch in tqdm(loader, desc="Generating"):
        pf = batch["particle_features"].to(device)
        pa = batch["particle_aux"].to(device) if "particle_aux" in batch else None
        B = pf.shape[0]

        # Ground truth
        true_n_trk.append(batch["n_tracker"].numpy())
        true_n_cal.append(batch["n_calo"].numpy())
        particle_pdg_classes.append(pf[:, 3].cpu().numpy())
        particle_log_pt.append(pf[:, 0].cpu().numpy())

        # Collect true hit features (unpadded, denormalized)
        for i in range(B):
            nt = batch["n_tracker"][i].item()
            nc = batch["n_calo"][i].item()
            if nt > 0:
                # Dataset returns (layer_class, r_resid, phi_resid, z_resid, time_resid)
                # per-layer-standardized. Denorm using layer classes.
                trk_lc = batch["tracker_hits"][i, :nt, 0].numpy()  # layer classes
                trk_resid = batch["tracker_hits"][i, :nt, 1:].numpy()  # (nt, 4)
                true_trk_features.append(denorm_tracker(trk_resid, trk_lc))
            if nc > 0:
                cal_norm = batch["calo_hits"][i, :nc].numpy()  # (nc, 5)
                true_cal_features.append(denorm_calo(cal_norm))

        # Generate
        gen = model.generate(pf, particle_aux=pa, n_steps=args.n_steps)
        gen_n_trk.append(gen["n_tracker"].cpu().numpy())
        gen_n_cal.append(gen["n_calo"].cpu().numpy())

        for i in range(B):
            nt = gen["n_tracker"][i].item()
            nc = gen["n_calo"][i].item()
            if nt > 0:
                # Generated hits are in physical units (helix model) — no denorm needed
                gen_trk_features.append(gen["tracker_hits"][i, :nt].cpu().numpy())
            if nc > 0:
                # Generated hits are in physical units (shower model) — no denorm needed
                gen_cal_features.append(gen["calo_hits"][i, :nc].cpu().numpy())

    true_n_trk = np.concatenate(true_n_trk)
    true_n_cal = np.concatenate(true_n_cal)
    gen_n_trk = np.concatenate(gen_n_trk)
    gen_n_cal = np.concatenate(gen_n_cal)
    particle_pdg_classes = np.concatenate(particle_pdg_classes).astype(int)
    particle_log_pt = np.concatenate(particle_log_pt)

    # ── Plot 1: Hit count distributions ─────────────────────────────────────

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    max_trk = max(true_n_trk.max(), gen_n_trk.max()) + 1
    bins = np.arange(0, min(max_trk, 40))
    axes[0].hist(true_n_trk, bins=bins, alpha=0.6, label="True", density=True)
    axes[0].hist(gen_n_trk, bins=bins, alpha=0.6, label="Generated", density=True)
    axes[0].set_xlabel("Tracker hits per particle")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Tracker hit count distribution")
    axes[0].legend()

    max_cal = max(true_n_cal.max(), gen_n_cal.max()) + 1
    bins = np.arange(0, min(max_cal, 80))
    axes[1].hist(true_n_cal, bins=bins, alpha=0.6, label="True", density=True)
    axes[1].hist(gen_n_cal, bins=bins, alpha=0.6, label="Generated", density=True)
    axes[1].set_xlabel("Calo hits per particle")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Calo hit count distribution")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(eval_dir / "hit_count_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ── Plot 2: Hit counts by PDG class ─────────────────────────────────────

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    classes_present = sorted(set(particle_pdg_classes))
    class_names = [CLASS_TO_NAME.get(c, str(c)) for c in classes_present]

    true_trk_means = [true_n_trk[particle_pdg_classes == c].mean() for c in classes_present]
    gen_trk_means = [gen_n_trk[particle_pdg_classes == c].mean() for c in classes_present]

    x = np.arange(len(classes_present))
    w = 0.35
    axes[0].bar(x - w / 2, true_trk_means, w, label="True", alpha=0.7)
    axes[0].bar(x + w / 2, gen_trk_means, w, label="Generated", alpha=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(class_names)
    axes[0].set_ylabel("Mean tracker hits")
    axes[0].set_title("Mean tracker hits by particle species")
    axes[0].legend()

    true_cal_means = [true_n_cal[particle_pdg_classes == c].mean() for c in classes_present]
    gen_cal_means = [gen_n_cal[particle_pdg_classes == c].mean() for c in classes_present]

    axes[1].bar(x - w / 2, true_cal_means, w, label="True", alpha=0.7)
    axes[1].bar(x + w / 2, gen_cal_means, w, label="Generated", alpha=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(class_names)
    axes[1].set_ylabel("Mean calo hits")
    axes[1].set_title("Mean calo hits by particle species")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(eval_dir / "hit_counts_by_pdg.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ── Plot 3: Hit counts vs pT ────────────────────────────────────────────

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    pt_bins = np.linspace(particle_log_pt.min(), particle_log_pt.max(), 20)
    pt_centers = 0.5 * (pt_bins[:-1] + pt_bins[1:])
    pt_idx = np.digitize(particle_log_pt, pt_bins) - 1

    true_trk_vs_pt = [true_n_trk[pt_idx == i].mean() if (pt_idx == i).any() else 0 for i in range(len(pt_centers))]
    gen_trk_vs_pt = [gen_n_trk[pt_idx == i].mean() if (pt_idx == i).any() else 0 for i in range(len(pt_centers))]

    axes[0].plot(np.exp(pt_centers), true_trk_vs_pt, "o-", label="True", alpha=0.7)
    axes[0].plot(np.exp(pt_centers), gen_trk_vs_pt, "s--", label="Generated", alpha=0.7)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("pT [GeV]")
    axes[0].set_ylabel("Mean tracker hits")
    axes[0].set_title("Mean tracker hits vs pT")
    axes[0].legend()

    true_cal_vs_pt = [true_n_cal[pt_idx == i].mean() if (pt_idx == i).any() else 0 for i in range(len(pt_centers))]
    gen_cal_vs_pt = [gen_n_cal[pt_idx == i].mean() if (pt_idx == i).any() else 0 for i in range(len(pt_centers))]

    axes[1].plot(np.exp(pt_centers), true_cal_vs_pt, "o-", label="True", alpha=0.7)
    axes[1].plot(np.exp(pt_centers), gen_cal_vs_pt, "s--", label="Generated", alpha=0.7)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("pT [GeV]")
    axes[1].set_ylabel("Mean calo hits")
    axes[1].set_title("Mean calo hits vs pT")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(eval_dir / "hit_counts_vs_pt.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ── Plot 4: Tracker hit spatial distributions (physical units) ──────────

    if true_trk_features and gen_trk_features:
        true_trk = np.concatenate(true_trk_features)
        gen_trk = np.concatenate(gen_trk_features)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        trk_names = ["r [mm]", "φ [rad]", "z [mm]", "time [ns]"]

        for i, name in enumerate(trk_names):
            ax = axes[i // 2, i % 2]
            # Use true distribution's 0.5-99.5 percentile for plot range
            lo = np.percentile(true_trk[:, i], 0.5)
            hi = np.percentile(true_trk[:, i], 99.5)
            margin = (hi - lo) * 0.05
            lo, hi = lo - margin, hi + margin
            bins = np.linspace(lo, hi, 80)
            ax.hist(true_trk[:, i], bins=bins, alpha=0.6, label="True", density=True)
            ax.hist(gen_trk[:, i], bins=bins, alpha=0.6, label="Generated", density=True)
            ax.set_xlabel(name)
            ax.set_ylabel("Density")
            ax.legend()

        plt.suptitle("Tracker hit feature distributions (physical units)", fontsize=14)
        plt.tight_layout()
        plt.savefig(eval_dir / "tracker_hit_features.png", dpi=150, bbox_inches="tight")
        plt.close()

        # Also plot r-z and r-phi scatter (clipped to detector range)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        n_scatter = min(2000, len(true_trk), len(gen_trk))
        axes[0].scatter(true_trk[:n_scatter, 2], true_trk[:n_scatter, 0], s=1, alpha=0.3, label="True")
        axes[0].scatter(gen_trk[:n_scatter, 2], gen_trk[:n_scatter, 0], s=1, alpha=0.3, label="Generated")
        axes[0].set_xlabel("z [mm]")
        axes[0].set_ylabel("r [mm]")
        axes[0].set_title("Tracker r-z")
        axes[0].set_xlim(-3200, 3200)
        axes[0].set_ylim(0, 1100)
        axes[0].legend()

        axes[1].scatter(true_trk[:n_scatter, 1], true_trk[:n_scatter, 0], s=1, alpha=0.3, label="True")
        axes[1].scatter(gen_trk[:n_scatter, 1], gen_trk[:n_scatter, 0], s=1, alpha=0.3, label="Generated")
        axes[1].set_xlabel("φ [rad]")
        axes[1].set_ylabel("r [mm]")
        axes[1].set_title("Tracker r-φ")
        axes[1].set_xlim(-3.5, 3.5)
        axes[1].set_ylim(0, 1100)
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(eval_dir / "tracker_rz_rphi.png", dpi=150, bbox_inches="tight")
        plt.close()

    # ── Plot 5: Calo hit distributions (physical units) ─────────────────────

    if true_cal_features and gen_cal_features:
        true_cal = np.concatenate(true_cal_features)
        gen_cal = np.concatenate(gen_cal_features)

        fig, axes = plt.subplots(1, 5, figsize=(25, 5))
        cal_names = ["η", "φ", "log(energy)", "contrib_frac", "detector"]

        for i, name in enumerate(cal_names):
            ax = axes[i]
            lo = np.percentile(true_cal[:, i], 0.5)
            hi = np.percentile(true_cal[:, i], 99.5)
            margin = (hi - lo) * 0.05
            lo, hi = lo - margin, hi + margin
            bins = np.linspace(lo, hi, 80)
            ax.hist(true_cal[:, i], bins=bins, alpha=0.6, label="True", density=True)
            ax.hist(gen_cal[:, i], bins=bins, alpha=0.6, label="Generated", density=True)
            ax.set_xlabel(name)
            ax.set_ylabel("Density")
            ax.legend()

        plt.suptitle("Calo hit feature distributions (physical units)", fontsize=14)
        plt.tight_layout()
        plt.savefig(eval_dir / "calo_hit_features.png", dpi=150, bbox_inches="tight")
        plt.close()

        # Calo η-φ scatter (clip to physical range)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        n_scatter = min(5000, len(true_cal), len(gen_cal))

        eta_range = (-4.0, 4.0)
        phi_range = (-3.5, 3.5)
        loge_range = (-20, -2)

        axes[0].scatter(true_cal[:n_scatter, 0], true_cal[:n_scatter, 1], s=1, alpha=0.3, label="True")
        axes[0].scatter(gen_cal[:n_scatter, 0], gen_cal[:n_scatter, 1], s=1, alpha=0.3, label="Generated")
        axes[0].set_xlabel("η")
        axes[0].set_ylabel("φ [rad]")
        axes[0].set_title("Calo η-φ")
        axes[0].set_xlim(eta_range)
        axes[0].set_ylim(phi_range)
        axes[0].legend()

        # Calo η vs log(energy)
        axes[1].scatter(true_cal[:n_scatter, 0], true_cal[:n_scatter, 2], s=1, alpha=0.3, label="True")
        axes[1].scatter(gen_cal[:n_scatter, 0], gen_cal[:n_scatter, 2], s=1, alpha=0.3, label="Generated")
        axes[1].set_xlabel("η")
        axes[1].set_ylabel("log(energy)")
        axes[1].set_title("Calo η vs energy")
        axes[1].set_xlim(eta_range)
        axes[1].set_ylim(loge_range)
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(eval_dir / "calo_eta_phi.png", dpi=150, bbox_inches="tight")
        plt.close()

        # ── Plot 5b: Calo detector code breakdown ──────────────────────────────

        det_names = {9: "ECAL end-", 10: "ECAL bar", 11: "ECAL end+",
                     12: "HCAL end-", 13: "HCAL bar", 14: "HCAL end+"}
        true_det = true_cal[:, 4].round().astype(int)
        gen_det = gen_cal[:, 4].round().astype(int)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # (a) Detector code bar chart
        ax = axes[0, 0]
        codes = list(range(9, 15))
        true_frac = [(true_det == c).sum() / len(true_det) * 100 for c in codes]
        gen_frac = [(gen_det == c).sum() / len(gen_det) * 100 for c in codes]
        x = np.arange(len(codes))
        w = 0.35
        ax.bar(x - w/2, true_frac, w, label="True", alpha=0.7)
        ax.bar(x + w/2, gen_frac, w, label="Generated", alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([det_names[c] for c in codes], rotation=30)
        ax.set_ylabel("Fraction (%)")
        ax.set_title("Detector subsystem distribution")
        ax.legend()
        for i, (tf, gf) in enumerate(zip(true_frac, gen_frac)):
            ax.text(i - w/2, tf + 0.5, f"{tf:.1f}", ha="center", fontsize=8)
            ax.text(i + w/2, gf + 0.5, f"{gf:.1f}", ha="center", fontsize=8)

        # (b) Eta distribution per detector (ECAL vs HCAL)
        ax = axes[0, 1]
        ecal_codes = [9, 10, 11]
        hcal_codes = [12, 13, 14]
        true_ecal_mask = np.isin(true_det, ecal_codes)
        true_hcal_mask = np.isin(true_det, hcal_codes)
        gen_ecal_mask = np.isin(gen_det, ecal_codes)
        gen_hcal_mask = np.isin(gen_det, hcal_codes)
        eta_bins = np.linspace(-4, 4, 60)
        ax.hist(true_cal[true_ecal_mask, 0], bins=eta_bins, alpha=0.4, label="True ECAL", density=True, color="C0")
        ax.hist(true_cal[true_hcal_mask, 0], bins=eta_bins, alpha=0.4, label="True HCAL", density=True, color="C1")
        ax.hist(gen_cal[gen_ecal_mask, 0], bins=eta_bins, alpha=0.4, label="Gen ECAL", density=True, histtype="step", linewidth=2, color="C0")
        ax.hist(gen_cal[gen_hcal_mask, 0], bins=eta_bins, alpha=0.4, label="Gen HCAL", density=True, histtype="step", linewidth=2, color="C1")
        ax.set_xlabel("η")
        ax.set_ylabel("Density")
        ax.set_title("η distribution: ECAL vs HCAL")
        ax.legend(fontsize=8)

        # (c) Energy distribution per subsystem
        ax = axes[1, 0]
        loge_bins = np.linspace(-12, -4, 60)
        ax.hist(true_cal[true_ecal_mask, 2], bins=loge_bins, alpha=0.4, label="True ECAL", density=True, color="C0")
        ax.hist(true_cal[true_hcal_mask, 2], bins=loge_bins, alpha=0.4, label="True HCAL", density=True, color="C1")
        ax.hist(gen_cal[gen_ecal_mask, 2], bins=loge_bins, alpha=0.4, label="Gen ECAL", density=True, histtype="step", linewidth=2, color="C0")
        ax.hist(gen_cal[gen_hcal_mask, 2], bins=loge_bins, alpha=0.4, label="Gen HCAL", density=True, histtype="step", linewidth=2, color="C1")
        ax.set_xlabel("log(energy)")
        ax.set_ylabel("Density")
        ax.set_title("Energy distribution: ECAL vs HCAL")
        ax.legend(fontsize=8)

        # (d) Eta-detector scatter: are hits in the right eta regions?
        ax = axes[1, 1]
        jitter = 0.15
        n_det_scatter = min(3000, len(true_cal), len(gen_cal))
        ax.scatter(true_cal[:n_det_scatter, 0],
                   true_det[:n_det_scatter] + np.random.uniform(-jitter, jitter, n_det_scatter),
                   s=1, alpha=0.3, label="True")
        ax.scatter(gen_cal[:n_det_scatter, 0],
                   gen_det[:n_det_scatter] + np.random.uniform(-jitter, jitter, n_det_scatter),
                   s=1, alpha=0.3, label="Generated")
        ax.set_xlabel("η")
        ax.set_ylabel("Detector code")
        ax.set_yticks(codes)
        ax.set_yticklabels([det_names[c] for c in codes])
        ax.set_xlim(-4, 4)
        ax.set_title("Detector assignment vs η")
        ax.legend()

        plt.suptitle("Calorimeter detector breakdown", fontsize=14)
        plt.tight_layout()
        plt.savefig(eval_dir / "calo_detector_breakdown.png", dpi=150, bbox_inches="tight")
        plt.close()

    # ── Plot 6: Example particles ───────────────────────────────────────────

    charged_mask = np.isin(particle_pdg_classes, [0, 1, 3, 4, 7, 8, 11, 12])
    high_pt_mask = particle_log_pt > 0  # pT > 1 GeV
    interesting = np.where(charged_mask & high_pt_mask)[0]

    if len(interesting) > 0:
        n_show = min(6, len(interesting))
        show_idx = interesting[:n_show]

        fig, axes = plt.subplots(n_show, 2, figsize=(14, 4 * n_show))
        if n_show == 1:
            axes = axes[np.newaxis, :]

        for row, idx in enumerate(show_idx):
            pf = dataset[idx]
            pdg_cls = int(pf["particle_features"][3].item())
            pt = np.exp(pf["particle_features"][0].item())

            # True tracker hits: (layer_class, r_resid, phi_resid, z_resid, time_resid) per-layer-standardized
            nt = pf["n_tracker"]
            if nt > 0:
                trk_lc = pf["tracker_hits"][:nt, 0].numpy()
                trk_resid = pf["tracker_hits"][:nt, 1:].numpy()
                trk_phys = denorm_tracker(trk_resid, trk_lc)
                axes[row, 0].scatter(trk_phys[:, 2], trk_phys[:, 0], s=20, c="blue", label="True")

            # Generate
            pf_tensor = pf["particle_features"].unsqueeze(0).to(device)
            pa_tensor = pf["particle_aux"].unsqueeze(0).to(device) if "particle_aux" in pf else None
            gen = model.generate(pf_tensor, particle_aux=pa_tensor, n_steps=args.n_steps)
            gnt = gen["n_tracker"][0].item()
            if gnt > 0:
                # Generated hits already in physical units
                gtrk_phys = gen["tracker_hits"][0, :gnt].cpu().numpy()
                axes[row, 0].scatter(gtrk_phys[:, 2], gtrk_phys[:, 0], s=20, c="red", marker="x", label="Generated")

            axes[row, 0].set_xlabel("z [mm]")
            axes[row, 0].set_ylabel("r [mm]")
            axes[row, 0].set_title(f"{CLASS_TO_NAME.get(pdg_cls, '?')}, pT={pt:.2f} GeV, n_trk: true={nt} gen={gnt}")
            axes[row, 0].legend()

            # Calo
            nc = pf["n_calo"]
            if nc > 0:
                cal_norm = pf["calo_hits"][:nc].numpy()
                cal_phys = denorm_calo(cal_norm)
                axes[row, 1].scatter(cal_phys[:, 0], cal_phys[:, 1], s=20, c="blue", label="True")

            gnc = gen["n_calo"][0].item()
            if gnc > 0:
                gcal_norm = gen["calo_hits"][0, :gnc].cpu().numpy()
                gcal_phys = denorm_calo(gcal_norm)
                axes[row, 1].scatter(gcal_phys[:, 0], gcal_phys[:, 1], s=20, c="red", marker="x", label="Generated")

            axes[row, 1].set_xlabel("η")
            axes[row, 1].set_ylabel("φ")
            axes[row, 1].set_title(f"{CLASS_TO_NAME.get(pdg_cls, '?')}, pT={pt:.2f} GeV, n_cal: true={nc} gen={gnc}")
            axes[row, 1].legend()

        plt.tight_layout()
        plt.savefig(eval_dir / "example_particles.png", dpi=150, bbox_inches="tight")
        plt.close()

    # ── Summary stats ───────────────────────────────────────────────────────

    summary = {
        "n_particles_evaluated": int(n_eval),
        "tracker_count_accuracy": {
            "exact_match": float((true_n_trk == gen_n_trk).mean()),
            "within_1": float((np.abs(true_n_trk - gen_n_trk) <= 1).mean()),
            "within_3": float((np.abs(true_n_trk - gen_n_trk) <= 3).mean()),
            "mean_true": float(true_n_trk.mean()),
            "mean_gen": float(gen_n_trk.mean()),
        },
        "calo_count_accuracy": {
            "exact_match": float((true_n_cal == gen_n_cal).mean()),
            "within_1": float((np.abs(true_n_cal - gen_n_cal) <= 1).mean()),
            "within_3": float((np.abs(true_n_cal - gen_n_cal) <= 3).mean()),
            "mean_true": float(true_n_cal.mean()),
            "mean_gen": float(gen_n_cal.mean()),
        },
    }

    # Add tracker spatial accuracy if we have features
    if true_trk_features and gen_trk_features:
        true_trk_all = np.concatenate(true_trk_features)
        gen_trk_all = np.concatenate(gen_trk_features)
        n_common = min(len(true_trk_all), len(gen_trk_all))
        if n_common > 0:
            summary["tracker_spatial"] = {
                "n_true_hits": int(len(true_trk_all)),
                "n_gen_hits": int(len(gen_trk_all)),
                "true_r_mean": float(true_trk_all[:, 0].mean()),
                "gen_r_mean": float(gen_trk_all[:, 0].mean()),
                "true_z_mean": float(true_trk_all[:, 2].mean()),
                "gen_z_mean": float(gen_trk_all[:, 2].mean()),
            }

    # Add calo detector breakdown if we have features
    if true_cal_features and gen_cal_features:
        true_cal_all = np.concatenate(true_cal_features)
        gen_cal_all = np.concatenate(gen_cal_features)
        true_d = true_cal_all[:, 4].round().astype(int)
        gen_d = gen_cal_all[:, 4].round().astype(int)
        summary["calo_detector_fractions"] = {
            f"det_{c}": {
                "true_pct": float((true_d == c).sum() / len(true_d) * 100),
                "gen_pct": float((gen_d == c).sum() / len(gen_d) * 100),
            }
            for c in range(9, 15)
        }

    with open(eval_dir / "eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print("Evaluation Summary")
    print(f"{'='*60}")
    print(f"Particles evaluated: {n_eval}")
    print(f"\nTracker hit counts:")
    print(f"  Exact match:  {summary['tracker_count_accuracy']['exact_match']:.1%}")
    print(f"  Within ±1:    {summary['tracker_count_accuracy']['within_1']:.1%}")
    print(f"  Within ±3:    {summary['tracker_count_accuracy']['within_3']:.1%}")
    print(f"  Mean true:    {summary['tracker_count_accuracy']['mean_true']:.2f}")
    print(f"  Mean gen:     {summary['tracker_count_accuracy']['mean_gen']:.2f}")
    print(f"\nCalo hit counts:")
    print(f"  Exact match:  {summary['calo_count_accuracy']['exact_match']:.1%}")
    print(f"  Within ±1:    {summary['calo_count_accuracy']['within_1']:.1%}")
    print(f"  Within ±3:    {summary['calo_count_accuracy']['within_3']:.1%}")
    print(f"  Mean true:    {summary['calo_count_accuracy']['mean_true']:.2f}")
    print(f"  Mean gen:     {summary['calo_count_accuracy']['mean_gen']:.2f}")
    if "tracker_spatial" in summary:
        s = summary["tracker_spatial"]
        print(f"\nTracker spatial:")
        print(f"  True hits: {s['n_true_hits']}, Gen hits: {s['n_gen_hits']}")
        print(f"  Mean r: true={s['true_r_mean']:.1f} mm, gen={s['gen_r_mean']:.1f} mm")
        print(f"  Mean z: true={s['true_z_mean']:.1f} mm, gen={s['gen_z_mean']:.1f} mm")
    print(f"\nPlots saved to {eval_dir}/")


if __name__ == "__main__":
    main()
