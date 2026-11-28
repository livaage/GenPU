"""HONEST tracker event gate for the v4 HELIX-anchored model. Same protocol/features as
tracker_honest_gate_module.py; the generator emits particle-frame (x,y,z) = helix_ref + deviation,
and r=hypot(x,y), z, layer are frame-invariant so the gate is unchanged. helix_ref computed per
particle from its momentum + rotated vertex (self-normalizing count head)."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from genpu.paths import GENPU_DATA  # data locations; override via env vars
from genpu.models.tracker_helix_model import TrackerHelixModel
from genpu.models.count_head import CountHead

PF_LOGPT, PF_ETA, PF_PHI, PF_PDG, PF_CHARGE, PF_MASS = range(6)
AUX_PRIMARY, AUX_PARENT, AUX_VX, AUX_VY, AUX_VZ, AUX_ENERGY = range(6)
TH_LAYER, TH_R, TH_PHI, TH_Z, TH_TIME = range(5)


def event_features(layer, r, z, n_src):
    return np.array([len(r), layer.mean() if len(r) else 0, layer.std() if len(r) else 0,
                     r.mean() if len(r) else 0, r.std() if len(r) else 0, z.std() if len(r) else 0,
                     float((layer < 12).mean()) if len(r) else 0, len(r) / max(n_src, 1)], dtype=np.float32)


def rank_auc(s, y):
    o = np.argsort(s); ra = np.empty_like(o, float); ra[o] = np.arange(1, len(s) + 1)
    p = y == 1; npo, nne = p.sum(), (~p).sum()
    return 0.5 if npo == 0 or nne == 0 else (ra[p].sum() - npo * (npo + 1) / 2) / (npo * nne)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--count_ckpt", required=True)
    ap.add_argument("--slice", required=True, help="helix slice (for cont norm)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--preproc_dir", default=f"{GENPU_DATA}/preprocessed")
    ap.add_argument("--pdg_class", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--max_hits", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--truth_count", action="store_true")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); rng = np.random.default_rng(0)

    dsl = np.load(args.slice); norm = {"cont_mean": dsl["cont_mean"], "cont_std": dsl["cont_std"]}
    model = TrackerHelixModel(norm, max_hits=args.max_hits).to(dev)
    model.load_state_dict(torch.load(args.ckpt, map_location=dev)["model"]); model.eval()
    ch = CountHead(use_d0=True).to(dev)
    ch.load_state_dict(torch.load(args.count_ckpt, map_location=dev)["model"]); ch.eval()

    d = np.load(Path(args.preproc_dir) / f"shard_{args.shard:04d}_stage2.npz")
    pf, aux, th, off, eid = (d["particle_features"], d["particle_aux"], d["tracker_hits_flat"],
                             d["tracker_offsets"], d["event_ids"])
    ntrk = np.diff(off)
    sel = np.where(np.isin(pf[:, PF_PDG], args.pdg_class) & (ntrk >= 1))[0]
    vr = np.hypot(aux[sel, AUX_VX], aux[sel, AUX_VY]); logE = np.log(np.clip(aux[sel, AUX_ENERGY], 1e-6, None))
    cont = np.stack([pf[sel, PF_LOGPT], pf[sel, PF_ETA], logE, pf[sel, PF_CHARGE],
                     pf[sel, PF_MASS], vr, aux[sel, AUX_VZ]], 1).astype(np.float32)
    phi = pf[sel, PF_PHI]
    vxr = (aux[sel, AUX_VX] * np.cos(phi) + aux[sel, AUX_VY] * np.sin(phi)).astype(np.float32)
    vyr = (-aux[sel, AUX_VX] * np.sin(phi) + aux[sel, AUX_VY] * np.cos(phi)).astype(np.float32)
    d0 = (aux[sel, AUX_VX] * np.sin(phi) - aux[sel, AUX_VY] * np.cos(phi)).astype(np.float32)
    pdg = pf[sel, PF_PDG].astype(np.int64); n_true = np.clip(ntrk[sel], 1, args.max_hits).astype(np.int64)

    contS = torch.as_tensor((cont - norm["cont_mean"]) / norm["cont_std"], device=dev)
    contP = torch.as_tensor(cont, dtype=torch.float32, device=dev)
    pdgT = torch.as_tensor(pdg, device=dev); d0T = torch.as_tensor(d0, device=dev)
    href_all = TrackerHelixModel.helix_ref(cont, vxr, vyr).astype(np.float32)      # (S,48,3)
    with torch.no_grad():
        n_gen = (torch.as_tensor(n_true, device=dev) if args.truth_count
                 else ch.sample_raw(contP, pdgT, d0T).clamp(1, args.max_hits))
    n_gen_np = n_gen.cpu().numpy()

    gl, gr, gz, gs = [], [], [], []
    for s in range(0, len(sel), args.batch):
        e = min(s + args.batch, len(sel))
        with torch.no_grad():
            ce = model.cond_embed(contS[s:e], pdgT[s:e])
            hr = torch.as_tensor(href_all[s:e], device=dev)
            hits, layers = model.tracker.generate(ce, n_gen[s:e], hr)   # hits (B,N,4) [x,y,z,time]
        hits = hits.cpu().numpy(); layers = layers.cpu().numpy()
        r = np.hypot(hits[:, :, 0], hits[:, :, 1]); z = hits[:, :, 2]
        for j in range(e - s):
            k = int(n_gen_np[s + j])
            gl.append(layers[j, :k]); gr.append(r[j, :k]); gz.append(z[j, :k]); gs.append(np.full(k, s + j))
    gl = np.concatenate(gl); gr = np.concatenate(gr); gz = np.concatenate(gz); gs = np.concatenate(gs)

    ev_of = eid[sel]; uev = np.unique(ev_of); Xr, Xg = [], []
    for ev in uev:
        pm = np.where(ev_of == ev)[0]; n_src = len(pm)
        rl, rr, rz = [], [], []
        for i in pm:
            a, b = off[sel[i]], off[sel[i] + 1]
            rl.append(th[a:b, TH_LAYER]); rr.append(th[a:b, TH_R]); rz.append(th[a:b, TH_Z])
        Xr.append(event_features(np.concatenate(rl), np.concatenate(rr), np.concatenate(rz), n_src))
        gmask = np.isin(gs, pm)
        Xg.append(event_features(gl[gmask], gr[gmask], gz[gmask], n_src))
    Xr, Xg = np.array(Xr), np.array(Xg)
    X = np.concatenate([Xr, Xg]); y = np.concatenate([np.zeros(len(Xr)), np.ones(len(Xg))])
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)
    perm = rng.permutation(len(X)); ntr = len(X) // 2; tr, te = perm[:ntr], perm[ntr:]
    Xt = torch.as_tensor(Xs, dtype=torch.float32, device=dev); yt = torch.as_tensor(y, dtype=torch.float32, device=dev)
    clf = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1)).to(dev)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3); tri = torch.as_tensor(tr, device=dev)
    for _ in range(800):
        opt.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(clf(Xt[tri]).squeeze(-1), yt[tri]); l.backward(); opt.step()
    with torch.no_grad():
        auc = rank_auc(clf(Xt[torch.as_tensor(te, device=dev)]).squeeze(-1).cpu().numpy(), y[te])
    names = ["n_hits", "layer_mean", "layer_std", "r_mean", "r_std", "z_std", "frac_inner", "hits_per_pion"]
    print("=" * 62); print(f"v4 HELIX TRACKER {'TRUTH' if args.truth_count else 'HONEST'}  pdg={args.pdg_class}"); print("=" * 62)
    print(f"count: real median={np.median(n_true):.0f}  gen median={np.median(n_gen_np):.0f}")
    print(f"events: {len(uev)}   test AUC = {auc:.4f}")
    for j, nm in enumerate(names):
        print(f"  {nm:14s} real {Xr[:,j].mean():10.3f}  gen {Xg[:,j].mean():10.3f}  |d|/s {abs(Xr[:,j].mean()-Xg[:,j].mean())/(X[:,j].std()+1e-9):.2f}")


if __name__ == "__main__":
    main()
