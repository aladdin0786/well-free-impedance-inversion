"""
09_extra_baselines.py
-------------------------------------------------------------------------------
STRONGER BASELINES on the same held-out synthetic test set (true labels known).

The original benchmark (04) compared only against recursive and Wiener inversion.
Reviewers can reasonably ask for tougher, and for learning-based, competitors.
This script adds four, all well-free (no wells, no low-frequency model):

  CLASSICAL
   * Coloured inversion (Lancaster & Whitcombe, 2000). The operator maps the mean
     seismic amplitude spectrum onto the mean impedance amplitude spectrum, with a
     -90 deg phase. Normally the impedance spectrum comes from WELL LOGS; here it is
     taken from the synthetic population, i.e. the baseline is given exactly the same
     prior information the CNN is trained on - a deliberately fair, strong baseline.
   * Sparse-spike inversion (L1 / FISTA). Sparse reflectivity is estimated by
     minimizing ||Wr - s||^2 + lam*||r||_1, then integrated. The sparsity weight is
     tuned on a validation split to MAXIMIZE the baseline's own score (tuned in its
     favour, not ours).

  LEARNING-BASED
   * Physics-only CNN (self-supervised): the same network trained with the
     reconstruction loss ALONE - no impedance labels at all. This isolates the
     question "can physics replace labels?".
   * Physics-guided CNN (semi-supervised): the reconstruction-augmented model
     (inversion_model.pt), i.e. supervised + reconstruction, as in Alfarraj &
     AlRegib style training but without wells.

  OURS
   * Supervised CNN (deployed, inversion_model_supervised.pt).

All are scored against the SAME true band-limited impedance, per-trace standardized.

Outputs (outputs_inv/): benchmark_extended.csv, benchmark_extended.png
-------------------------------------------------------------------------------
"""
import os, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
import torch
import torch.nn as nn

from inv_common import OUTPUT_DIR, set_seed, get_device, std_per_trace, TCN, ForwardModel

# ============================ USER CONFIG ====================================
SYNTH_NPZ   = os.path.join(OUTPUT_DIR, "synthetic_train.npz")
CFG_JSON    = os.path.join(OUTPUT_DIR, "train_config.json")
MODEL_SUP   = os.path.join(OUTPUT_DIR, "inversion_model_supervised.pt")  # deployed (ours)
MODEL_PG    = os.path.join(OUTPUT_DIR, "inversion_model.pt")             # physics-guided (recon-augmented)

N_TEST      = 300          # held-out synthetic test profiles
WIENER_NSR  = 0.01
LAMBDAS     = [0.003, 0.01, 0.03, 0.1]   # sparse-spike sparsity weights to try
FISTA_ITERS = 150

# physics-only (self-supervised) training - the only training in this script
PO_EPOCHS   = 15
PO_SUBSET   = 600
PO_BATCH    = 32
PO_LR       = 1e-3
SEED        = 31
# ============================================================================


def bandpass(x, dt, flo, fhi, axis=-1):
    nyq = 0.5 / dt
    sos = butter(3, [max(flo / nyq, 1e-3), min(fhi / nyq, 0.99)], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x, axis=axis).astype(np.float32)


def stdz(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def metrics(est, truth):
    e, t = stdz(est).ravel(), stdz(truth).ravel()
    ec, tc = e - e.mean(), t - t.mean()
    p = float((ec * tc).sum() / (np.sqrt((ec * ec).sum() * (tc * tc).sum()) + 1e-12))
    r2 = 1.0 - np.sum((e - t) ** 2) / (np.sum((t - t.mean()) ** 2) + 1e-12)
    return p, float(r2), float(np.mean((e - t) ** 2))


# ---------------- classical baselines ----------------
def base_recursive(tr, dt, band):
    return bandpass(np.cumsum(tr, axis=1) * dt, dt, band[0], band[1], axis=1)


def _wavelet_circ(wav, n):
    half = len(wav) // 2
    w = np.zeros(n, np.float32)
    w[:half + 1] = wav[half:]
    w[n - half:] = wav[:half]
    return w


def base_wiener(tr, wav, dt, band, nsr):
    n = tr.shape[1]
    W = np.fft.rfft(_wavelet_circ(wav, n), n)
    denom = np.abs(W) ** 2 + nsr * np.max(np.abs(W) ** 2)
    R = (np.fft.rfft(tr, n, axis=1) * np.conj(W)[None, :]) / denom[None, :]
    return bandpass(np.cumsum(np.fft.irfft(R, n, axis=1), axis=1), dt, band[0], band[1], axis=1)


def base_colored(tr, logimp_pop, dt, band):
    """Lancaster & Whitcombe coloured inversion.
    Operator amplitude = mean |AI spectrum| / mean |seismic spectrum|, phase = -90 deg.
    The AI spectrum comes from the synthetic population (in place of well logs)."""
    n = tr.shape[1]
    A_s = np.abs(np.fft.rfft(tr, n, axis=1)).mean(0)
    L = logimp_pop - logimp_pop.mean(1, keepdims=True)
    A_z = np.abs(np.fft.rfft(L, n, axis=1)).mean(0)
    op = A_z / (A_s + 1e-9 * A_s.max())
    op = op / (np.median(op[op > 0]) + 1e-12)          # arbitrary scale; PCC is scale-free
    T = np.fft.rfft(tr, n, axis=1)
    out = np.fft.irfft(T * (op * (-1j))[None, :], n, axis=1)   # -90 deg phase rotation
    return bandpass(out, dt, band[0], band[1], axis=1)


def base_sparse_spike(tr, wav, dt, band, lam, iters=FISTA_ITERS):
    """FISTA for  min 0.5||Wr - s||^2 + lam||r||_1 ,  then integrate -> rel. impedance."""
    n = tr.shape[1]
    W = np.fft.rfft(_wavelet_circ(wav, n), n)
    L = float((np.abs(W) ** 2).max()) + 1e-9              # Lipschitz constant
    S = np.fft.rfft(tr, n, axis=1)
    scale = np.abs(tr).std() + 1e-9
    r = np.zeros_like(tr); y = np.zeros_like(tr); t = 1.0
    for _ in range(iters):
        Ry = np.fft.rfft(y, n, axis=1)
        grad = np.fft.irfft((Ry * W[None, :] - S) * np.conj(W)[None, :], n, axis=1)
        v = y - grad / L
        thr = lam * scale / L
        r_new = np.sign(v) * np.maximum(np.abs(v) - thr, 0.0)   # soft threshold
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = r_new + ((t - 1) / t_new) * (r_new - r)
        r, t = r_new, t_new
    return bandpass(2.0 * np.cumsum(r, axis=1), dt, band[0], band[1], axis=1)


# ---------------- learning baselines ----------------
def cnn_predict(model, tr, device, bs=128):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(tr), bs):
            x = std_per_trace(torch.from_numpy(tr[i:i + bs])[:, None, :]).to(device)
            out.append(model(x).cpu().numpy()[:, 0, :])
    return np.concatenate(out, 0)


def train_physics_only(Xtr, wav, zf_mean, zf_std, cfg, device):
    """Self-supervised: reconstruction loss ONLY, no impedance labels."""
    set_seed(SEED); rng = np.random.default_rng(SEED)
    model = TCN(cfg["ch"], cfg["levels"]).to(device)
    fwd = ForwardModel(wav, zf_mean, zf_std, True).to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(fwd.parameters()), lr=PO_LR)
    mse = nn.MSELoss()
    Xt = std_per_trace(torch.from_numpy(Xtr)[:, None, :])
    steps = max(1, len(Xtr) // PO_BATCH)
    for ep in range(PO_EPOCHS):
        perm = rng.permutation(len(Xtr)); run = 0.0
        for st in range(steps):
            xb = Xt[perm[st * PO_BATCH:(st + 1) * PO_BATCH]].to(device)
            opt.zero_grad()
            loss = mse(std_per_trace(fwd(model(xb))), std_per_trace(xb))
            loss.backward(); opt.step(); run += loss.item()
        if ep == 0 or (ep + 1) % 5 == 0 or ep == PO_EPOCHS - 1:
            print(f"    [physics-only] epoch {ep+1}/{PO_EPOCHS} recon-loss={run/steps:.4f}", flush=True)
    return model


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = get_device(); set_seed(SEED); rng = np.random.default_rng(SEED)
    cfg = json.load(open(CFG_JSON))
    d = np.load(SYNTH_NPZ)
    X = d["X"].astype(np.float32); Zb = d["Z_bandlimited"].astype(np.float32)
    Zf = d["Z_full"].astype(np.float32) if "Z_full" in d else Zb
    wav = d["wavelet"].astype(np.float32); dt = float(d["dt"]); band = d["band"].astype(float)
    zf_mean, zf_std = float(cfg["zf_mean"]), float(cfg["zf_std"])

    perm = rng.permutation(len(X))
    te = perm[:N_TEST]; tr_idx = perm[N_TEST:N_TEST + PO_SUBSET]; va = perm[-100:]
    Xte, Zte = X[te], Zb[te]
    print(f"EXTENDED BASELINES | device={device} | test={len(te)} held-out synthetic profiles\n")

    results = []

    # --- classical ---
    print("  classical baselines...")
    results.append(("Recursive/colored (simple)", *metrics(base_recursive(Xte, dt, band), Zte)))
    results.append(("Model-based (Wiener)", *metrics(base_wiener(Xte, wav, dt, band, WIENER_NSR), Zte)))
    results.append(("Coloured inversion (L&W)", *metrics(base_colored(Xte, Zf[tr_idx], dt, band), Zte)))

    best = (-1, None, None)
    for lam in LAMBDAS:
        est_v = base_sparse_spike(X[va], wav, dt, band, lam)
        p = metrics(est_v, Zb[va])[0]
        print(f"    sparse-spike lam={lam:<6g} val PCC={p:.3f}")
        if p > best[0]:
            best = (p, lam, None)
    lam = best[1]
    print(f"    -> sparse-spike tuned lam={lam} (chosen to favour the baseline)")
    results.append((f"Sparse-spike (L1, lam={lam:g})", *metrics(base_sparse_spike(Xte, wav, dt, band, lam), Zte)))

    # --- learning-based ---
    print("\n  physics-only CNN (self-supervised, NO labels)...")
    po = train_physics_only(X[tr_idx], wav, zf_mean, zf_std, cfg, device)
    results.append(("Physics-only CNN (no labels)", *metrics(cnn_predict(po, Xte, device), Zte)))

    if os.path.exists(MODEL_PG):
        pg = TCN(cfg["ch"], cfg["levels"]).to(device)
        pg.load_state_dict(torch.load(MODEL_PG, map_location=device)["model"])
        results.append(("Physics-guided CNN (sup+recon)", *metrics(cnn_predict(pg, Xte, device), Zte)))
    else:
        print("  (inversion_model.pt not found; skipping physics-guided CNN)")

    sup = TCN(cfg["ch"], cfg["levels"]).to(device)
    sup.load_state_dict(torch.load(MODEL_SUP, map_location=device)["model"])
    results.append(("Supervised CNN (this work)", *metrics(cnn_predict(sup, Xte, device), Zte)))

    print("\n  RESULTS (vs true band-limited impedance, held-out synthetic):")
    for name, p, r2, mse_ in results:
        print(f"    {name:<32s} PCC={p:.3f}  R2={r2:.3f}  MSE={mse_:.3f}")

    with open(os.path.join(OUTPUT_DIR, "benchmark_extended.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["method", "PCC", "R2", "MSE"])
        for name, p, r2, m_ in results:
            w.writerow([name, f"{p:.4f}", f"{r2:.4f}", f"{m_:.4f}"])

    names = [r[0] for r in results]; pccs = [r[1] for r in results]
    cols = ["#B0B0B0"] * len(names)
    cols[-1] = "#2E5496"
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    y = np.arange(len(names))
    ax.barh(y, pccs, color=cols)
    for yi, p in zip(y, pccs):
        ax.text(p + 0.005, yi, f"{p:.3f}", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9); ax.invert_yaxis()
    ax.set_xlim(0, 1.08); ax.set_xlabel("PCC vs true band-limited impedance (held-out synthetic)")
    ax.set_title("Extended well-free baselines")
    fig.savefig(os.path.join(OUTPUT_DIR, "benchmark_extended.png"), dpi=130); plt.close(fig)

    print("\n  [saved] benchmark_extended.csv, benchmark_extended.png")


if __name__ == "__main__":
    main()
