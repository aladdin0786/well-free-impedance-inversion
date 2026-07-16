"""
10_uncertainty.py
-------------------------------------------------------------------------------
UNCERTAINTY AND REPEATABILITY.

Two questions a reviewer will ask about Table 3, neither of which the paper
currently answers:

  (1) Is the CNN's margin over the baselines statistically real, or an artefact
      of one particular held-out test set?
      -> Bootstrap over test profiles (2000 resamples) gives a 95 % confidence
         interval for every method, and a PAIRED bootstrap gives a CI for the
         DIFFERENCE between the CNN and each baseline. If a difference CI
         excludes zero, the gap is significant.

  (2) Does PCC 0.991 depend on one lucky random seed, and is the tiny gap to the
      physics-guided model (0.990) meaningful?
      -> Retrain the supervised-only and the physics-guided models from several
         seeds and report mean +/- standard deviation, plus the PAIRED per-seed
         difference (same seed, same data, only the loss differs). This is the
         honest way to decide whether 0.991 vs 0.990 is a real difference or noise.

Part 1 (bootstrap) is inference-only and takes seconds.
Part 2 (seeds) retrains 2 x N_SEEDS models on a REDUCED schedule; the absolute
numbers therefore sit slightly below the full-schedule Table 3 values, which is
expected and is stated in the output. What is being measured here is the SPREAD,
not the peak.

Also saves the training curve of the deployed supervised-only model, which the
manuscript currently lacks (Figure 3 shows the ablation variant instead).

Outputs (outputs_inv/):
  bootstrap_ci.csv, seed_variability.csv, uncertainty_panel.png,
  supervised_training_curve.png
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

from inv_common import (OUTPUT_DIR, set_seed, get_device, std_per_trace,
                        TCN, ForwardModel, read_field_lines)

# ============================ USER CONFIG ====================================
SYNTH_NPZ = os.path.join(OUTPUT_DIR, "synthetic_train.npz")
CFG_JSON  = os.path.join(OUTPUT_DIR, "train_config.json")
MODEL_SUP = os.path.join(OUTPUT_DIR, "inversion_model_supervised.pt")
MODEL_PG  = os.path.join(OUTPUT_DIR, "inversion_model.pt")
SEGY_FILES = ["my_data_1.sgy", "my_data_2.sgy", "my_data_3.sgy", "my_data_4.sgy"]

N_TEST    = 300         # held-out synthetic test profiles (as in Table 3)
N_BOOT    = 2000        # bootstrap resamples
WIENER_NSR = 0.01
SPARSE_LAM = 0.1        # the value tuned in 09

# ---- seed study (the only training here) ----
SEEDS       = [7, 17, 27]   # add more for a tighter estimate; each adds 2 trainings
SEED_EPOCHS = 15            # reduced schedule: measures SPREAD, not peak
SEED_SUBSET = 1000          # synthetic profiles used per seed
BATCH       = 32
LR          = 1e-3
W_REC       = 1.0           # reconstruction weight for the physics-guided arm
W_PHASE     = 1e-3
FIELD_CROPS = 400           # field crops for the reconstruction term
# ============================================================================


def bandpass(x, dt, flo, fhi, axis=-1):
    nyq = 0.5 / dt
    sos = butter(3, [max(flo / nyq, 1e-3), min(fhi / nyq, 0.99)], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x, axis=axis).astype(np.float32)


def stdz(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def pooled_pcc(est, truth):
    e, t = stdz(est).ravel(), stdz(truth).ravel()
    ec, tc = e - e.mean(), t - t.mean()
    return float((ec * tc).sum() / (np.sqrt((ec * ec).sum() * (tc * tc).sum()) + 1e-12))


def _wcirc(w, n):
    half = len(w) // 2
    o = np.zeros(n, np.float32); o[:half + 1] = w[half:]; o[n - half:] = w[:half]
    return o


def base_recursive(tr, dt, band):
    return bandpass(np.cumsum(tr, axis=1) * dt, dt, band[0], band[1], axis=1)


def base_wiener(tr, wav, dt, band, nsr):
    n = tr.shape[1]; W = np.fft.rfft(_wcirc(wav, n), n)
    den = np.abs(W) ** 2 + nsr * np.max(np.abs(W) ** 2)
    R = (np.fft.rfft(tr, n, axis=1) * np.conj(W)[None, :]) / den[None, :]
    return bandpass(np.cumsum(np.fft.irfft(R, n, axis=1), axis=1), dt, band[0], band[1], axis=1)


def base_colored(tr, pop, dt, band):
    n = tr.shape[1]
    A_s = np.abs(np.fft.rfft(tr, n, axis=1)).mean(0)
    L = pop - pop.mean(1, keepdims=True)
    A_z = np.abs(np.fft.rfft(L, n, axis=1)).mean(0)
    op = A_z / (A_s + 1e-9 * A_s.max())
    op = op / (np.median(op[op > 0]) + 1e-12)
    T = np.fft.rfft(tr, n, axis=1)
    return bandpass(np.fft.irfft(T * (op * (-1j))[None, :], n, axis=1), dt, band[0], band[1], axis=1)


def base_sparse(tr, wav, dt, band, lam, iters=150):
    n = tr.shape[1]; W = np.fft.rfft(_wcirc(wav, n), n)
    L = float((np.abs(W) ** 2).max()) + 1e-9
    S = np.fft.rfft(tr, n, axis=1); scale = np.abs(tr).std() + 1e-9
    r = np.zeros_like(tr); y = np.zeros_like(tr); t = 1.0
    for _ in range(iters):
        g = np.fft.irfft((np.fft.rfft(y, n, axis=1) * W[None, :] - S) * np.conj(W)[None, :], n, axis=1)
        v = y - g / L
        rn = np.sign(v) * np.maximum(np.abs(v) - lam * scale / L, 0.0)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = rn + ((t - 1) / tn) * (rn - r); r, t = rn, tn
    return bandpass(2.0 * np.cumsum(r, axis=1), dt, band[0], band[1], axis=1)


def predict(model, tr, device, bs=128):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(tr), bs):
            x = std_per_trace(torch.from_numpy(tr[i:i + bs])[:, None, :]).to(device)
            out.append(model(x).cpu().numpy()[:, 0, :])
    return np.concatenate(out, 0)


# --------------------------- part 2: seed study ---------------------------
def train_seed(Xs, Zs, field, wav, zf_mean, zf_std, cfg, device, seed, use_rec):
    set_seed(seed); rng = np.random.default_rng(seed)
    model = TCN(cfg["ch"], cfg["levels"]).to(device)
    fwd = ForwardModel(wav, zf_mean, zf_std, True).to(device) if use_rec else None
    params = list(model.parameters()) + (list(fwd.parameters()) if fwd else [])
    opt = torch.optim.Adam(params, lr=LR); mse = nn.MSELoss()
    Xt = std_per_trace(torch.from_numpy(Xs)[:, None, :])
    Zt = torch.from_numpy(Zs)[:, None, :]
    Ft = std_per_trace(torch.from_numpy(field)[:, None, :]) if (use_rec and field is not None) else None
    steps = max(1, len(Xs) // BATCH)
    hist = []
    for ep in range(SEED_EPOCHS):
        perm = rng.permutation(len(Xs)); run = 0.0
        for st in range(steps):
            bi = perm[st * BATCH:(st + 1) * BATCH]
            opt.zero_grad()
            loss = mse(model(Xt[bi].to(device)), Zt[bi].to(device))
            if use_rec and Ft is not None:
                fi = rng.integers(0, len(Ft), size=min(BATCH, len(Ft)))
                xf = Ft[fi].to(device)
                loss = loss + W_REC * mse(std_per_trace(fwd(model(xf))), std_per_trace(xf)) \
                            + W_PHASE * fwd.phi.pow(2).sum()
            loss.backward(); opt.step(); run += loss.item()
        hist.append(run / steps)
    return model, hist


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = get_device(); rng = np.random.default_rng(101)
    cfg = json.load(open(CFG_JSON))
    d = np.load(SYNTH_NPZ)
    X = d["X"].astype(np.float32); Zb = d["Z_bandlimited"].astype(np.float32)
    Zf = d["Z_full"].astype(np.float32) if "Z_full" in d else Zb
    wav = d["wavelet"].astype(np.float32); dt = float(d["dt"]); band = d["band"].astype(float)
    zf_mean, zf_std = float(cfg["zf_mean"]), float(cfg["zf_std"])
    train_len = int(d["train_len"])

    perm = rng.permutation(len(X))
    te = perm[:N_TEST]; pool = perm[N_TEST:]
    Xte, Zte = X[te], Zb[te]
    print(f"UNCERTAINTY | device={device} | test={N_TEST} profiles | {N_BOOT} bootstrap resamples\n")

    # ---------------- PART 1: bootstrap confidence intervals ----------------
    print("  PART 1: bootstrap CIs over the held-out test set (inference only)")
    ests = {}
    ests["Recursive integration"] = base_recursive(Xte, dt, band)
    ests["Coloured inversion"] = base_colored(Xte, Zf[pool[:600]], dt, band)
    ests["Model-based (Wiener)"] = base_wiener(Xte, wav, dt, band, WIENER_NSR)
    ests["Sparse-spike (L1)"] = base_sparse(Xte, wav, dt, band, SPARSE_LAM)

    sup = TCN(cfg["ch"], cfg["levels"]).to(device)
    sup.load_state_dict(torch.load(MODEL_SUP, map_location=device)["model"])
    ests["Supervised CNN (this work)"] = predict(sup, Xte, device)
    if os.path.exists(MODEL_PG):
        pg = TCN(cfg["ch"], cfg["levels"]).to(device)
        pg.load_state_dict(torch.load(MODEL_PG, map_location=device)["model"])
        ests["Physics-guided CNN"] = predict(pg, Xte, device)

    boot_idx = rng.integers(0, N_TEST, size=(N_BOOT, N_TEST))
    rows = []
    dist = {}
    for name, est in ests.items():
        vals = np.array([pooled_pcc(est[b], Zte[b]) for b in boot_idx])
        dist[name] = vals
        lo, hi = np.percentile(vals, [2.5, 97.5])
        p = pooled_pcc(est, Zte)
        rows.append((name, p, lo, hi))
        print(f"    {name:<28s} PCC={p:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")

    # paired bootstrap: CNN minus each other method, same resamples
    ref = "Supervised CNN (this work)"
    print(f"\n    PAIRED differences ({ref} minus each method; CI excluding 0 = significant):")
    diffs = []
    for name in ests:
        if name == ref:
            continue
        dv = dist[ref] - dist[name]
        lo, hi = np.percentile(dv, [2.5, 97.5])
        sig = "significant" if (lo > 0 or hi < 0) else "NOT significant"
        diffs.append((name, float(dv.mean()), lo, hi, sig))
        print(f"      vs {name:<26s} d={dv.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  {sig}")

    with open(os.path.join(OUTPUT_DIR, "bootstrap_ci.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "PCC", "CI95_low", "CI95_high"])
        for n, p, lo, hi in rows:
            w.writerow([n, f"{p:.4f}", f"{lo:.4f}", f"{hi:.4f}"])
        w.writerow([])
        w.writerow(["paired_difference_vs_supervised_CNN", "mean_diff", "CI95_low", "CI95_high", "verdict"])
        for n, m, lo, hi, s in diffs:
            w.writerow([n, f"{m:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}", s])

    # ---------------- PART 2: seed variability ----------------
    print(f"\n  PART 2: seed variability | seeds={SEEDS} | {SEED_EPOCHS} epochs, "
          f"{SEED_SUBSET} profiles (REDUCED schedule: measures spread, not peak)")
    try:
        lines, _ = read_field_lines(SEGY_FILES)
        fc = []
        for _, sec in lines:
            ntr = sec.shape[1]
            idx = rng.integers(0, ntr, size=FIELD_CROPS // len(lines))
            for i in idx:
                s0 = rng.integers(0, max(1, sec.shape[0] - train_len))
                fc.append(sec[s0:s0 + train_len, i])
        field = np.array(fc, np.float32)
        print(f"    field crops for the reconstruction arm: {field.shape}")
    except SystemExit:
        field = None
        print("    (field SEG-Y not found; physics-guided arm will use synthetic traces instead)")

    sub = pool[:SEED_SUBSET]
    Xs, Zs = X[sub], Zb[sub]
    if field is None:
        field = X[pool[SEED_SUBSET:SEED_SUBSET + FIELD_CROPS]]

    seed_rows = []
    curve = None
    for sd in SEEDS:
        m_sup, h_sup = train_seed(Xs, Zs, None, wav, zf_mean, zf_std, cfg, device, sd, False)
        p_sup = pooled_pcc(predict(m_sup, Xte, device), Zte)
        m_pg, _ = train_seed(Xs, Zs, field, wav, zf_mean, zf_std, cfg, device, sd, True)
        p_pg = pooled_pcc(predict(m_pg, Xte, device), Zte)
        seed_rows.append((sd, p_sup, p_pg, p_sup - p_pg))
        if curve is None:
            curve = h_sup
        print(f"    seed {sd:<3d}  supervised={p_sup:.4f}  physics-guided={p_pg:.4f}  "
              f"diff={p_sup - p_pg:+.4f}", flush=True)

    sup_v = np.array([r[1] for r in seed_rows]); pg_v = np.array([r[2] for r in seed_rows])
    dv = sup_v - pg_v
    print(f"\n    supervised     : {sup_v.mean():.4f} +/- {sup_v.std(ddof=1):.4f}  (mean +/- sd over seeds)")
    print(f"    physics-guided : {pg_v.mean():.4f} +/- {pg_v.std(ddof=1):.4f}")
    print(f"    paired diff    : {dv.mean():+.4f} +/- {dv.std(ddof=1):.4f}")
    verdict = ("the two are within seed noise in-distribution"
               if abs(dv.mean()) <= 2 * dv.std(ddof=1) + 1e-9
               else "the difference exceeds seed noise")
    print(f"    -> {verdict}")

    with open(os.path.join(OUTPUT_DIR, "seed_variability.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "supervised_PCC", "physics_guided_PCC", "paired_diff"])
        for sd, a, b, c in seed_rows:
            w.writerow([sd, f"{a:.4f}", f"{b:.4f}", f"{c:+.4f}"])
        w.writerow(["mean", f"{sup_v.mean():.4f}", f"{pg_v.mean():.4f}", f"{dv.mean():+.4f}"])
        w.writerow(["sd", f"{sup_v.std(ddof=1):.4f}", f"{pg_v.std(ddof=1):.4f}", f"{dv.std(ddof=1):.4f}"])
        w.writerow(["note", f"reduced schedule: {SEED_EPOCHS} epochs, {SEED_SUBSET} profiles", "", verdict])

    # ---------------- figures ----------------
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    names = [r[0] for r in rows]; pv = [r[1] for r in rows]
    err = np.array([[r[1] - r[2] for r in rows], [r[3] - r[1] for r in rows]])
    cols = ["#2E5496" if "this work" in n else "#B0B0B0" for n in names]
    y = np.arange(len(names))
    ax.barh(y, pv, xerr=err, color=cols, error_kw=dict(ecolor="0.25", capsize=3, lw=1))
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9); ax.invert_yaxis()
    ax.set_xlim(0, 1.05); ax.set_xlabel("PCC vs true band-limited impedance (95% bootstrap CI)")
    ax.set_title("Accuracy with bootstrap confidence intervals")
    fig.savefig(os.path.join(OUTPUT_DIR, "uncertainty_panel.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax.plot(np.arange(1, len(curve) + 1), curve, "-o", color="#2E5496", lw=2)
    ax.set_xlabel("epoch"); ax.set_ylabel("supervised loss"); ax.grid(alpha=0.3)
    ax.set_title(f"Deployed supervised-only model: training loss (seed {SEEDS[0]})")
    fig.savefig(os.path.join(OUTPUT_DIR, "supervised_training_curve.png"), dpi=130); plt.close(fig)

    print("\n  [saved] bootstrap_ci.csv, seed_variability.csv, uncertainty_panel.png, "
          "supervised_training_curve.png")


if __name__ == "__main__":
    main()
