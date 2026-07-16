"""
04_benchmark_synthetic.py
-------------------------------------------------------------------------------
STAGE 3b: quantitative benchmark on HELD-OUT SYNTHETIC data, where true impedance
exists. This is the paper's main quantitative result (the field has no labels).

Compares the trained CNN against classical band-limited inversion baselines:
  * recursive / colored-style: integrate the trace, band-pass to the seismic band;
  * model-based (Wiener): deconvolve the wavelet, integrate, band-pass.

Three results:
  (1) accuracy vs true band-limited impedance (PCC / R2 / MSE) -> CNN should win;
  (2) noise robustness: accuracy vs SNR for every method;
  (3) low-frequency null space: the CNN matches true BAND-LIMITED impedance but not
      true FULL impedance -> the honest "what no-LFM costs you" figure.

All estimates are relative/band-limited, so every method and the truth are
per-trace standardized before scoring (a fair, scale-free comparison).
-------------------------------------------------------------------------------
"""
import os, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
import torch

from inv_common import OUTPUT_DIR, get_device, std_per_trace, TCN, load_synth

# ============================ USER CONFIG ====================================
SYNTH_NPZ = os.path.join(OUTPUT_DIR, "synthetic_train.npz")
MODEL_PT  = os.path.join(OUTPUT_DIR, "inversion_model_supervised.pt")
MODEL_FALLBACK = os.path.join(OUTPUT_DIR, "inversion_model.pt")
CFG_JSON  = os.path.join(OUTPUT_DIR, "train_config.json")
VAL_FRAC  = 0.15
SEED      = 7
SNR_LIST  = [40, 20, 10, 5, 0]      # dB; 40 ~ clean
WIENER_NSR = 0.02
# ============================================================================


def bandpass(x, dt, flo, fhi, axis=-1):
    nyq = 0.5/dt; lo = max(flo/nyq, 1e-3); hi = min(fhi/nyq, 0.99)
    sos = butter(3, [lo, hi], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x, axis=axis).astype(np.float32)


def base_recursive(traces, dt, band):
    """Integrate trace -> band-limited relative impedance."""
    integ = np.cumsum(traces, axis=1) * dt
    return bandpass(integ, dt, band[0], band[1], axis=1)


def base_wiener(traces, wavelet, dt, band, nsr):
    """Wiener-deconvolve the wavelet, integrate -> band-limited impedance."""
    n = traces.shape[1]
    # center the zero-phase wavelet at index 0 (circular) so the deconvolution
    # does not introduce a half-length time shift
    half = len(wavelet) // 2
    w_full = np.zeros(n, np.float32)
    w_full[:half + 1] = wavelet[half:]
    w_full[n - half:] = wavelet[:half]
    W = np.fft.rfft(w_full, n)
    denom = np.abs(W)**2 + nsr * np.max(np.abs(W)**2)
    T = np.fft.rfft(traces, n, axis=1)
    R = (T * np.conj(W)[None, :]) / denom[None, :]
    refl = np.fft.irfft(R, n, axis=1)
    integ = np.cumsum(refl, axis=1)
    return bandpass(integ, dt, band[0], band[1], axis=1)


def stdz(x):
    m = x.mean(1, keepdims=True); s = x.std(1, keepdims=True) + 1e-9
    return (x - m) / s


def metrics(est, truth):
    e, t = stdz(est).ravel(), stdz(truth).ravel()
    ec, tc = e - e.mean(), t - t.mean()
    pcc = float((ec*tc).sum() / (np.sqrt((ec*ec).sum()*(tc*tc).sum()) + 1e-12))
    r2 = 1.0 - np.sum((e - t)**2) / (np.sum((t - t.mean())**2) + 1e-12)
    mse = float(np.mean((e - t)**2))
    return pcc, r2, mse


def cnn_predict(model, traces, device):
    """traces (N,L) -> CNN band-limited log-imp estimate (N,L), per-trace input std."""
    x = torch.from_numpy(traces[:, None, :].astype(np.float32))
    x = std_per_trace(x).to(device)
    with torch.no_grad():
        p = model(x).cpu().numpy()[:, 0, :]
    return p


def forward_from_logimp(logimp, wavelet, snr_db, rng):
    r = 0.5 * np.diff(logimp, axis=1)
    r = np.pad(r, ((0, 0), (0, 1)))
    s = np.stack([np.convolve(r[i], wavelet, mode="same") for i in range(r.shape[0])])
    p_sig = np.mean(s**2, axis=1, keepdims=True) + 1e-12
    p_noise = p_sig / (10 ** (snr_db/10.0))
    s = s + rng.normal(0, np.sqrt(p_noise), size=s.shape)
    return s.astype(np.float32)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = get_device()
    cfg = json.load(open(CFG_JSON))
    d = load_synth(SYNTH_NPZ)
    X = d["X"].astype(np.float32)
    Zf = d["Z_full"].astype(np.float32)
    Zb = d["Z_bandlimited"].astype(np.float32)
    wav = d["wavelet"].astype(np.float32)
    dt = float(d["dt"]); band = d["band"].astype(float)
    zf_mean, zf_std = float(cfg["zf_mean"]), float(cfg["zf_std"])
    N = X.shape[0]

    # reproduce the training split -> held-out test set
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(N); nval = int(VAL_FRAC * N)
    test = idx[:nval]
    print(f"STAGE 3b | benchmark on {len(test)} held-out synthetic profiles")

    model = TCN(cfg["ch"], cfg["levels"]).to(device)
    model_path = MODEL_PT if os.path.exists(MODEL_PT) else MODEL_FALLBACK
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Missing checkpoint. Expected '{MODEL_PT}' or fallback '{MODEL_FALLBACK}'. "
            "Run 02_train_inversion.py or 07_train_supervised_only.py first."
        )
    print(f"  loading checkpoint: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device)["model"])

    # standardized traces for the classical baselines & CNN
    Xt = stdz(X[test])
    truth_bl = Zb[test] * zf_std + zf_mean          # de-normalized band-limited log-imp
    truth_full = Zf[test] * zf_std + zf_mean

    # ---- (1) clean accuracy ----
    cnn = cnn_predict(model, Xt, device) * zf_std + zf_mean
    rec = base_recursive(Xt, dt, band)
    wie = base_wiener(Xt, wav, dt, band, WIENER_NSR)
    rows = []
    for name, est in [("CNN (this work)", cnn), ("Recursive/colored", rec), ("Model-based (Wiener)", wie)]:
        p, r, m = metrics(est, truth_bl)
        rows.append((name, p, r, m))
        print(f"  {name:22s} PCC={p:.3f} R2={r:.3f} MSE={m:.3f}")

    with open(os.path.join(OUTPUT_DIR, "benchmark_metrics.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["method", "PCC", "R2", "MSE", "note"])
        for name, p, r, m in rows:
            w.writerow([name, f"{p:.4f}", f"{r:.4f}", f"{m:.4f}", "vs true band-limited impedance (synthetic)"])

    # null-space numbers
    pcc_bl, _, _ = metrics(cnn, truth_bl)
    pcc_full, _, _ = metrics(cnn, truth_full)
    print(f"  null-space: CNN vs band-limited PCC={pcc_bl:.3f} | vs FULL PCC={pcc_full:.3f} "
          f"(low frequencies are unrecoverable without an LFM)")

    # ---- example traces figure ----
    tt = np.arange(X.shape[1]) * dt
    sel = test[:0] if len(test) == 0 else np.arange(4)
    fig, ax = plt.subplots(1, 4, figsize=(16, 6), constrained_layout=True)
    for k in range(4):
        a = ax[k]
        a.plot(stdz(truth_bl[k:k+1])[0], tt, "k", lw=2, label="true band-limited")
        a.plot(stdz(cnn[k:k+1])[0], tt, "C3", lw=1.2, label="CNN")
        a.plot(stdz(rec[k:k+1])[0], tt, "C0", lw=0.9, alpha=0.8, label="recursive")
        a.plot(stdz(wie[k:k+1])[0], tt, "C2", lw=0.9, alpha=0.8, label="Wiener")
        a.invert_yaxis(); a.set_title(f"test {k+1}"); a.set_xlabel("std. impedance")
        if k == 0: a.set_ylabel("Time (s)"); a.legend(fontsize=8)
    fig.suptitle("CNN vs classical band-limited inversion (held-out synthetic, true labels)")
    fig.savefig(os.path.join(OUTPUT_DIR, "benchmark_examples.png"), dpi=130); plt.close(fig)

    # ---- (2) noise robustness ----
    rng2 = np.random.default_rng(123)
    curves = {"CNN (this work)": [], "Recursive/colored": [], "Model-based (Wiener)": []}
    for snr in SNR_LIST:
        s = forward_from_logimp(truth_full, wav, snr, rng2)
        s = stdz(s)
        c = cnn_predict(model, s, device) * zf_std + zf_mean
        r_ = base_recursive(s, dt, band)
        w_ = base_wiener(s, wav, dt, band, WIENER_NSR)
        curves["CNN (this work)"].append(metrics(c, truth_bl)[0])
        curves["Recursive/colored"].append(metrics(r_, truth_bl)[0])
        curves["Model-based (Wiener)"].append(metrics(w_, truth_bl)[0])
    plt.figure(figsize=(7, 4.5))
    for name, ys in curves.items():
        plt.plot(SNR_LIST, ys, "-o", label=name)
    plt.gca().invert_xaxis(); plt.xlabel("SNR (dB)  [right = noisier]"); plt.ylabel("PCC vs true band-limited imp")
    plt.title("Noise robustness"); plt.grid(alpha=0.3); plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR, "benchmark_noise.png"), dpi=130); plt.close()
    with open(os.path.join(OUTPUT_DIR, "benchmark_noise.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["SNR_dB"] + list(curves.keys()))
        for i, snr in enumerate(SNR_LIST):
            w.writerow([snr] + [f"{curves[k][i]:.4f}" for k in curves])

    # ---- (3) low-frequency null-space figure ----
    plt.figure(figsize=(5, 7))
    k = 0
    plt.plot(stdz(truth_full[k:k+1])[0], tt, "0.5", lw=2, label="true FULL impedance")
    plt.plot(stdz(truth_bl[k:k+1])[0], tt, "k", lw=2, label="true band-limited")
    plt.plot(stdz(cnn[k:k+1])[0], tt, "C3", lw=1.3, label="CNN prediction")
    plt.gca().invert_yaxis(); plt.xlabel("std. impedance"); plt.ylabel("Time (s)")
    plt.title(f"Low-frequency null space\nCNN vs band-limited PCC={pcc_bl:.2f}, vs full PCC={pcc_full:.2f}")
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "benchmark_nullspace.png"), dpi=130); plt.close()

    print("\n  [saved] benchmark_metrics.csv, benchmark_examples.png, benchmark_noise.png/csv, "
          "benchmark_nullspace.png")
    print("  These synthetic results (true labels) are the paper's quantitative core.")


if __name__ == "__main__":
    main()
