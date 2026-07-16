"""
08_stress_tests.py
-------------------------------------------------------------------------------
GENERALIZATION STRESS TESTS for the deployed supervised-only model.

The synthetic benchmark (04) measures accuracy on held-out data drawn from the
SAME generator as training: that is in-distribution accuracy, not transfer. This
script measures how far the network transfers by perturbing ONE factor at a time
away from the training distribution, with ground truth known in every case:

  wavelet phase       0..180 deg   (training randomized only +/-45 deg)
  polarity reversal   (180 deg)    (never seen in training)
  dominant frequency  0.5x .. 2.0x (training jittered only 0.7-1.3x)
  noise               30 .. -3 dB  (training only 6-30 dB)
  amplitude gain      0.1x .. 10x  (should be invariant: per-trace standardization)
  layer thickness     thin / thick (training 8-110 samples)
  reflectivity contrast weak/strong(training 0.03-0.12)
  compaction trend    none / steep (training gradient 0.4-1.8)
  geology type        fractal      (power-law, NOT the blocky training prior)

The two classical baselines are run on exactly the same perturbed traces, so the
question is not only "does the CNN degrade?" but "does it degrade more or less
than the classical operators under the same mismatch?". The Wiener baseline uses
the NOMINAL wavelet throughout, as it would in practice - it does not get to see
the perturbed wavelet, and neither does the CNN.

INFERENCE ONLY - no training. Should run in a few minutes on CPU.

Outputs (outputs_inv/): stress_metrics.csv, stress_tests.png
-------------------------------------------------------------------------------
"""
import os, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert
import torch

from inv_common import OUTPUT_DIR, set_seed, get_device, std_per_trace, TCN

# ============================ USER CONFIG ====================================
SYNTH_NPZ = os.path.join(OUTPUT_DIR, "synthetic_train.npz")
CFG_JSON  = os.path.join(OUTPUT_DIR, "train_config.json")
# the DEPLOYED model (supervised-only). Fall back to the older name if needed.
MODEL_PT  = os.path.join(OUTPUT_DIR, "inversion_model_supervised.pt")
MODEL_FALLBACK = os.path.join(OUTPUT_DIR, "inversion_model.pt")

N_TEST      = 200      # profiles per condition (raise for smoother numbers)
WIENER_NSR  = 0.01
SEED        = 23

# training-distribution values (from 01_make_synthetic_training_data.py)
TRAIN_LAYER = (8, 110)
TRAIN_RC    = (0.03, 0.12)
TRAIN_SNR   = (6.0, 30.0)
TRAIN_TREND = (0.4, 1.8)
TRAIN_PHASE_DEG = 45.0      # +/- 45 deg was randomized in training
TRAIN_FREQ  = (0.7, 1.3)    # frequency jitter seen in training
IMP_RANGE   = (2500.0, 13000.0)
# ============================================================================


# ---------- generators (mirroring 01, but parameterized) ----------
def compaction(n, rng, trend=None):
    t = np.linspace(0, 1, n)
    g = rng.uniform(*TRAIN_TREND) if trend is None else trend
    return IMP_RANGE[0] * (1.0 + g * t) * rng.uniform(0.9, 1.4)


def blocky_impedance(n, rng, layer=TRAIN_LAYER, rc=TRAIN_RC, trend=None):
    zlo, zhi = IMP_RANGE
    base = compaction(n, rng, trend)
    z = np.empty(n, float); i = 0
    while i < n:
        thick = int(rng.integers(layer[0], layer[1])); j = min(i + thick, n)
        z[i:j] = base[i:j] + rng.normal(0.0, rng.uniform(*rc)) * base[i]
        i = j
    for _ in range(int(rng.integers(0, 4))):
        k = int(rng.integers(n // 10, n - 1)); z[k:] += rng.normal(0, 0.08) * base[k]
    return np.log(np.clip(z, zlo * 0.6, zhi * 1.2))


def fractal_impedance(n, rng, beta=1.6):
    """OOD geology: power-law (fractal) impedance, no blocky layering at all."""
    zlo, zhi = IMP_RANGE
    base = compaction(n, rng)
    w = rng.normal(0, 1, n)
    F = np.fft.rfft(w)
    f = np.arange(len(F)); f[0] = 1
    F = F / (f ** (beta / 2.0))
    frac = np.fft.irfft(F, n)
    frac = frac / (frac.std() + 1e-9) * rng.uniform(*TRAIN_RC)
    z = base * (1.0 + frac)
    return np.log(np.clip(z, zlo * 0.6, zhi * 1.2))


# ---------- wavelet / forward ----------
def phase_rotate(w, phi):
    return (w * np.cos(phi) + np.imag(hilbert(w)) * np.sin(phi)).astype(np.float32)


def freq_scale(w, s):
    """Stretch/compress the wavelet in time -> dominant frequency multiplied by s."""
    n = len(w)
    x = np.arange(n) - n // 2
    xs = x * s
    return np.interp(x, xs, w, left=0.0, right=0.0).astype(np.float32)


def forward(logimp, wavelet, snr, rng, gain=1.0):
    r = 0.5 * np.diff(logimp)
    r = np.concatenate([r, [0.0]]).astype(np.float32)
    s = np.convolve(r, wavelet, mode="same").astype(np.float32)
    p = np.mean(s ** 2) + 1e-12
    s = s + rng.normal(0, np.sqrt(p / 10 ** (snr / 10.0)), size=s.shape).astype(np.float32)
    return (gain * s).astype(np.float32)


def band_limit(logimp, dt, flo, fhi):
    nyq = 0.5 / dt
    sos = butter(3, [max(flo / nyq, 1e-3), min(fhi / nyq, 0.99)], btype="bandpass", output="sos")
    return sosfiltfilt(sos, logimp).astype(np.float32)


# ---------- baselines (identical to 04) ----------
def bandpass(x, dt, flo, fhi, axis=-1):
    nyq = 0.5 / dt
    sos = butter(3, [max(flo / nyq, 1e-3), min(fhi / nyq, 0.99)], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x, axis=axis).astype(np.float32)


def base_recursive(traces, dt, band):
    return bandpass(np.cumsum(traces, axis=1) * dt, dt, band[0], band[1], axis=1)


def base_wiener(traces, wavelet, dt, band, nsr):
    n = traces.shape[1]; half = len(wavelet) // 2
    w_full = np.zeros(n, np.float32)
    w_full[:half + 1] = wavelet[half:]
    w_full[n - half:] = wavelet[:half]
    W = np.fft.rfft(w_full, n)
    denom = np.abs(W) ** 2 + nsr * np.max(np.abs(W) ** 2)
    R = (np.fft.rfft(traces, n, axis=1) * np.conj(W)[None, :]) / denom[None, :]
    return bandpass(np.cumsum(np.fft.irfft(R, n, axis=1), axis=1), dt, band[0], band[1], axis=1)


# ---------- scoring ----------
def stdz(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def pcc(est, truth):
    e, t = stdz(est).ravel(), stdz(truth).ravel()
    ec, tc = e - e.mean(), t - t.mean()
    return float((ec * tc).sum() / (np.sqrt((ec * ec).sum() * (tc * tc).sum()) + 1e-12))


def cnn_predict(model, traces, device, bs=128):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(traces), bs):
            x = std_per_trace(torch.from_numpy(traces[i:i + bs])[:, None, :]).to(device)
            out.append(model(x).cpu().numpy()[:, 0, :])
    return np.concatenate(out, 0)


# ---------- one condition ----------
def run_condition(model, device, wav, dt, band, n, rng,
                  phase_deg=0.0, fscale=1.0, snr=None, gain=1.0,
                  layer=TRAIN_LAYER, rc=TRAIN_RC, trend=None, geology="blocky"):
    w = freq_scale(wav, fscale) if fscale != 1.0 else wav
    if phase_deg != 0.0:
        w = phase_rotate(w, np.deg2rad(phase_deg))
    X, Zb = [], []
    for _ in range(n):
        li = (fractal_impedance(TRAIN_LEN, rng) if geology == "fractal"
              else blocky_impedance(TRAIN_LEN, rng, layer, rc, trend))
        s = rng.uniform(*TRAIN_SNR) if snr is None else snr
        X.append(forward(li, w, s, rng, gain))
        Zb.append(band_limit(li, dt, band[0], band[1]))
    X = np.array(X, np.float32); Zb = np.array(Zb, np.float32)
    cnn = cnn_predict(model, X, device)
    rec = base_recursive(X, dt, band)
    wie = base_wiener(X, wav, dt, band, WIENER_NSR)   # NOMINAL wavelet, as in practice
    return pcc(cnn, Zb), pcc(rec, Zb), pcc(wie, Zb)


def main():
    global TRAIN_LEN
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = get_device(); set_seed(SEED); rng = np.random.default_rng(SEED)
    cfg = json.load(open(CFG_JSON))
    d = np.load(SYNTH_NPZ)
    wav = d["wavelet"].astype(np.float32); dt = float(d["dt"]); band = d["band"].astype(float)
    TRAIN_LEN = int(d["train_len"])

    mp = MODEL_PT if os.path.exists(MODEL_PT) else MODEL_FALLBACK
    model = TCN(cfg["ch"], cfg["levels"]).to(device)
    model.load_state_dict(torch.load(mp, map_location=device)["model"])
    print(f"STRESS TESTS | device={device} | model={os.path.basename(mp)} | {N_TEST} profiles/condition")
    print("  (Wiener uses the NOMINAL wavelet in every condition, as it would in practice)\n")

    # (family, label, kwargs, inside_training_range?)
    conds = []
    for p in [0, 15, 30, 45, 60, 90, 120, 180]:
        conds.append(("wavelet phase (deg)", str(p), dict(phase_deg=float(p)), abs(p) <= TRAIN_PHASE_DEG))
    for s in [0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.6, 2.0]:
        conds.append(("dominant frequency (x)", f"{s:g}", dict(fscale=s), TRAIN_FREQ[0] <= s <= TRAIN_FREQ[1]))
    for s in [30, 20, 10, 6, 3, 0, -3]:
        conds.append(("noise SNR (dB)", str(s), dict(snr=float(s)), TRAIN_SNR[0] <= s <= TRAIN_SNR[1]))
    for g in [0.1, 1.0, 10.0]:
        conds.append(("amplitude gain (x)", f"{g:g}", dict(gain=g), g == 1.0))
    conds += [
        ("layer thickness", "very thin (3-12)",  dict(layer=(3, 12)),    False),
        ("layer thickness", "nominal (8-110)",   dict(layer=TRAIN_LAYER), True),
        ("layer thickness", "thick (120-300)",   dict(layer=(120, 300)), False),
        ("contrast", "weak (0.01-0.03)",         dict(rc=(0.01, 0.03)),  False),
        ("contrast", "nominal (0.03-0.12)",      dict(rc=TRAIN_RC),      True),
        ("contrast", "strong (0.15-0.30)",       dict(rc=(0.15, 0.30)),  False),
        ("compaction trend", "none (0.0)",       dict(trend=0.0),        False),
        ("compaction trend", "nominal",          dict(),                 True),
        ("compaction trend", "steep (3.0)",      dict(trend=3.0),        False),
        ("geology prior", "blocky (training)",   dict(geology="blocky"), True),
        ("geology prior", "fractal (OOD)",       dict(geology="fractal"), False),
    ]

    rows = []
    cur = None
    for fam, lab, kw, inside in conds:
        if fam != cur:
            print(f"  [{fam}]"); cur = fam
        c, r, w_ = run_condition(model, device, wav, dt, band, N_TEST,
                                 np.random.default_rng(SEED), **kw)
        flag = "" if inside else "  <- outside training range"
        print(f"    {lab:<20s} CNN={c:.3f}  recursive={r:.3f}  Wiener={w_:.3f}{flag}", flush=True)
        rows.append((fam, lab, inside, c, r, w_))

    with open(os.path.join(OUTPUT_DIR, "stress_metrics.csv"), "w", newline="") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["family", "condition", "inside_training_range", "CNN_PCC", "recursive_PCC", "wiener_PCC"])
        for r in rows:
            wtr.writerow([r[0], r[1], r[2], f"{r[3]:.4f}", f"{r[4]:.4f}", f"{r[5]:.4f}"])

    fams = []
    for r in rows:
        if r[0] not in fams: fams.append(r[0])
    ncol = 3; nrow = int(np.ceil(len(fams) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.6 * nrow), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, fam in zip(axes, fams):
        sub = [r for r in rows if r[0] == fam]
        x = np.arange(len(sub))
        ax.plot(x, [s[3] for s in sub], "-o", color="#2E5496", lw=2, label="CNN (this work)")
        ax.plot(x, [s[4] for s in sub], "-o", color="#E08214", lw=1.2, alpha=0.9, label="Recursive")
        ax.plot(x, [s[5] for s in sub], "-o", color="#2E8B57", lw=1.2, alpha=0.9, label="Wiener")
        for xi, s in enumerate(sub):
            if not s[2]:
                ax.axvspan(xi - 0.5, xi + 0.5, color="0.90", zorder=0)
        ax.set_xticks(x); ax.set_xticklabels([s[1] for s in sub], rotation=30, ha="right", fontsize=8)
        ax.set_title(fam, fontsize=10); ax.set_ylabel("PCC vs true band-limited imp.", fontsize=8)
        ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
    for ax in axes[len(fams):]:
        ax.axis("off")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Generalization stress tests (shaded = outside the training distribution)", fontsize=12)
    fig.savefig(os.path.join(OUTPUT_DIR, "stress_tests.png"), dpi=130)
    plt.close(fig)

    print("\n  [saved] stress_metrics.csv, stress_tests.png")
    print("  Read: where the CNN stays high OUTSIDE the shaded training range, the learned")
    print("  prior transfers; where it collapses, that is an honest limit worth reporting.")


if __name__ == "__main__":
    main()
