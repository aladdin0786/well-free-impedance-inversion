"""
01_make_synthetic_training_data.py
-------------------------------------------------------------------------------
STAGE 1 of the physics-guided semi-supervised 1D-CNN impedance-inversion workflow.

Goal: build a SUPERVISED training set with KNOWN impedance labels (which the field
data lacks) by forward-modeling domain-randomized synthetic 1D impedance profiles,
using a wavelet matched to the FIELD data's own amplitude spectrum.

Why this is the foundation:
  * The field lines have no wells, so supervised inversion is impossible on them.
  * Synthetic models give true impedance -> a well-posed supervised task and real
    quantitative metrics.
  * Matching the synthetic wavelet/bandwidth to the field spectrum is what makes a
    synthetic-trained network transferable to the field (Stage 2 adds a physics
    reconstruction loss on the real traces to close the remaining gap).

Honesty:
  * The field target is BAND-LIMITED (relative) impedance: a band-limited wavelet
    cannot constrain the low-frequency trend, and there is no velocity/LFM here.
  * Synthetic geology is randomized deep-clastic (sand/shale) statistics, NOT a
    literal model of the 8 Mart field. It is a transfer prior, not ground truth.

Outputs (folder outputs_inv/):
  * synthetic_train.npz  (traces, full + band-limited log-impedance labels,
                          wavelet, dt, normalization stats, config)
  * field_wavelet.png, synthetic_examples.png, spectrum_match.png
-------------------------------------------------------------------------------
"""
import os, struct, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.ndimage import uniform_filter1d

# ============================ USER CONFIG ====================================
SEGY_FILES   = ["my_data_1.sgy", "my_data_2.sgy", "my_data_3.sgy", "my_data_4.sgy"]
OUTPUT_DIR   = "outputs_inv"
SEED         = 7

N_MODELS     = 2000          # number of synthetic training profiles
TRAIN_LEN    = 1024          # samples per synthetic profile (training crop length)
N_FIELD_TRACES = 600         # field traces sampled to estimate the wavelet/spectrum

WAVELET_LEN_S = 0.6          # statistical-wavelet length (s)
SNR_DB_RANGE  = (6.0, 30.0)  # randomized noise level per model
# deep-clastic impedance range (rho*Vp in g/cc * m/s; absolute scale is cosmetic
# because we target relative/band-limited impedance and normalize)
IMP_RANGE     = (2500.0, 13000.0)
LAYER_SAMPLES = (8, 110)     # randomized layer thickness range (samples)
RC_STD_RANGE  = (0.03, 0.12) # randomized reflectivity strength per model
FREQ_JITTER   = (0.7, 1.3)   # Ricker-frequency randomization around field centroid
DEFAULT_DT    = 0.003
# ============================================================================


# --------------------------------------------------------------------------- #
# Minimal robust SEG-Y reader (raw-first; matches the ProMAX files segyio rejects)
# --------------------------------------------------------------------------- #
def _ibm_to_ieee(u32):
    u32 = u32.astype(np.uint32)
    s = ((u32 >> 31) & 1).astype(np.float64)
    e = ((u32 >> 24) & 0x7F).astype(np.float64)
    f = (u32 & 0x00FFFFFF).astype(np.float64) / float(0x01000000)
    v = (16.0 ** (e - 64.0)) * f
    v = np.where(s > 0, -v, v); v[u32 == 0] = 0.0
    return v.astype(np.float32)


def read_field_traces(paths, n_sample):
    """Return (dt_seconds, sample_traces[n, ns]) pooled across available files."""
    dt_found, pool = None, []
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path, "rb") as fh:
            fh.read(3200)
            bh = fh.read(400)
            if len(bh) < 400:
                continue
            dt_us = struct.unpack(">H", bh[16:18])[0]
            ns = struct.unpack(">H", bh[20:22])[0]
            fmt = struct.unpack(">H", bh[24:26])[0]
            n_ext = struct.unpack(">H", bh[304:306])[0]
            if 0 < n_ext < 1000:
                fh.read(3200 * n_ext)
            body = fh.read()
        bps = {1: 4, 2: 4, 3: 2, 5: 4}.get(fmt, 4)
        dt = (dt_us / 1e6) if dt_us else DEFAULT_DT
        dt_found = dt_found or dt
        tsize = 240 + ns * bps
        ntr = len(body) // tsize
        if ntr <= 0:
            continue
        idx = np.unique(np.linspace(0, ntr - 1, min(ntr, n_sample // max(1, len(paths)) + 1)).astype(int))
        for i in idx:
            raw = body[i*tsize+240:i*tsize+240+ns*bps]
            if fmt == 1:
                tr = _ibm_to_ieee(np.frombuffer(raw, dtype=">u4", count=ns))
            elif fmt == 3:
                tr = np.frombuffer(raw, dtype=">i2", count=ns).astype(np.float32)
            elif fmt == 2:
                tr = np.frombuffer(raw, dtype=">i4", count=ns).astype(np.float32)
            else:
                tr = np.frombuffer(raw, dtype=">f4", count=ns).astype(np.float32)
            if np.abs(tr).sum() > 0:
                pool.append(tr)
    if not pool:
        raise SystemExit("No field traces could be read. Check SEGY_FILES paths.")
    L = min(len(t) for t in pool)
    return float(dt_found or DEFAULT_DT), np.stack([t[:L] for t in pool])


# --------------------------------------------------------------------------- #
# Wavelet / spectrum
# --------------------------------------------------------------------------- #
def mean_amplitude_spectrum(traces, dt):
    x = traces.astype(float)
    x = x - x.mean(1, keepdims=True)
    w = np.hanning(x.shape[1])[None, :]
    amp = np.abs(np.fft.rfft(x * w, axis=1)).mean(0)
    f = np.fft.rfftfreq(x.shape[1], d=dt)
    return f, amp


def band_minus6(f, amp):
    a = amp.copy(); a[0] = 0
    a = uniform_filter1d(a, size=max(3, int(len(a)*0.01)))
    pk = int(np.argmax(a)); thr = a[pk] * 10 ** (-6/20.0)
    lo = pk
    while lo > 0 and a[lo] > thr: lo -= 1
    hi = pk
    while hi < len(a)-1 and a[hi] > thr: hi += 1
    centroid = float(np.sum(f*a)/(np.sum(a)+1e-12))
    return float(f[lo]), float(f[hi]), float(f[pk]), centroid


def statistical_wavelet(f, amp, dt, length_s):
    """Zero-phase wavelet whose amplitude spectrum matches the field spectrum."""
    n = (len(amp) - 1) * 2
    spec = amp.copy().astype(float)
    spec = uniform_filter1d(spec, size=max(3, int(len(spec)*0.01)))
    w = np.fft.irfft(spec, n=n)          # zero-phase -> symmetric, centered at 0
    w = np.fft.fftshift(w)
    half = int(round(length_s / dt / 2))
    c = len(w) // 2
    w = w[c-half:c+half+1]
    w *= np.hanning(len(w))               # taper edges
    w /= (np.max(np.abs(w)) + 1e-12)
    return w.astype(np.float32)


def ricker(fc, dt, length_s):
    t = np.arange(-length_s/2, length_s/2, dt)
    a = (1 - 2*(np.pi*fc*t)**2) * np.exp(-(np.pi*fc*t)**2)
    return (a / (np.max(np.abs(a)) + 1e-12)).astype(np.float32)


def phase_rotate(w, phi):
    return (w*np.cos(phi) + np.imag(hilbert(w))*np.sin(phi)).astype(np.float32)


# --------------------------------------------------------------------------- #
# Synthetic deep-clastic impedance profiles
# --------------------------------------------------------------------------- #
def random_impedance(n, rng):
    """Randomized deep-clastic log-impedance profile of length n."""
    zlo, zhi = IMP_RANGE
    # smooth compaction trend (impedance increases with depth/time)
    t = np.linspace(0, 1, n)
    base = zlo * (1.0 + rng.uniform(0.4, 1.8) * t) * rng.uniform(0.9, 1.4)
    # blocky layering
    z = np.empty(n, float); i = 0
    while i < n:
        thick = int(rng.integers(LAYER_SAMPLES[0], LAYER_SAMPLES[1]))
        j = min(i + thick, n)
        dev = rng.normal(0.0, rng.uniform(*RC_STD_RANGE)) * base[i]
        z[i:j] = base[i:j] + dev
        i = j
    # occasional sharp unconformity-like jumps
    for _ in range(int(rng.integers(0, 4))):
        k = int(rng.integers(n//10, n-1))
        z[k:] += rng.normal(0, 0.08) * base[k]
    z = np.clip(z, zlo*0.6, zhi*1.2)
    return np.log(z)                      # work in log-impedance


def forward_model(logimp, wavelet, rng):
    """log-impedance -> reflectivity -> band-limited trace (+ randomized noise)."""
    r = 0.5 * np.diff(logimp)                       # r ~ 0.5 d(lnZ)
    r = np.concatenate([r, [0.0]]).astype(np.float32)
    s = np.convolve(r, wavelet, mode="same").astype(np.float32)
    snr = rng.uniform(*SNR_DB_RANGE)
    p_sig = np.mean(s**2) + 1e-12
    p_noise = p_sig / (10 ** (snr/10.0))
    s = s + rng.normal(0, np.sqrt(p_noise), size=s.shape).astype(np.float32)
    return s, r


def band_limit(logimp, dt, flo, fhi):
    """True band-limited log-impedance (what a perfect band-limited inversion could
    recover): band-pass the log-impedance to the seismic band."""
    fs = 1.0/dt; nyq = 0.5*fs
    lo = max(flo/nyq, 1e-3); hi = min(fhi/nyq, 0.99)
    try:
        sos = butter(3, [lo, hi], btype="bandpass", output="sos")
        return sosfiltfilt(sos, logimp).astype(np.float32)
    except Exception:
        return (logimp - uniform_filter1d(logimp, size=min(len(logimp), 201))).astype(np.float32)


# --------------------------------------------------------------------------- #
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("STAGE 1 | extracting field wavelet and building synthetic training data")
    dt, field = read_field_traces(SEGY_FILES, N_FIELD_TRACES)
    print(f"  field: dt={dt*1000:.3f} ms, sampled {field.shape[0]} traces of {field.shape[1]} samples")
    f, amp = mean_amplitude_spectrum(field, dt)
    flo6, fhi6, fpeak, fcent = band_minus6(f, amp)
    print(f"  field spectrum: peak={fpeak:.1f} Hz centroid={fcent:.1f} Hz "
          f"-6dB band=[{flo6:.1f},{fhi6:.1f}] Hz")
    wav_field = statistical_wavelet(f, amp, dt, WAVELET_LEN_S)
    fc_mid = 0.5 * (flo6 + fhi6)          # robust band-centre (centroid is noise-sensitive)

    # --- generate synthetic training set with domain randomization ---
    X = np.empty((N_MODELS, TRAIN_LEN), np.float32)
    Zf = np.empty((N_MODELS, TRAIN_LEN), np.float32)   # full log-impedance label
    Zb = np.empty((N_MODELS, TRAIN_LEN), np.float32)   # band-limited log-imp label
    for m in range(N_MODELS):
        logimp = random_impedance(TRAIN_LEN, rng)
        # randomized wavelet per model: field-statistical (phase-jittered) OR Ricker
        if rng.random() < 0.5:
            w = phase_rotate(wav_field, rng.uniform(-np.pi/4, np.pi/4))
        else:
            fc = np.clip(fc_mid * rng.uniform(*FREQ_JITTER), 3.0, 0.4/dt)
            w = phase_rotate(ricker(fc, dt, WAVELET_LEN_S), rng.uniform(-np.pi/6, np.pi/6))
        s, _ = forward_model(logimp, w, rng)
        X[m] = s
        Zf[m] = logimp
        Zb[m] = band_limit(logimp, dt, flo6, fhi6)

    # --- normalization (stored and reused everywhere downstream) ---
    x_mean, x_std = float(X.mean()), float(X.std() + 1e-9)
    zf_mean, zf_std = float(Zf.mean()), float(Zf.std() + 1e-9)
    zb_mean, zb_std = float(Zb.mean()), float(Zb.std() + 1e-9)
    Xn = ((X - x_mean)/x_std).astype(np.float32)
    Zfn = ((Zf - zf_mean)/zf_std).astype(np.float32)
    Zbn = ((Zb - zb_mean)/zb_std).astype(np.float32)

    np.savez_compressed(
        os.path.join(OUTPUT_DIR, "synthetic_train.npz"),
        X=Xn, Z_full=Zfn, Z_bandlimited=Zbn,
        wavelet=wav_field, dt=np.float32(dt),
        band=np.array([flo6, fhi6], np.float32),
        peak_centroid=np.array([fpeak, fcent], np.float32),
        x_mean=np.float32(x_mean), x_std=np.float32(x_std),
        zf_mean=np.float32(zf_mean), zf_std=np.float32(zf_std),
        zb_mean=np.float32(zb_mean), zb_std=np.float32(zb_std),
        train_len=np.int64(TRAIN_LEN))
    with open(os.path.join(OUTPUT_DIR, "stage1_config.json"), "w") as fh:
        json.dump(dict(dt_s=dt, n_models=N_MODELS, train_len=TRAIN_LEN,
                       field_peak_hz=fpeak, field_centroid_hz=fcent,
                       field_band_6dB_hz=[flo6, fhi6], imp_range=IMP_RANGE,
                       wavelet_len_s=WAVELET_LEN_S, snr_db_range=SNR_DB_RANGE,
                       target="band-limited (relative) impedance on field; "
                              "full + band-limited labels stored for synthetic eval",
                       seed=SEED), fh, indent=2)

    # --- figures ---
    tw = np.arange(len(wav_field)) * dt - (len(wav_field)//2)*dt
    plt.figure(figsize=(6, 3.4))
    plt.plot(tw, wav_field); plt.title("Field-matched statistical wavelet (zero-phase)")
    plt.xlabel("Time (s)"); plt.ylabel("Amplitude"); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "field_wavelet.png"), dpi=130); plt.close()

    fig, ax = plt.subplots(1, 4, figsize=(15, 5), constrained_layout=True)
    tt = np.arange(TRAIN_LEN) * dt
    for k in range(4):
        a = ax[k]
        a.plot(np.exp(Zf[k]), tt, "k", lw=1.2, label="impedance")
        a.invert_yaxis(); a.set_xlabel("Impedance"); a.set_title(f"example {k+1}")
        a2 = a.twiny(); a2.plot(X[k], tt, "C3", lw=0.7, alpha=0.8); a2.set_xlabel("trace", color="C3")
        if k == 0: a.set_ylabel("Time (s)")
    fig.suptitle("Synthetic deep-clastic profiles (black) and forward-modeled traces (red)")
    fig.savefig(os.path.join(OUTPUT_DIR, "synthetic_examples.png"), dpi=130); plt.close(fig)

    # spectrum match: synthetic traces vs field
    fsyn, asyn = mean_amplitude_spectrum(X, dt)
    plt.figure(figsize=(7, 4.2))
    plt.plot(f, amp/ (amp.max()+1e-12), label="field (real data)")
    plt.plot(fsyn, asyn/(asyn.max()+1e-12), label="synthetic (this set)")
    plt.axvspan(flo6, fhi6, color="gray", alpha=0.1, label="field -6 dB band")
    plt.xlim(0, fhi6*3); plt.xlabel("Frequency (Hz)"); plt.ylabel("Normalized amplitude")
    plt.title("Spectrum match: synthetic vs field (the Stage-1 sanity check)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "spectrum_match.png"), dpi=130); plt.close()

    print(f"  saved {OUTPUT_DIR}/synthetic_train.npz  ({N_MODELS} models x {TRAIN_LEN} samples)")
    print(f"  saved field_wavelet.png, synthetic_examples.png, spectrum_match.png")
    print("  NEXT: check spectrum_match.png — synthetic and field spectra should overlap. "
          "Then Stage 2 trains the 1D CNN with a physics reconstruction loss on the real traces.")


if __name__ == "__main__":
    main()
