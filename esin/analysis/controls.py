"""Re-evaluation of the authors' script 11 with the fixed joint checkpoint.
Generators and forward operators are taken from the supplied script verbatim.
"""
from audit import *
WIENER_NSR = 0.01
SEED       = 23

# training-distribution values (from 01_make_synthetic_training_data.py)
TRAIN_LAYER = (8, 110)
TRAIN_RC    = (0.03, 0.12)
TRAIN_SNR   = (6.0, 30.0)
TRAIN_TREND = (0.4, 1.8)
IMP_RANGE   = (2500.0, 13000.0)
# ============================================================================


# ---------------- impedance generators ----------------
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
    """OOD family 1: power-law (fractal) impedance, no blocky layering."""
    zlo, zhi = IMP_RANGE
    base = compaction(n, rng)
    F = np.fft.rfft(rng.normal(0, 1, n))
    f = np.arange(len(F)); f[0] = 1
    frac = np.fft.irfft(F / (f ** (beta / 2.0)), n)
    frac = frac / (frac.std() + 1e-9) * rng.uniform(*TRAIN_RC)
    return np.log(np.clip(base * (1.0 + frac), zlo * 0.6, zhi * 1.2))


def cyclic_gradational_impedance(n, rng):
    """OOD family 2 (R1-9): cyclic parasequence-style earth with GRADATIONAL
    (ramped) boundaries and a quasi-periodic thickness pattern. Structurally
    unlike the training prior, which is sharp-boundaried and uniform-random."""
    zlo, zhi = IMP_RANGE
    base = compaction(n, rng)
    z = base.copy()
    period = rng.uniform(40, 160)          # quasi-periodic cycle length
    i = 0
    amp = rng.uniform(*TRAIN_RC)
    while i < n:
        thick = int(max(6, rng.normal(period, period * 0.15)))
        j = min(i + thick, n)
        ramp = np.linspace(0, 1, j - i) ** rng.uniform(0.5, 2.0)   # gradational
        z[i:j] = base[i:j] * (1.0 + amp * (ramp - 0.5) * 2.0 * rng.choice([-1, 1]))
        i = j
    # superimposed long-wavelength cyclicity
    t = np.linspace(0, 1, n)
    z *= 1.0 + 0.5 * amp * np.sin(2 * np.pi * rng.uniform(2, 6) * t + rng.uniform(0, 6.28))
    return np.log(np.clip(z, zlo * 0.6, zhi * 1.2))


GEOLOGY = {"blocky": blocky_impedance,
           "fractal": fractal_impedance,
           "cyclic": cyclic_gradational_impedance}


# ---------------- wavelet / forward ----------------
def phase_rotate(w, phi):
    return (w * np.cos(phi) + np.imag(hilbert(w)) * np.sin(phi)).astype(np.float32)


def freq_scale(w, s):
    n = len(w); x = np.arange(n) - n // 2
    return np.interp(x, x * s, w, left=0.0, right=0.0).astype(np.float32)


def colored_noise(n, rng, beta, dt=None, band=None):
    """beta=0 white; beta=1 pink; beta=2 red/Brownian.
    band=(f1,f2) instead restricts the noise to a frequency band (the hardest
    case: noise that occupies the same band as the signal)."""
    w = rng.normal(0, 1, n)
    if band is not None:
        return bandpass(w[None, :], dt, band[0], band[1], axis=1)[0]
    F = np.fft.rfft(w)
    f = np.arange(len(F)); f[0] = 1
    return np.fft.irfft(F / (f ** (beta / 2.0)), n)


def forward(logimp, wavelet, snr, rng, gain=1.0, noise_beta=0.0,
            noise_band=None, dt=None):
    r = 0.5 * np.diff(logimp)
    r = np.concatenate([r, [0.0]]).astype(np.float32)
    s = np.convolve(r, wavelet, mode="same").astype(np.float32)
    nz = colored_noise(len(s), rng, noise_beta, dt, noise_band)
    nz = nz / (nz.std() + 1e-12)
    p = np.mean(s ** 2) + 1e-12
    s = s + (nz * np.sqrt(p / 10 ** (snr / 10.0))).astype(np.float32)
    return (gain * s).astype(np.float32)


def band_limit(logimp, dt, flo, fhi):
    nyq = 0.5 / dt
    sos = butter(3, [max(flo / nyq, 1e-3), min(fhi / nyq, 0.99)], btype="bandpass", output="sos")
    return sosfiltfilt(sos, logimp).astype(np.float32)


# ---------------- baselines ----------------
def bandpass(x, dt, flo, fhi, axis=-1):
    nyq = 0.5 / dt
    sos = butter(3, [max(flo / nyq, 1e-3), min(fhi / nyq, 0.99)], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x, axis=axis).astype(np.float32)


def base_recursive(tr, dt, band):
    return bandpass(np.cumsum(tr, axis=1) * dt, dt, band[0], band[1], axis=1)


def base_wiener(tr, wav, dt, band, nsr):
    n = tr.shape[1]; half = len(wav) // 2
    wf = np.zeros(n, np.float32); wf[:half + 1] = wav[half:]; wf[n - half:] = wav[:half]
    W = np.fft.rfft(wf, n)
    den = np.abs(W) ** 2 + nsr * np.max(np.abs(W) ** 2)
    R = (np.fft.rfft(tr, n, axis=1) * np.conj(W)[None, :]) / den[None, :]
    return bandpass(np.cumsum(np.fft.irfft(R, n, axis=1), axis=1), dt, band[0], band[1], axis=1)


def stdz(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def pcc(est, truth):
    e, t = stdz(est).ravel(), stdz(truth).ravel()
    ec, tc = e - e.mean(), t - t.mean()
    return float((ec * tc).sum() / (np.sqrt((ec * ec).sum() * (tc * tc).sum()) + 1e-12))


def run(wav, dt, band, n=200, L=1024,
        phase_deg=0.0, fscale=1.0, snr=None, gain=1.0,
        layer=TRAIN_LAYER, rc=TRAIN_RC, trend=None, geology="blocky",
        noise_beta=0.0, noise_band=None, seed=SEED):
    rng = np.random.default_rng(seed)
    w = freq_scale(wav, fscale) if fscale != 1.0 else wav
    if phase_deg != 0.0:
        w = phase_rotate(w, np.deg2rad(phase_deg))
    gen = GEOLOGY[geology]
    X, Zb = [], []
    for _ in range(n):
        li = gen(L, rng, layer, rc, trend) if geology == "blocky" else gen(L, rng)
        s = rng.uniform(*TRAIN_SNR) if snr is None else snr
        X.append(forward(li, w, s, rng, gain, noise_beta, noise_band, dt))
        Zb.append(band_limit(li, dt, band[0], band[1]))
    X = np.array(X, np.float32); Zb = np.array(Zb, np.float32)
    sc = [corr(y.astype(float), Zb.astype(float)) for y in
          (predict(X),base_recursive(X,dt,band),base_wiener(X,wav,dt,band,WIENER_NSR))]
    return [*[q.mean() for q in sc],*ci(sc[0]-sc[2])]

tests = [('phase',str(p),dict(phase_deg=p)) for p in [0,45,55,60,65,70,75,80,85,90]]
tests += [('noise',lab,dict(snr=6.,**kw)) for lab,kw in [('white',{}),('pink',dict(noise_beta=1)),('red',dict(noise_beta=2)),('filtered',dict(noise_band=band))]]
tests += [('family',g,dict(geology=g)) for g in ['blocky','fractal','cyclic']]
tests += [('gain',str(g),dict(gain=g)) for g in [.1,1.,10.]]
series=[['test','value','joint','integration','Wiener','gap','lo','hi']]
for k,v,kw in tests:
    row=[k,v,*run(wav,dt,band,**kw)]
    series.append(row)
    print(row[:2],*[round(float(q),5)for q in row[2:]],flush=True)
write('controls',series)
with open(out/'revision_partA_metrics.csv') as f0:
    old=np.array([r[3:6] for r in list(csv.reader(f0))[1:21]],float)
new=np.array([r[2:5] for r in series[1:]])
print("max discrepancy per column",abs(old-new).max(axis=0))
