"""Optional experiment A rerun. Invoke from the extracted researchpaper folder.
Adapted from the authors' script 12. Does not change any original output.
"""
from pathlib import Path
import sys, hashlib
sys.path.insert(0, str(Path.cwd()))
import os, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert
import torch
import torch.nn as nn

from inv_common import (OUTPUT_DIR, set_seed, get_device, std_per_trace,
                        TCN, ForwardModel, read_field_lines)

# ============================ USER CONFIG ====================================
SYNTH_NPZ  = os.path.join(OUTPUT_DIR, "synthetic_train.npz")
CFG_JSON   = os.path.join(OUTPUT_DIR, "train_config.json")
SEGY_FILES = ["my_data_1.sgy", "my_data_2.sgy", "my_data_3.sgy", "my_data_4.sgy"]

OUTPUT_DIR = os.environ.get("ESIN_RUN", "ESIN_run_7")
EPOCHS      = 10
TRAIN_N     = 800        # profiles per training population
BATCH       = 32
LR          = 1e-3
N_EVAL      = 250        # evaluation profiles per condition
SEED        = int(os.environ.get("ESIN_SEED", "7"))

W_TV        = 0.05       # TV weight for the unsupervised baseline (E2)
W_REC       = 1.0
W_PHASE     = 1e-3
FT_EPOCHS   = 5          # fine-tuning epochs (E3)
FT_LR       = 1e-4       # low learning rate for fine-tuning
TRAIN_SIZES = [200, 500, 1000, 2000]     # E4
FIELD_CROPS = 400

# training-distribution values
TRAIN_LAYER = (8, 110)
TRAIN_RC    = (0.03, 0.12)
TRAIN_SNR   = (6.0, 30.0)
TRAIN_TREND = (0.4, 1.8)
TRAIN_FREQ  = (0.7, 1.3)
TRAIN_PHASE = 45.0
IMP_RANGE   = (2500.0, 13000.0)

# "conventional" (non-randomized) generator settings for E1
CONV_LAYER  = (25, 45)       # one narrow thickness band
CONV_RC     = 0.07           # one contrast
CONV_SNR    = 20.0           # one noise level
CONV_TREND  = 1.0            # one compaction gradient
# ============================================================================


def bandpass(x, dt, flo, fhi, axis=-1):
    nyq = 0.5 / dt
    sos = butter(3, [max(flo / nyq, 1e-3), min(fhi / nyq, 0.99)], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x, axis=axis).astype(np.float32)


def phase_rotate(w, phi):
    return (w * np.cos(phi) + np.imag(hilbert(w)) * np.sin(phi)).astype(np.float32)


def freq_scale(w, s):
    n = len(w); x = np.arange(n) - n // 2
    return np.interp(x, x * s, w, left=0.0, right=0.0).astype(np.float32)


def ricker(fc, dt, length_s=0.6):
    n = int(length_s / dt) | 1
    t = (np.arange(n) - n // 2) * dt
    a = (np.pi * fc * t) ** 2
    return ((1 - 2 * a) * np.exp(-a)).astype(np.float32)


def blocky(n, rng, layer, rc, trend):
    zlo, zhi = IMP_RANGE
    t = np.linspace(0, 1, n)
    g = rng.uniform(*TRAIN_TREND) if trend is None else trend
    base = zlo * (1.0 + g * t) * rng.uniform(0.9, 1.4)
    z = np.empty(n, float); i = 0
    while i < n:
        th = int(rng.integers(layer[0], layer[1])); j = min(i + th, n)
        c = rng.uniform(*rc) if isinstance(rc, tuple) else rc
        z[i:j] = base[i:j] + rng.normal(0.0, c) * base[i]
        i = j
    for _ in range(int(rng.integers(0, 4))):
        k = int(rng.integers(n // 10, n - 1)); z[k:] += rng.normal(0, 0.08) * base[k]
    return np.log(np.clip(z, zlo * 0.6, zhi * 1.2))


def band_limit(li, dt, band):
    return bandpass(li[None, :], dt, band[0], band[1], axis=1)[0]


def fwd_np(li, wav, snr, rng):
    r = 0.5 * np.diff(li); r = np.concatenate([r, [0.0]]).astype(np.float32)
    s = np.convolve(r, wav, mode="same").astype(np.float32)
    p = np.mean(s ** 2) + 1e-12
    return (s + rng.normal(0, np.sqrt(p / 10 ** (snr / 10.0)), s.shape)).astype(np.float32)


def make_population(n, L, wav_stat, dt, band, rng, randomized=True, fc_center=None):
    """randomized=True -> the paper's generator. False -> conventional fixed setup.

    IMPORTANT: labels are returned normalized to zero mean / unit standard deviation
    over the population, exactly as 01_make_synthetic_training_data.py stored them
    (zb_std ~ 0.0276 in the released synthetic_train.npz). Training on the raw
    band-limited log-impedance instead makes the MSE target ~36x too small, the
    gradients vanish, and the network never learns. Each population is normalized
    by its OWN statistics so that the conventional and randomized arms of E1 see an
    identical effective gradient scale and differ only in their structure."""
    X, Z = [], []
    for _ in range(n):
        if randomized:
            li = blocky(L, rng, TRAIN_LAYER, TRAIN_RC, None)
            if rng.random() < 0.5:
                w = ricker(fc_center * rng.uniform(*TRAIN_FREQ), dt)
            else:
                w = wav_stat
            w = phase_rotate(w, np.deg2rad(rng.uniform(-TRAIN_PHASE, TRAIN_PHASE)))
            snr = rng.uniform(*TRAIN_SNR)
        else:
            li = blocky(L, rng, CONV_LAYER, CONV_RC, CONV_TREND)
            w = wav_stat                      # one fixed zero-phase wavelet
            snr = CONV_SNR                    # one fixed noise level
        X.append(fwd_np(li, w, snr, rng))
        Z.append(band_limit(li, dt, band))
    X = np.array(X, np.float32); Z = np.array(Z, np.float32)
    Z = ((Z - Z.mean()) / (Z.std() + 1e-12)).astype(np.float32)   # unit-variance labels
    return X, Z


def stdz(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def pcc(est, truth):
    e, t = stdz(est).ravel(), stdz(truth).ravel()
    ec, tc = e - e.mean(), t - t.mean()
    return float((ec * tc).sum() / (np.sqrt((ec * ec).sum() * (tc * tc).sum()) + 1e-12))


def predict(model, tr, device, bs=128):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(tr), bs):
            x = std_per_trace(torch.from_numpy(tr[i:i + bs])[:, None, :]).to(device)
            out.append(model(x).cpu().numpy()[:, 0, :])
    return np.concatenate(out, 0)


def tv_loss(y):
    return (y[:, :, 1:] - y[:, :, :-1]).abs().mean()


def train(Xs, Zs, cfg, device, seed, epochs=EPOCHS, lr=LR, tag="",
          recon_X=None, w_rec=0.0, w_tv=0.0, supervised=True,
          wav=None, zf_mean=None, zf_std=None, init_model=None):
    set_seed(seed); rng = np.random.default_rng(seed)
    model = init_model if init_model is not None else TCN(cfg["ch"], cfg["levels"]).to(device)
    fwd = None
    params = list(model.parameters())
    if w_rec > 0:
        fwd = ForwardModel(wav, zf_mean, zf_std, True).to(device)
        params += list(fwd.parameters())
    opt = torch.optim.Adam(params, lr=lr); mse = nn.MSELoss()
    Xt = std_per_trace(torch.from_numpy(Xs)[:, None, :]) if Xs is not None else None
    Zt = torch.from_numpy(Zs)[:, None, :] if Zs is not None else None
    Rt = std_per_trace(torch.from_numpy(recon_X)[:, None, :]) if recon_X is not None else None
    nsteps = max(1, (len(Xs) if Xs is not None else len(recon_X)) // BATCH)
    for ep in range(epochs):
        run = 0.0
        perm = rng.permutation(len(Xs)) if Xs is not None else None
        for st in range(nsteps):
            opt.zero_grad(); loss = 0.0
            if supervised and Xt is not None:
                bi = perm[st * BATCH:(st + 1) * BATCH]
                loss = loss + mse(model(Xt[bi].to(device)), Zt[bi].to(device))
            if w_rec > 0 and Rt is not None:
                ri = rng.integers(0, len(Rt), size=min(BATCH, len(Rt)))
                xr = Rt[ri].to(device); pr = model(xr)
                loss = loss + w_rec * mse(std_per_trace(fwd(pr)), std_per_trace(xr))
                loss = loss + W_PHASE * fwd.phi.pow(2).sum()
                if w_tv > 0:
                    loss = loss + w_tv * tv_loss(pr)
            loss.backward(); opt.step(); run += float(loss.detach())
        if ep == 0 or (ep + 1) % 5 == 0 or ep == epochs - 1:
            print(f"      [{tag}] epoch {ep+1}/{epochs} loss={run/nsteps:.4f}", flush=True)
    key=tag.replace(" ","_").replace("=","_")
    torch.save(dict(model=model.state_dict(), fwd=fwd.state_dict() if fwd is not None else None,
                    updates=nsteps*epochs,seed=seed),Path(OUTPUT_DIR)/(key+".pt"))
    return model


def append_csv(name, header, row):
    p = os.path.join(OUTPUT_DIR, name)
    new = not os.path.exists(p)
    with open(p, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(header)
        w.writerow(row)


def main():
    for path in [*SEGY_FILES, CFG_JSON, SYNTH_NPZ]:
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing {path}. Test profiles cannot be used for adaptation.")
    os.makedirs(OUTPUT_DIR, exist_ok=False)
    device = get_device(); set_seed(SEED)
    cfg = json.load(open(CFG_JSON))
    d = np.load(SYNTH_NPZ)
    wav = d["wavelet"].astype(np.float32); dt = float(d["dt"]); band = d["band"].astype(float)
    L = int(d["train_len"])
    zf_mean, zf_std = float(cfg["zf_mean"]), float(cfg["zf_std"])
    fc_center = float(d["peak_centroid"][1]) if "peak_centroid" in d else 15.0
    print(f"REVISION PART B | device={device} | {EPOCHS} epochs, {TRAIN_N} profiles per model\n")

    rng = np.random.default_rng(SEED)

    # ---------- evaluation sets (fixed, shared by every experiment) ----------
    Xin, Zin = make_population(N_EVAL, L, wav, dt, band, np.random.default_rng(1001),
                               True, fc_center)                      # in-distribution
    # domain-shifted target: thinner, stronger, noisier, phase-rotated
    rs = np.random.default_rng(1002)
    Xsh, Zsh = [], []
    wsh = phase_rotate(wav, np.deg2rad(30.0))
    for _ in range(N_EVAL):
        li = blocky(L, rs, (5, 45), (0.06, 0.18), None)
        Xsh.append(fwd_np(li, wsh, rs.uniform(4, 16), rs))
        Zsh.append(band_limit(li, dt, band))
    Xsh = np.array(Xsh, np.float32); Zsh = np.array(Zsh, np.float32)
    Zsh = ((Zsh - Zsh.mean()) / (Zsh.std() + 1e-12)).astype(np.float32)
    print(f"  label scale check  in-distribution std={Zin.std():.3f}  shifted std={Zsh.std():.3f}"
          f"   (both must be ~1.000; if not, training will fail)\n")

    field = None
    try:
        lines, _ = read_field_lines(SEGY_FILES)
        if len(lines)!=4 or any(sec.shape!=(4394,496) for _,sec in lines):
            raise ValueError("Expected four 4394 x 496 field sections")
        fc = []
        for _, sec in lines:
            idx = rng.integers(0, sec.shape[1], size=FIELD_CROPS // len(lines))
            for i in idx:
                s0 = rng.integers(0, max(1, sec.shape[0] - L))
                fc.append(sec[s0:s0 + L, i])
        field = np.array(fc, np.float32)
        print(f"  field crops available for reconstruction terms: {field.shape}\n")
    except SystemExit as exc:
        raise RuntimeError("Missing field data") from exc
    assert field.shape==(400,1024) and np.isfinite(field).all()
    with open(Path(OUTPUT_DIR)/"provenance.json","w") as fh:
        json.dump(dict(torch=str(torch.__version__), numpy=np.__version__, device=str(device),
            training_seed=SEED, source="four field lines", crop_count=len(field),
            crops_sha256=hashlib.sha256(field.tobytes()).hexdigest(),
            inputs={p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
                    for p in [*SEGY_FILES, CFG_JSON, SYNTH_NPZ,"inv_common.py"]}),fh,indent=2)
    def scores(m, tag, x, z):
        v=(stdz(predict(m,x,device))*stdz(z)).mean(1)
        np.savetxt(Path(OUTPUT_DIR)/(tag+".csv"),v,delimiter=",",header="r",comments="")
    def phase_curve(model, name, degs=(0, 30, 45, 60, 75, 90)):
        out = []
        for p in degs:
            rr = np.random.default_rng(2002)
            wp = phase_rotate(wav, np.deg2rad(p))
            Xp, Zp = [], []
            for _ in range(120):
                li = blocky(L, rr, TRAIN_LAYER, TRAIN_RC, None)
                Xp.append(fwd_np(li, wp, rr.uniform(*TRAIN_SNR), rr))
                Zp.append(band_limit(li, dt, band))
            Zp = np.array(Zp, np.float32)
            Zp = (Zp - Zp.mean()) / (Zp.std() + 1e-12)
            scores(model,name+"_phase_"+str(p),np.array(Xp,np.float32),Zp)
            out.append(pcc(predict(model, np.array(Xp, np.float32), device), Zp))
        return out

    # =============== E1: conventional vs randomized generator ===============
    print("  E1 [R1-2b, R2-C01/C02]: conventional vs domain-randomized synthetic training")
    Xc, Zc = make_population(TRAIN_N, L, wav, dt, band, np.random.default_rng(11), False, fc_center)
    Xr, Zr = make_population(TRAIN_N, L, wav, dt, band, np.random.default_rng(11), True, fc_center)
    e1 = {}
    for name, (Xt_, Zt_) in [("conventional", (Xc, Zc)), ("randomized", (Xr, Zr))]:
        print(f"    training on the {name} population...")
        m = train(Xt_, Zt_, cfg, device, SEED, tag=name)
        a = pcc(predict(m, Xin, device), Zin)
        b = pcc(predict(m, Xsh, device), Zsh)
        scores(m,name+"_broad",Xin,Zin)
        scores(m,name+"_shifted",Xsh,Zsh)
        ph = phase_curve(m,name)
        e1[name] = (m, a, b, ph)
        append_csv("revision_E1_generator.csv",
                   ["population", "in_distribution_PCC", "shifted_target_PCC",
                    "phase_0", "phase_30", "phase_45", "phase_60", "phase_75", "phase_90"],
                   [name, f"{a:.4f}", f"{b:.4f}"] + [f"{v:.4f}" for v in ph])
        print(f"      -> in-distribution {a:.3f} | shifted target {b:.3f} | "
              f"phase 0/45/90 = {ph[0]:.3f}/{ph[2]:.3f}/{ph[5]:.3f}")
    dc = e1["randomized"][2] - e1["conventional"][2]
    print(f"    => randomization changes shifted-target accuracy by {dc:+.3f}\n")

    # =============== E2: reconstruction baselines ===============
    print("  E2 [R1-2a]: unsupervised baselines (reconstruction alone vs reconstruction + TV)")
    for name, wtv in [("recon only", 0.0), ("recon + TV", W_TV)]:
        print(f"    training unsupervised, {name}...")
        m = train(None, None, cfg, device, SEED, tag=name, recon_X=field,
                  w_rec=W_REC, w_tv=wtv, supervised=False,
                  wav=wav, zf_mean=zf_mean, zf_std=zf_std)
        a = pcc(predict(m, Xin, device), Zin); b = pcc(predict(m, Xsh, device), Zsh)
        append_csv("revision_E2_unsupervised.csv",
                   ["method", "in_distribution_PCC", "shifted_target_PCC"],
                   [name, f"{a:.4f}", f"{b:.4f}"])
        print(f"      -> in-distribution {a:.3f} | shifted target {b:.3f}")
    append_csv("revision_E2_unsupervised.csv", ["method", "in_distribution_PCC", "shifted_target_PCC"],
               ["supervised (randomized)", f"{e1['randomized'][1]:.4f}", f"{e1['randomized'][2]:.4f}"])
    print()

    # =============== E3: reconstruction as fine-tuning ===============
    print("  E3 [R1-4]: reconstruction loss as fine-tuning of the trained supervised network")
    import copy
    base = e1["randomized"][0]
    a0, b0 = e1["randomized"][1], e1["randomized"][2]
    append_csv("revision_E3_finetune.csv",
               ["setting", "in_distribution_PCC", "shifted_target_PCC"],
               ["supervised (before fine-tuning)", f"{a0:.4f}", f"{b0:.4f}"])
    for lab, lr_ in [("fine-tune lr=1e-4", FT_LR), ("fine-tune lr=1e-5", FT_LR / 10)]:
        m = train(None, None, cfg, device, SEED, epochs=FT_EPOCHS, lr=lr_, tag=lab,
                  recon_X=field, w_rec=W_REC, w_tv=0.0, supervised=False,
                  wav=wav, zf_mean=zf_mean, zf_std=zf_std,
                  init_model=copy.deepcopy(base))
        a = pcc(predict(m, Xin, device), Zin); b = pcc(predict(m, Xsh, device), Zsh)
        append_csv("revision_E3_finetune.csv",
                   ["setting", "in_distribution_PCC", "shifted_target_PCC"],
                   [lab, f"{a:.4f}", f"{b:.4f}"])
        print(f"      {lab}: in-distribution {a:.3f} ({a-a0:+.3f}) | "
              f"shifted {b:.3f} ({b-b0:+.3f})")
    print()

    # =============== E4: training-set size ===============
    print("  E4 [R1-11]: training-set size")
    for nsz in TRAIN_SIZES:
        Xn, Zn = make_population(nsz, L, wav, dt, band, np.random.default_rng(21), True, fc_center)
        m = train(Xn, Zn, cfg, device, SEED, tag=f"N={nsz}")
        a = pcc(predict(m, Xin, device), Zin); b = pcc(predict(m, Xsh, device), Zsh)
        append_csv("revision_E4_trainsize.csv",
                   ["n_profiles", "in_distribution_PCC", "shifted_target_PCC"],
                   [nsz, f"{a:.4f}", f"{b:.4f}"])
        print(f"      N={nsz:<5d} in-distribution {a:.3f} | shifted {b:.3f}", flush=True)

if __name__ == "__main__":
    main()
