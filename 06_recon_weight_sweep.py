"""
06_recon_weight_sweep.py
-------------------------------------------------------------------------------
Follow-up to the ablation (05). The single ablation point showed the field
reconstruction loss REDUCED ground-truthed impedance accuracy. This script maps
the full trade-off by sweeping the reconstruction weight W_REC and, for each value,
scoring identical models (same initialization, same supervised data) on:

  * target-domain IMPEDANCE accuracy (ground-truthed; the quantity we care about),
  * real-field RECONSTRUCTION (how well the inverted impedance fits the real traces).

Expected from the ablation: as W_REC grows, real-trace fit improves but impedance
accuracy on the shifted target degrades. The curve tells us whether a small weight
is roughly neutral on impedance (semi-supervised method survives with modest claims)
or whether any nonzero weight hurts (reframe around the supervised method).

Same controlled domain shift as 05 (thinner layers, stronger contrasts, more noise,
rotated wavelet phase). All models start from the same seed and see the same
supervised batches; only W_REC changes.

Outputs (outputs_inv/): sweep_metrics.csv, sweep_curve.png
-------------------------------------------------------------------------------
"""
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

W_REC_LIST = [0.0, 0.1, 0.3, 1.0]   # 0.0 == supervised-only baseline
EPOCHS   = 10            # per model; fast CPU schedule. Raise for higher-fidelity numbers.
TRAIN_SUBSET = 600       # train on this many synthetic profiles for speed (None = all)
BATCH    = 32
LR       = 1e-3
N_TARGET = 400
W_PHASE  = 1e-3
FIELD_TRACES_EVAL = 50   # traces sampled per line for the field-reconstruction metric
SEED     = 11

# controlled domain shift (same as the ablation, 05)
TGT_LAYER   = (5, 45)
TGT_RC      = (0.06, 0.18)
TGT_SNR_DB  = (4.0, 16.0)
TGT_PHASE   = 0.5
IMP_RANGE   = (2500.0, 13000.0)
# ============================================================================


def phase_rotate(w, phi):
    return (w*np.cos(phi) + np.imag(hilbert(w))*np.sin(phi)).astype(np.float32)


def random_impedance(n, rng, layer, rc):
    zlo, zhi = IMP_RANGE
    t = np.linspace(0, 1, n)
    base = zlo * (1.0 + rng.uniform(0.4, 1.8) * t) * rng.uniform(0.9, 1.4)
    z = np.empty(n, float); i = 0
    while i < n:
        thick = int(rng.integers(layer[0], layer[1])); j = min(i + thick, n)
        z[i:j] = base[i:j] + rng.normal(0.0, rng.uniform(*rc)) * base[i]; i = j
    for _ in range(int(rng.integers(0, 4))):
        k = int(rng.integers(n//10, n-1)); z[k:] += rng.normal(0, 0.08) * base[k]
    return np.log(np.clip(z, zlo*0.6, zhi*1.2))


def forward_np(logimp, wavelet, snr, rng):
    r = 0.5*np.diff(logimp); r = np.concatenate([r, [0.0]]).astype(np.float32)
    s = np.convolve(r, wavelet, mode="same").astype(np.float32)
    p = np.mean(s**2) + 1e-12
    return (s + rng.normal(0, np.sqrt(p/10**(snr/10.0)), size=s.shape).astype(np.float32)).astype(np.float32)


def band_limit(logimp, dt, flo, fhi):
    nyq = 0.5/dt; sos = butter(3, [max(flo/nyq, 1e-3), min(fhi/nyq, 0.99)], btype="bandpass", output="sos")
    return sosfiltfilt(sos, logimp).astype(np.float32)


def make_target(n, wavelet, dt, band, train_len, rng):
    w = phase_rotate(wavelet, TGT_PHASE)
    X, Zb = [], []
    for _ in range(n):
        li = random_impedance(train_len, rng, TGT_LAYER, TGT_RC)
        X.append(forward_np(li, w, rng.uniform(*TGT_SNR_DB), rng))
        Zb.append(band_limit(li, dt, band[0], band[1]))
    return np.array(X, np.float32), np.array(Zb, np.float32)


def stdz_np(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def pcc_flat(est, truth):
    e, t = stdz_np(est).ravel(), stdz_np(truth).ravel()
    ec, tc = e-e.mean(), t-t.mean()
    return float((ec*tc).sum()/(np.sqrt((ec*ec).sum()*(tc*tc).sum())+1e-12))


def metrics(est, truth):
    e, t = stdz_np(est).ravel(), stdz_np(truth).ravel()
    ec, tc = e-e.mean(), t-t.mean()
    pcc = float((ec*tc).sum()/(np.sqrt((ec*ec).sum()*(tc*tc).sum())+1e-12))
    r2 = 1.0 - np.sum((e-t)**2)/(np.sum((t-t.mean())**2)+1e-12)
    return pcc, r2, float(np.mean((e-t)**2))


def predict(model, X, device):
    model.eval()
    with torch.no_grad():
        x = std_per_trace(torch.from_numpy(X)[:, None, :]).to(device)
        return model(x).cpu().numpy()[:, 0, :]


def train_one(Xs, Zs, recon_X, wavelet, zf_mean, zf_std, cfg, device, w_rec, tag=""):
    set_seed(SEED)
    rng = np.random.default_rng(1)
    model = TCN(cfg["ch"], cfg["levels"]).to(device)
    use_rec = w_rec > 0
    fwd = ForwardModel(wavelet, zf_mean, zf_std, True).to(device) if use_rec else None
    params = list(model.parameters()) + (list(fwd.parameters()) if fwd else [])
    opt = torch.optim.Adam(params, lr=LR); mse = nn.MSELoss()
    Xt = std_per_trace(torch.from_numpy(Xs)[:, None, :]); Zt = torch.from_numpy(Zs)[:, None, :]
    Rt = std_per_trace(torch.from_numpy(recon_X)[:, None, :]) if use_rec else None
    steps = max(1, len(Xs)//BATCH)
    for ep in range(EPOCHS):
        perm = rng.permutation(len(Xs)); run = 0.0
        for st in range(steps):
            bi = perm[st*BATCH:(st+1)*BATCH]
            opt.zero_grad()
            loss = mse(model(Xt[bi].to(device)), Zt[bi].to(device))
            if use_rec:
                ri = rng.integers(0, len(Rt), size=min(BATCH, len(Rt)))
                xr = Rt[ri].to(device)
                loss = loss + w_rec*mse(std_per_trace(fwd(model(xr))), std_per_trace(xr)) + W_PHASE*fwd.phi.pow(2).sum()
            loss.backward(); opt.step(); run += loss.item()
        print(f"    [W_REC={tag}] epoch {ep+1}/{EPOCHS} loss={run/steps:.4f}", flush=True)
    return model, fwd


def field_recon_pcc(model, fwd_eval, lines, device):
    vals = []
    for _, sec in lines:
        ns, ntr = sec.shape
        idx = np.unique(np.linspace(0, ntr-1, min(ntr, FIELD_TRACES_EVAL)).astype(int))
        sub = sec[:, idx].T.astype(np.float32)              # (nsub, ns)
        pn = predict(model, sub, device)
        with torch.no_grad():
            rec = fwd_eval(torch.from_numpy(pn[:, None, :]).to(device)).cpu().numpy()[:, 0, :]
        vals.append(pcc_flat(rec, sub))
    return float(np.mean(vals))


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = get_device(); rng = np.random.default_rng(SEED)
    cfg = json.load(open(CFG_JSON))
    d = np.load(SYNTH_NPZ)
    Xtr = d["X"].astype(np.float32); Zbtr = d["Z_bandlimited"].astype(np.float32)
    wavelet = d["wavelet"].astype(np.float32); dt = float(d["dt"]); band = d["band"].astype(float)
    zf_mean, zf_std = float(cfg["zf_mean"]), float(cfg["zf_std"]); train_len = int(d["train_len"])
    if TRAIN_SUBSET and TRAIN_SUBSET < len(Xtr):
        s = rng.permutation(len(Xtr))[:TRAIN_SUBSET]; Xtr, Zbtr = Xtr[s], Zbtr[s]
    print(f"SWEEP | device={device} | weights={W_REC_LIST} | EPOCHS={EPOCHS} x {len(W_REC_LIST)} models "
          f"| train profiles={len(Xtr)}", flush=True)

    Xtg, Zbtg = make_target(N_TARGET, wavelet, dt, band, train_len, rng)
    perm = rng.permutation(N_TARGET); ntest = N_TARGET // 3
    Xtg_test, Zbtg_test = Xtg[perm[:ntest]], Zbtg[perm[:ntest]]
    Xtg_recon = Xtg[perm[ntest:]]
    truth = Zbtg_test * zf_std + zf_mean

    try:
        lines, _ = read_field_lines(SEGY_FILES); have_field = True
    except SystemExit:
        lines, have_field = None, False
        print("  (real-field SEG-Y not found; field-reconstruction axis skipped)")

    csv_path = os.path.join(OUTPUT_DIR, "sweep_metrics.csv")
    with open(csv_path, "w", newline="") as fh:
        csv.writer(fh).writerow(["W_REC", "target_impedance_PCC", "target_impedance_R2",
                                 "target_impedance_MSE", "field_recon_PCC"])

    rows = []
    for w in W_REC_LIST:
        print(f"  >> training W_REC={w} ...", flush=True)
        model, fwd = train_one(Xtr, Zbtr, Xtg_recon, wavelet, zf_mean, zf_std, cfg, device, w, tag=w)
        pred = predict(model, Xtg_test, device) * zf_std + zf_mean
        imp_pcc, imp_r2, imp_mse = metrics(pred, truth)
        if have_field:
            fwd_eval = fwd if fwd is not None else ForwardModel(wavelet, zf_mean, zf_std, False).to(device)
            frec = field_recon_pcc(model, fwd_eval, lines, device)
        else:
            frec = float("nan")
        rows.append((w, imp_pcc, imp_r2, imp_mse, frec))
        with open(csv_path, "a", newline="") as fh:
            csv.writer(fh).writerow([w, f"{imp_pcc:.4f}", f"{imp_r2:.4f}", f"{imp_mse:.4f}", f"{frec:.4f}"])
        print(f"  W_REC={w}: target impedance PCC={imp_pcc:.3f} R2={imp_r2:.3f} | "
              f"field recon PCC={frec:.3f}  (appended to sweep_metrics.csv)", flush=True)

    ws = [r[0] for r in rows]; imp = [r[1] for r in rows]; fr = [r[4] for r in rows]
    fig, axL = plt.subplots(figsize=(7.2, 5))
    cI, cF = "#2E5496", "#B03A2E"
    axL.plot(ws, imp, "-o", color=cI, lw=2)
    axL.set_xlabel("Reconstruction weight  W_REC")
    axL.set_ylabel("Target-domain impedance PCC (ground truth)", color=cI)
    axL.tick_params(axis="y", labelcolor=cI); axL.grid(alpha=0.3)
    for x_, y_ in zip(ws, imp):
        axL.annotate(f"{y_:.3f}", (x_, y_), textcoords="offset points", xytext=(0, 8), color=cI, fontsize=8, ha="center")
    if have_field and not all(np.isnan(fr)):
        axR = axL.twinx()
        axR.plot(ws, fr, "-s", color=cF, lw=2)
        axR.set_ylabel("Real-field reconstruction PCC", color=cF)
        axR.tick_params(axis="y", labelcolor=cF)
        for x_, y_ in zip(ws, fr):
            axR.annotate(f"{y_:.3f}", (x_, y_), textcoords="offset points", xytext=(0, -14), color=cF, fontsize=8, ha="center")
    axL.set_title("Reconstruction-weight trade-off\n(impedance accuracy vs trace fit)")
    fig.tight_layout(); fig.savefig(os.path.join(OUTPUT_DIR, "sweep_curve.png"), dpi=130); plt.close(fig)

    # plain-language verdict
    base = rows[0][1]
    best_w = max(rows, key=lambda r: r[1])[0]
    print("\n  VERDICT:")
    print(f"    supervised-only (W_REC=0) target impedance PCC = {base:.3f}")
    drops = [(r[0], r[1]-base) for r in rows if r[0] > 0]
    if all(dr < -0.01 for _, dr in drops):
        print("    every nonzero weight REDUCED impedance accuracy -> reframe around the supervised method;")
        print("    present reconstruction as data-fit/wavelet-phase only, shown not to help impedance here.")
    elif any(abs(dr) <= 0.01 for _, dr in drops):
        print("    a small weight is ~neutral on impedance while improving field fit -> the semi-supervised")
        print("    method survives with modest claims; report the trade-off curve honestly.")
    print(f"    (best impedance accuracy at W_REC={best_w}.)")
    print("\n  [saved] sweep_metrics.csv, sweep_curve.png")


if __name__ == "__main__":
    main()