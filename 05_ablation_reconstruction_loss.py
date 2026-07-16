"""
05_ablation_reconstruction_loss.py
-------------------------------------------------------------------------------
ABLATION: does the field physics-reconstruction loss actually help, or is the
result carried entirely by supervised training on synthetic labels?

A fair test must avoid the tautology "adding a reconstruction loss improves
reconstruction". So we measure IMPEDANCE ACCURACY on an unseen, domain-shifted
target where ground truth exists:

  * Training domain  = the Stage-1 synthetic set (synthetic_train.npz).
  * Target domain    = a freshly generated synthetic set with DIFFERENT geology
                       (thinner layers, stronger contrasts), MORE noise, and a
                       ROTATED wavelet phase. This stands in for the synthetic->
                       real domain gap, but has known band-limited impedance.

  Model A (ablated) : supervised on the training domain only.
  Model B (full)    : supervised on the training domain + physics-reconstruction
                      loss on the UNLABELED target traces.

  Both are evaluated on held-out target impedance (labels never used in training).
  If B > A there, the reconstruction loss genuinely adapts the network to a domain
  its supervised prior does not cover -- exactly the synthetic->field situation.

Supporting check on the real field: the deployed full model vs a supervised-only
model, compared by real-trace reconstruction (same forward operator for both, so
the difference reflects the impedance estimate). This is consistent-with, not the
headline (real traces have no impedance ground truth).

Outputs (outputs_inv/):
  ablation_metrics.csv, ablation_panel.png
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
SYNTH_NPZ = os.path.join(OUTPUT_DIR, "synthetic_train.npz")
MODEL_PT  = os.path.join(OUTPUT_DIR, "inversion_model.pt")     # deployed full model
CFG_JSON  = os.path.join(OUTPUT_DIR, "train_config.json")
SEGY_FILES = ["my_data_1.sgy", "my_data_2.sgy", "my_data_3.sgy", "my_data_4.sgy"]

EPOCHS   = 30           # per model (two models trained); set ~40 to match the deployed model, or reduce for a quick look
BATCH    = 32
LR       = 1e-3
N_TARGET = 1500         # domain-shifted target profiles (with known labels)
W_REC    = 1.0
W_PHASE  = 1e-3
SEED     = 11

# domain shift applied to the TARGET (different from the training prior)
TGT_LAYER   = (5, 45)        # thinner layers than training (8,110)
TGT_RC      = (0.06, 0.18)   # stronger contrasts than training (0.03,0.12)
TGT_SNR_DB  = (4.0, 16.0)    # noisier than training (6,30)
TGT_PHASE   = 0.5            # wavelet phase rotation (rad) -> wavelet mismatch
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
        thick = int(rng.integers(layer[0], layer[1]))
        j = min(i + thick, n)
        z[i:j] = base[i:j] + rng.normal(0.0, rng.uniform(*rc)) * base[i]
        i = j
    for _ in range(int(rng.integers(0, 4))):
        k = int(rng.integers(n//10, n-1)); z[k:] += rng.normal(0, 0.08) * base[k]
    return np.log(np.clip(z, zlo*0.6, zhi*1.2))


def forward_np(logimp, wavelet, snr, rng):
    r = 0.5*np.diff(logimp); r = np.concatenate([r, [0.0]]).astype(np.float32)
    s = np.convolve(r, wavelet, mode="same").astype(np.float32)
    p = np.mean(s**2) + 1e-12
    s = s + rng.normal(0, np.sqrt(p / 10**(snr/10.0)), size=s.shape).astype(np.float32)
    return s


def band_limit(logimp, dt, flo, fhi):
    nyq = 0.5/dt; sos = butter(3, [max(flo/nyq,1e-3), min(fhi/nyq,0.99)], btype="bandpass", output="sos")
    return sosfiltfilt(sos, logimp).astype(np.float32)


def make_target(n, wavelet, dt, band, rng):
    w = phase_rotate(wavelet, TGT_PHASE)
    X, Zb = [], []
    for _ in range(n):
        li = random_impedance(TRAIN_LEN, rng, TGT_LAYER, TGT_RC)
        X.append(forward_np(li, w, rng.uniform(*TGT_SNR_DB), rng))
        Zb.append(band_limit(li, dt, band[0], band[1]))
    return np.array(X, np.float32), np.array(Zb, np.float32)


def metrics(est, truth):
    e = std_per_trace(torch.tensor(est[:, None, :])).numpy()[:, 0, :].ravel()
    t = std_per_trace(torch.tensor(truth[:, None, :])).numpy()[:, 0, :].ravel()
    ec, tc = e-e.mean(), t-t.mean()
    pcc = float((ec*tc).sum()/(np.sqrt((ec*ec).sum()*(tc*tc).sum())+1e-12))
    r2 = 1.0 - np.sum((e-t)**2)/(np.sum((t-t.mean())**2)+1e-12)
    return pcc, r2, float(np.mean((e-t)**2))


def train_model(Xs, Zs, recon_X, wavelet, zf_mean, zf_std, cfg, device, rng, use_recon, tag):
    set_seed(SEED)
    model = TCN(cfg["ch"], cfg["levels"]).to(device)
    fwd = ForwardModel(wavelet, zf_mean, zf_std, True).to(device) if use_recon else None
    params = list(model.parameters()) + (list(fwd.parameters()) if fwd else [])
    opt = torch.optim.Adam(params, lr=LR); mse = nn.MSELoss()
    Xt = std_per_trace(torch.from_numpy(Xs)[:, None, :])
    Zt = torch.from_numpy(Zs)[:, None, :]
    Rt = std_per_trace(torch.from_numpy(recon_X)[:, None, :]) if use_recon else None
    steps = max(1, len(Xs)//BATCH)
    for ep in range(EPOCHS):
        perm = rng.permutation(len(Xs))
        run = 0.0
        for st in range(steps):
            bi = perm[st*BATCH:(st+1)*BATCH]
            xs = Xt[bi].to(device); ys = Zt[bi].to(device)
            opt.zero_grad()
            loss = mse(model(xs), ys)
            if use_recon:
                ri = rng.integers(0, len(Rt), size=min(BATCH, len(Rt)))
                xr = Rt[ri].to(device)
                rec = fwd(model(xr))
                loss = loss + W_REC*mse(std_per_trace(rec), std_per_trace(xr)) + W_PHASE*fwd.phi.pow(2).sum()
            loss.backward(); opt.step(); run += loss.item()
        if ep == 0 or (ep+1) % 10 == 0 or ep == EPOCHS-1:
            print(f"    [{tag}] epoch {ep+1}/{EPOCHS} loss={run/steps:.4f}")
    return model, fwd


def predict(model, X, device):
    model.eval()
    with torch.no_grad():
        x = std_per_trace(torch.from_numpy(X)[:, None, :]).to(device)
        return model(x).cpu().numpy()[:, 0, :]


def main():
    global TRAIN_LEN
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = get_device(); rng = np.random.default_rng(SEED)
    cfg = json.load(open(CFG_JSON))
    d = np.load(SYNTH_NPZ)
    Xtr = d["X"].astype(np.float32); Zbtr = d["Z_bandlimited"].astype(np.float32)
    wavelet = d["wavelet"].astype(np.float32); dt = float(d["dt"]); band = d["band"].astype(float)
    zf_mean, zf_std = float(cfg["zf_mean"]), float(cfg["zf_std"])
    TRAIN_LEN = int(d["train_len"])
    print(f"ABLATION | device={device} | training domain {Xtr.shape}, EPOCHS={EPOCHS} x 2 models")

    # ---- domain-shifted target with known labels ----
    Xtg, Zbtg = make_target(N_TARGET, wavelet, dt, band, rng)
    ntest = N_TARGET // 3
    perm = rng.permutation(N_TARGET)
    te, rec = perm[:ntest], perm[ntest:]           # test (labelled eval) / recon (unlabelled)
    Xtg_test, Zbtg_test = Xtg[te], Zbtg[te]
    Xtg_recon = Xtg[rec]
    print(f"  target domain: {N_TARGET} profiles (recon {len(rec)} unlabeled, test {len(te)} for eval)")

    # ---- Model A: supervised only ; Model B: supervised + reconstruction on target ----
    print("  training Model A (supervised-only)…")
    A, _ = train_model(Xtr, Zbtr, None, wavelet, zf_mean, zf_std, cfg, device, np.random.default_rng(1), False, "A sup-only")
    print("  training Model B (supervised + field-reconstruction)…")
    B, _ = train_model(Xtr, Zbtr, Xtg_recon, wavelet, zf_mean, zf_std, cfg, device, np.random.default_rng(1), True, "B full")

    predA = predict(A, Xtg_test, device) * zf_std + zf_mean
    predB = predict(B, Xtg_test, device) * zf_std + zf_mean
    truth = Zbtg_test * zf_std + zf_mean
    pA = metrics(predA, truth); pB = metrics(predB, truth)
    print(f"\n  TARGET-DOMAIN IMPEDANCE ACCURACY (ground-truthed):")
    print(f"    Supervised-only          PCC={pA[0]:.3f} R2={pA[1]:.3f} MSE={pA[2]:.3f}")
    print(f"    Supervised+reconstruction PCC={pB[0]:.3f} R2={pB[1]:.3f} MSE={pB[2]:.3f}")
    print(f"    -> reconstruction loss change in PCC: {pB[0]-pA[0]:+.3f}")

    # ---- supporting: real-field reconstruction, deployed full vs supervised-only ----
    field_rows = None
    try:
        lines, dtf = read_field_lines(SEGY_FILES)
        dep = TCN(cfg["ch"], cfg["levels"]).to(device)
        depf = ForwardModel(wavelet, zf_mean, zf_std, cfg["learnable_phase"]).to(device)
        ck = torch.load(MODEL_PT, map_location=device)
        dep.load_state_dict(ck["model"]); depf.load_state_dict(ck["fwd"])
        def field_recon_pcc(model):
            vals = []
            for _, sec in lines:
                pn = predict(model, sec.T.astype(np.float32), device)        # (ntr, ns)
                with torch.no_grad():
                    rec = depf(torch.from_numpy(pn[:, None, :]).to(device)).cpu().numpy()[:, 0, :]
                seis = sec.T
                s = (seis - seis.mean(1, keepdims=True))/(seis.std(1, keepdims=True)+1e-9)
                r = (rec - rec.mean(1, keepdims=True))/(rec.std(1, keepdims=True)+1e-9)
                vals.append(float(np.mean(np.sum(s*r, 1)/s.shape[1])))
            return float(np.mean(vals))
        rcA = field_recon_pcc(A); rcDep = field_recon_pcc(dep)
        print(f"\n  REAL-FIELD RECONSTRUCTION (supporting; same forward operator for both):")
        print(f"    Supervised-only   recon PCC={rcA:.3f}")
        print(f"    Full (deployed)   recon PCC={rcDep:.3f}")
        field_rows = (rcA, rcDep)
    except SystemExit:
        print("\n  (real-field SEG-Y not found; skipping the supporting field comparison)")

    # ---- save ----
    with open(os.path.join(OUTPUT_DIR, "ablation_metrics.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["experiment", "metric", "supervised_only", "supervised_plus_reconstruction"])
        w.writerow(["target-domain impedance (ground-truthed)", "PCC", f"{pA[0]:.4f}", f"{pB[0]:.4f}"])
        w.writerow(["target-domain impedance (ground-truthed)", "R2", f"{pA[1]:.4f}", f"{pB[1]:.4f}"])
        w.writerow(["target-domain impedance (ground-truthed)", "MSE", f"{pA[2]:.4f}", f"{pB[2]:.4f}"])
        if field_rows:
            w.writerow(["real-field reconstruction (supporting)", "PCC", f"{field_rows[0]:.4f}", f"{field_rows[1]:.4f}"])

    # ---- figure ----
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    groups, av, bv = ["Target impedance\n(PCC, ground truth)"], [pA[0]], [pB[0]]
    if field_rows:
        groups.append("Real-field recon\n(PCC)"); av.append(field_rows[0]); bv.append(field_rows[1])
    x = np.arange(len(groups)); wbar = 0.36
    ax[0].bar(x-wbar/2, av, wbar, label="Supervised-only (ablated)", color="#B0B0B0")
    ax[0].bar(x+wbar/2, bv, wbar, label="Supervised + reconstruction (full)", color="#2E5496")
    for xi, (a_, b_) in enumerate(zip(av, bv)):
        ax[0].text(xi-wbar/2, a_+0.005, f"{a_:.3f}", ha="center", va="bottom", fontsize=9)
        ax[0].text(xi+wbar/2, b_+0.005, f"{b_:.3f}", ha="center", va="bottom", fontsize=9)
    ax[0].set_xticks(x); ax[0].set_xticklabels(groups); ax[0].set_ylabel("Pearson correlation")
    ax[0].set_ylim(0, 1.02); ax[0].set_title("Effect of the field-reconstruction loss"); ax[0].legend(fontsize=8)

    tt = np.arange(TRAIN_LEN) * dt
    for k in range(3):
        off = k*4.0
        ax[1].plot(std_per_trace(torch.tensor(truth[k:k+1, None, :])).numpy()[0,0]+off, tt, "k", lw=2, label="true" if k==0 else None)
        ax[1].plot(std_per_trace(torch.tensor(predA[k:k+1, None, :])).numpy()[0,0]+off, tt, "#B0B0B0", lw=1.0, label="sup-only" if k==0 else None)
        ax[1].plot(std_per_trace(torch.tensor(predB[k:k+1, None, :])).numpy()[0,0]+off, tt, "#2E5496", lw=1.0, label="full" if k==0 else None)
    ax[1].invert_yaxis(); ax[1].set_xlabel("std. impedance (offset)"); ax[1].set_ylabel("Time (s)")
    ax[1].set_title("Target-domain examples (shifted geology/wavelet/noise)"); ax[1].legend(fontsize=8)
    fig.savefig(os.path.join(OUTPUT_DIR, "ablation_panel.png"), dpi=130); plt.close(fig)

    print("\n  [saved] ablation_metrics.csv, ablation_panel.png")
    print("  Interpretation: a positive PCC gain on the ground-truthed target domain shows the")
    print("  reconstruction loss adapts the network beyond its synthetic supervised prior.")


if __name__ == "__main__":
    main()
