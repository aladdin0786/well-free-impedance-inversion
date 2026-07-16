"""
02_train_inversion.py
-------------------------------------------------------------------------------
STAGE 2: train the 1D-CNN (TCN) impedance-inversion network.

SEMI-SUPERVISED, two coupled signals sharing one network:
  * SUPERVISED on SYNTHETIC crops (true band-limited log-impedance labels from
    Stage 1)                                        -> teaches realistic impedance.
  * PHYSICS / SELF-SUPERVISED on FIELD crops (no labels): predict impedance,
    forward-model it with the field wavelet, and match the reconstructed trace to
    the real trace                                  -> adapts the network to the
    real wavelet/noise without any wells.
  * LATERAL smoothness on groups of ADJACENT field traces (the reliable
    continuity signal; the lines' absolute spacing is unknown).

This is the no-well analogue of well-anchored semi-supervised inversion: synthetic
labels replace the well labels, and the physics loss does the synthetic->field
adaptation.

Outputs (outputs_inv/):
  inversion_model.pt, train_config.json, training_curves.png,
  synthetic_val_metrics.csv
-------------------------------------------------------------------------------
"""
import os, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from inv_common import (OUTPUT_DIR, set_seed, get_device, std_per_trace,
                        TCN, ForwardModel, read_field_lines, load_synth)

# ============================ USER CONFIG ====================================
SEGY_FILES = ["my_data_1.sgy", "my_data_2.sgy", "my_data_3.sgy", "my_data_4.sgy"]
SYNTH_NPZ  = os.path.join(OUTPUT_DIR, "synthetic_train.npz")

CH, LEVELS = 48, 7           # network width / dilation levels (lightweight)
EPOCHS     = 40
BATCH      = 32              # synthetic crops per step
LR         = 1e-3
VAL_FRAC   = 0.15

W_SUP      = 1.0             # supervised (synthetic) impedance loss weight
W_REC      = 1.0            # physics reconstruction (field) loss weight
W_TV       = 0.05           # lateral smoothness (adjacent field traces) weight
W_PHASE    = 1e-3            # keep the learnable wavelet phase small
GROUP_SIZE = 8              # adjacent field traces per lateral group
N_GROUPS   = 4              # field groups per step (field batch = GROUP_SIZE*N_GROUPS)
LEARNABLE_PHASE = True
SEED       = 7
# ============================================================================


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a*a).sum() * (b*b).sum()) + 1e-12))


def field_crops(lines, crop, n_groups, group, rng):
    """Sample n_groups groups of `group` ADJACENT traces (same time window)."""
    batch = []
    for _ in range(n_groups):
        name, sec = lines[rng.integers(len(lines))]
        ns, ntr = sec.shape
        if ntr < group or ns < crop:
            t0 = 0; s0 = 0; g = min(group, ntr)
        else:
            t0 = rng.integers(0, ntr - group + 1)
            s0 = rng.integers(0, ns - crop + 1)
            g = group
        block = sec[s0:s0+crop, t0:t0+g].T          # (g, crop)
        batch.append(block.astype(np.float32))
    arr = np.concatenate(batch, 0)[:, None, :]      # (n_groups*g, 1, crop)
    return torch.from_numpy(arr)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    set_seed(SEED)
    device = get_device()
    rng = np.random.default_rng(SEED)
    print(f"STAGE 2 | training inversion network on device={device}")

    d = load_synth(SYNTH_NPZ)
    X = d["X"].astype(np.float32)                   # (N, L) normalized traces
    Zb = d["Z_bandlimited"].astype(np.float32)      # (N, L) normalized band-limited log-imp
    dt = float(d["dt"]); crop = int(d["train_len"])
    wavelet = d["wavelet"].astype(np.float32)
    zf_mean, zf_std = float(d["zf_mean"]), float(d["zf_std"])
    N = X.shape[0]
    nval = int(VAL_FRAC * N)
    idx = rng.permutation(N)
    tr_idx, va_idx = idx[nval:], idx[:nval]
    print(f"  synthetic: {N} profiles (train {len(tr_idx)}, val {len(va_idx)}), "
          f"crop={crop}, dt={dt*1000:.2f} ms")

    lines, dt_f = read_field_lines(SEGY_FILES)
    print(f"  field lines: {[n for n,_ in lines]} (dt={dt_f*1000:.2f} ms)")

    # per-trace standardize synthetic INPUT (consistent with field handling)
    Xn = torch.from_numpy(X)[:, None, :]
    Xn = std_per_trace(Xn)
    Zt = torch.from_numpy(Zb)[:, None, :]

    model = TCN(CH, LEVELS).to(device)
    fwd = ForwardModel(wavelet, zf_mean, zf_std, LEARNABLE_PHASE).to(device)
    params = list(model.parameters()) + list(fwd.parameters())
    opt = torch.optim.Adam(params, lr=LR)
    mse = nn.MSELoss()

    steps = max(1, len(tr_idx) // BATCH)
    hist = {"total": [], "sup": [], "rec": [], "tv": [], "val_pcc": [], "val_r2": []}
    best_pcc, best_state = -1.0, None

    for ep in range(1, EPOCHS + 1):
        model.train(); fwd.train()
        perm = rng.permutation(len(tr_idx))
        run = dict(total=0, sup=0, rec=0, tv=0)
        for st in range(steps):
            bi = tr_idx[perm[st*BATCH:(st+1)*BATCH]]
            xs = Xn[bi].to(device); ys = Zt[bi].to(device)
            xf = field_crops(lines, crop, N_GROUPS, GROUP_SIZE, rng)
            xf = std_per_trace(xf).to(device)

            opt.zero_grad()
            # supervised on synthetic
            pred_s = model(xs)
            loss_sup = mse(pred_s, ys)
            # physics reconstruction on field
            pred_f = model(xf)
            rec = fwd(pred_f)
            loss_rec = mse(std_per_trace(rec), std_per_trace(xf))
            # lateral smoothness within adjacent-trace groups
            pf = pred_f.view(N_GROUPS, GROUP_SIZE, -1)
            loss_tv = (pf[:, 1:, :] - pf[:, :-1, :]).abs().mean()
            # wavelet phase regularization
            loss_ph = (fwd.phi.pow(2).sum() if fwd.phi is not None else torch.tensor(0.0, device=device))

            loss = W_SUP*loss_sup + W_REC*loss_rec + W_TV*loss_tv + W_PHASE*loss_ph
            loss.backward(); opt.step()
            run["total"] += loss.item(); run["sup"] += loss_sup.item()
            run["rec"] += loss_rec.item(); run["tv"] += loss_tv.item()

        for k in run: run[k] /= steps
        # ---- synthetic validation (ground truth available) ----
        model.eval()
        with torch.no_grad():
            vp = model(Xn[va_idx].to(device)).cpu().numpy().ravel()
            vt = Zt[va_idx].numpy().ravel()
        pcc = pearson(vp, vt)
        r2 = 1.0 - np.sum((vp-vt)**2)/ (np.sum((vt-vt.mean())**2)+1e-12)
        hist["total"].append(run["total"]); hist["sup"].append(run["sup"])
        hist["rec"].append(run["rec"]); hist["tv"].append(run["tv"])
        hist["val_pcc"].append(pcc); hist["val_r2"].append(r2)
        ph = float(fwd.phi.detach().cpu()) if fwd.phi is not None else 0.0
        print(f"  epoch {ep:02d}/{EPOCHS} | sup={run['sup']:.4f} rec={run['rec']:.4f} "
              f"tv={run['tv']:.4f} | val PCC={pcc:.3f} R2={r2:.3f} | phase={ph:+.3f} rad")
        if pcc >= best_pcc:
            best_pcc = pcc
            best_state = {"model": {k: v.cpu().clone() for k, v in model.state_dict().items()},
                          "fwd": {k: v.cpu().clone() for k, v in fwd.state_dict().items()}}

    torch.save(best_state, os.path.join(OUTPUT_DIR, "inversion_model.pt"))
    cfg = dict(ch=CH, levels=LEVELS, crop=crop, dt_s=dt, epochs=EPOCHS, batch=BATCH,
               lr=LR, w_sup=W_SUP, w_rec=W_REC, w_tv=W_TV, learnable_phase=LEARNABLE_PHASE,
               zf_mean=zf_mean, zf_std=zf_std, seed=SEED,
               best_val_pcc=best_pcc,
               target="band-limited (relative) log-impedance",
               note="metrics below are on SYNTHETIC validation (true labels). Field "
                    "has no labels; it is constrained only by the reconstruction loss.")
    with open(os.path.join(OUTPUT_DIR, "train_config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    with open(os.path.join(OUTPUT_DIR, "synthetic_val_metrics.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["metric", "value", "note"])
        w.writerow(["PCC", f"{hist['val_pcc'][-1]:.4f}", "synthetic val vs true band-limited imp"])
        w.writerow(["R2", f"{hist['val_r2'][-1]:.4f}", "synthetic val"])
        w.writerow(["best_PCC", f"{best_pcc:.4f}", "best epoch"])

    fig, ax = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    ax[0].plot(hist["sup"], label="supervised (synthetic)")
    ax[0].plot(hist["rec"], label="reconstruction (field)")
    ax[0].plot(hist["tv"], label="lateral TV (field)")
    ax[0].set_title("Training losses"); ax[0].set_xlabel("epoch"); ax[0].set_yscale("log"); ax[0].legend()
    ax[1].plot(hist["val_pcc"], label="val PCC"); ax[1].plot(hist["val_r2"], label="val R2")
    ax[1].set_title("Synthetic validation (true labels)"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=130); plt.close(fig)

    print(f"\n  best synthetic val PCC={best_pcc:.3f}")
    print("  [saved] inversion_model.pt, train_config.json, synthetic_val_metrics.csv, "
          "training_curves.png")
    print("  NEXT (Stage 3): apply to the field lines, cross-line continuity check, "
          "and benchmark vs model-based/colored inversion on synthetic.")


if __name__ == "__main__":
    main()
