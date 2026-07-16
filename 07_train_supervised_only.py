"""
07_train_supervised_only.py
-------------------------------------------------------------------------------
Trains the PRIMARY (recommended) model: the domain-randomized CNN supervised on
synthetic labels ALONE - no field reconstruction loss, no lateral TV. Per the
ablation (Section 4.7) this is the more impedance-faithful model; it fits the
field traces less well (reconstruction ~0.79 vs ~0.99) precisely because it
optimizes impedance, not trace fit.

This is faster than 02 (no field passes, no forward operator in the loss). It
saves a checkpoint compatible with 03/04, so you can regenerate the field figures
and the benchmark with the supervised-only model:

  1. python 07_train_supervised_only.py        -> inversion_model_supervised.pt
  2. in 03_apply_to_field.py and 04_benchmark_synthetic.py, change the model path
     from "inversion_model.pt" to "inversion_model_supervised.pt"
  3. re-run 03 and 04; upload the new field figures + field_report.txt and the new
     benchmark_metrics.csv / figures.
  4. KEEP the original inversion_model.pt (the full model) - the ablation scripts
     05/06 still use it as the reconstruction-augmented model.

Outputs (outputs_inv/): inversion_model_supervised.pt
-------------------------------------------------------------------------------
"""
import os, json
import numpy as np
import torch
import torch.nn as nn

from inv_common import OUTPUT_DIR, set_seed, get_device, std_per_trace, TCN, ForwardModel

SYNTH_NPZ = os.path.join(OUTPUT_DIR, "synthetic_train.npz")
CFG_JSON  = os.path.join(OUTPUT_DIR, "train_config.json")
OUT_MODEL = os.path.join(OUTPUT_DIR, "inversion_model_supervised.pt")

EPOCHS   = 40            # same as the full model for a fair comparison; reduce to taste
BATCH    = 32
LR       = 1e-3
VAL_FRAC = 0.1
SEED     = 7             # matches 02 so the supervised branch sees the same setup


def main():
    device = get_device(); set_seed(SEED)
    cfg = json.load(open(CFG_JSON))
    d = np.load(SYNTH_NPZ)
    X = d["X"].astype(np.float32); Z = d["Z_bandlimited"].astype(np.float32)
    wavelet = d["wavelet"].astype(np.float32)
    zf_mean, zf_std = float(cfg["zf_mean"]), float(cfg["zf_std"])

    n = len(X); nval = max(1, int(n * VAL_FRAC))
    rng = np.random.default_rng(SEED); perm = rng.permutation(n)
    vi, ti = perm[:nval], perm[nval:]
    Xt = std_per_trace(torch.from_numpy(X)[:, None, :])
    Zt = torch.from_numpy(Z)[:, None, :]

    model = TCN(cfg["ch"], cfg["levels"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR); mse = nn.MSELoss()
    steps = max(1, len(ti) // BATCH)
    print(f"SUPERVISED-ONLY training | device={device} | {n} profiles | {EPOCHS} epochs")

    best = -1.0
    for ep in range(EPOCHS):
        model.train(); rng.shuffle(ti); run = 0.0
        for st in range(steps):
            bi = ti[st*BATCH:(st+1)*BATCH]
            opt.zero_grad()
            loss = mse(model(Xt[bi].to(device)), Zt[bi].to(device))
            loss.backward(); opt.step(); run += loss.item()
        model.eval()
        with torch.no_grad():
            pv = model(Xt[vi].to(device)).cpu().numpy()[:, 0, :]
        tv = Z[vi]
        e = pv - pv.mean(1, keepdims=True); t = tv - tv.mean(1, keepdims=True)
        pcc = float((e*t).sum() / (np.sqrt((e*e).sum()*(t*t).sum()) + 1e-12))
        if pcc > best:
            best = pcc
            fwd = ForwardModel(wavelet, zf_mean, zf_std, cfg.get("learnable_phase", True)).to(device)
            torch.save({"model": model.state_dict(), "fwd": fwd.state_dict()}, OUT_MODEL)
        if ep == 0 or (ep+1) % 5 == 0 or ep == EPOCHS-1:
            print(f"  epoch {ep+1}/{EPOCHS}  sup-loss={run/steps:.4f}  val PCC={pcc:.4f}")

    print(f"  [saved] {OUT_MODEL}  (best val PCC={best:.4f})")
    print("  Next: point the model path in 03 and 04 at this file, re-run them, and upload the")
    print("  supervised-only field figures + field_report.txt and the benchmark outputs.")
    print("  Keep the original inversion_model.pt for the ablation scripts 05/06.")


if __name__ == "__main__":
    main()
