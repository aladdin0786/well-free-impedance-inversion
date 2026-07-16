"""
03_apply_to_field.py
-------------------------------------------------------------------------------
STAGE 3a: apply the trained network to the field lines and assess quality WITHOUT
labels (there are none).

Produces, per line:
  * relative band-limited impedance section (the inversion result),
  * a reconstructed seismic section (forward-modeled from the inversion) and the
    data residual -> a self-consistency quality measure,
  * lateral coherence of the inversion (adjacent-trace correlation).

And across lines (the parallel lines should image consistent geology):
  * the four inverted sections side by side,
  * the mean impedance-vs-time profiles overlaid + a pairwise correlation matrix.

Honesty: the field output is RELATIVE / band-limited impedance, not absolute and
not calibrated. With no wells, there is no accuracy number; quality is shown by
reconstruction consistency and cross-line agreement. The absolute line spacing is
unknown, so cross-line agreement is structural, not distance-weighted.
-------------------------------------------------------------------------------
"""
import os, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from inv_common import (OUTPUT_DIR, get_device, std_per_trace, TCN, ForwardModel,
                        read_field_lines)

# ============================ USER CONFIG ====================================
SEGY_FILES = ["my_data_1.sgy", "my_data_2.sgy", "my_data_3.sgy", "my_data_4.sgy"]
MODEL_PT   = os.path.join(OUTPUT_DIR, "inversion_model_supervised.pt")
MODEL_FALLBACK = os.path.join(OUTPUT_DIR, "inversion_model.pt")
SYNTH_NPZ  = os.path.join(OUTPUT_DIR, "synthetic_train.npz")
CFG_JSON   = os.path.join(OUTPUT_DIR, "train_config.json")
PRED_BATCH = 32
# ============================================================================


def predict_section(model, sec, device, batch):
    """sec: (ns, ntr) -> normalized band-limited log-imp (ns, ntr)."""
    ns, ntr = sec.shape
    out = np.empty((ns, ntr), np.float32)
    model.eval()
    with torch.no_grad():
        for s in range(0, ntr, batch):
            x = torch.from_numpy(sec[:, s:s+batch].T[:, None, :].astype(np.float32))
            x = std_per_trace(x).to(device)
            p = model(x).cpu().numpy()[:, 0, :]      # (b, ns)
            out[:, s:s+batch] = p.T
    return out


def lateral_coherence(imp):
    """Mean Pearson correlation between adjacent traces (columns)."""
    a = imp - imp.mean(0, keepdims=True)
    s = a.std(0) + 1e-9
    c = np.sum(a[:, :-1] * a[:, 1:], 0) / (s[:-1] * s[1:] * imp.shape[0])
    return float(np.mean(c))


def pcc(a, b):
    a = a.ravel() - a.mean(); b = b.ravel() - b.mean()
    return float((a*b).sum() / (np.sqrt((a*a).sum()*(b*b).sum()) + 1e-12))


def show3(seis, imp, recon, dt, title, path):
    fig, ax = plt.subplots(1, 3, figsize=(15, 6), constrained_layout=True)
    ext = [0, seis.shape[1], seis.shape[0]*dt, 0]
    lo, hi = np.percentile(seis, [2, 98])
    ax[0].imshow(seis, cmap="seismic", aspect="auto", extent=ext, vmin=lo, vmax=hi,
                 interpolation="nearest"); ax[0].set_title("Real seismic")
    r = imp - imp.mean()
    il, ih = np.percentile(r, [2, 98])
    ax[1].imshow(r, cmap="RdBu_r", aspect="auto", extent=ext, vmin=il, vmax=ih,
                 interpolation="nearest"); ax[1].set_title("Inverted relative impedance (band-limited)")
    rl, rh = np.percentile(recon, [2, 98])
    ax[2].imshow(recon, cmap="seismic", aspect="auto", extent=ext, vmin=rl, vmax=rh,
                 interpolation="nearest"); ax[2].set_title("Reconstructed seismic")
    for a in ax: a.set_xlabel("Trace"); a.set_ylabel("Time (s)")
    fig.suptitle(title)
    fig.savefig(path, dpi=130); plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = get_device()
    cfg = json.load(open(CFG_JSON))
    d = np.load(SYNTH_NPZ)
    wavelet = d["wavelet"].astype(np.float32)
    zf_mean, zf_std = float(cfg["zf_mean"]), float(cfg["zf_std"])
    print(f"STAGE 3a | field application on device={device}")

    model = TCN(cfg["ch"], cfg["levels"]).to(device)
    fwd = ForwardModel(wavelet, zf_mean, zf_std, cfg["learnable_phase"]).to(device)
    model_path = MODEL_PT if os.path.exists(MODEL_PT) else MODEL_FALLBACK
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Missing checkpoint. Expected '{MODEL_PT}' or fallback '{MODEL_FALLBACK}'. "
            "Run 02_train_inversion.py or 07_train_supervised_only.py first."
        )
    print(f"  loading checkpoint: {model_path}")
    ck = torch.load(model_path, map_location=device)
    model.load_state_dict(ck["model"]); fwd.load_state_dict(ck["fwd"])

    lines, dt = read_field_lines(SEGY_FILES)
    report, imps, means = [], {}, {}
    def log(s): print(s); report.append(s)

    log("\n  per-line quality (no labels; self-consistency):")
    for name, sec in lines:
        pred_n = predict_section(model, sec, device, PRED_BATCH)       # normalized
        imp = pred_n * zf_std + zf_mean                                # rel. log-imp
        imps[name] = imp
        # reconstruction (forward-model the inversion) and residual vs real
        with torch.no_grad():
            rec = fwd(torch.from_numpy(pred_n.T[:, None, :]).to(device)).cpu().numpy()[:, 0, :].T
        seis_std = (sec - sec.mean(0)) / (sec.std(0) + 1e-9)
        rec_std = (rec - rec.mean(0)) / (rec.std(0) + 1e-9)
        recon_pcc = pcc(rec_std, seis_std)
        coh = lateral_coherence(imp)
        means[name] = imp.mean(1)                                      # mean impedance(t)
        np.save(os.path.join(OUTPUT_DIR, f"{name}_inverted_impedance.npy"), imp.astype(np.float32))
        show3(sec, imp, rec, dt, f"{name} - inversion", os.path.join(OUTPUT_DIR, f"{name}_inversion.png"))
        log(f"    {name}: reconstruction PCC={recon_pcc:.3f} | lateral coherence={coh:.3f} "
            f"| section {sec.shape[0]}x{sec.shape[1]}")

    # ---- cross-line continuity ----
    names = [n for n, _ in lines]
    # side-by-side inverted sections
    k = len(names)
    fig, ax = plt.subplots(1, k, figsize=(4.2*k, 6), constrained_layout=True)
    if k == 1: ax = [ax]
    for i, n in enumerate(names):
        r = imps[n] - imps[n].mean()
        il, ih = np.percentile(r, [2, 98])
        ax[i].imshow(r, cmap="RdBu_r", aspect="auto",
                     extent=[0, r.shape[1], r.shape[0]*dt, 0], vmin=il, vmax=ih,
                     interpolation="nearest")
        ax[i].set_title(n); ax[i].set_xlabel("Trace")
        if i == 0: ax[i].set_ylabel("Time (s)")
    fig.suptitle("Inverted relative impedance across the parallel lines (structural continuity)")
    fig.savefig(os.path.join(OUTPUT_DIR, "crossline_sections.png"), dpi=130); plt.close(fig)

    # ---- alignment-free cross-line consistency ----
    # The lines are parallel but absolute spacing is unknown and the structure
    # varies laterally, so trace-by-trace / mean-profile comparison is NOT
    # meaningful (it needs spatial alignment we do not have). We instead compare
    # ALIGNMENT-FREE signatures that consistent imaging of the same stratigraphy
    # should preserve: the impedance value DISTRIBUTION and the vertical
    # (stratigraphic) amplitude SPECTRUM.
    def hist_sig(imp, nb=128):
        z = (imp - imp.mean()) / (imp.std() + 1e-9)
        h, _ = np.histogram(z.ravel(), bins=nb, range=(-4, 4), density=True)
        return h.astype(np.float64)

    def vspec(imp):
        a = imp - imp.mean(0, keepdims=True)
        A = np.abs(np.fft.rfft(a * np.hanning(imp.shape[0])[:, None], axis=0)).mean(1)
        return (A / (A.sum() + 1e-12)).astype(np.float64)

    Hs = {n: hist_sig(imps[n]) for n in names}
    Vs = {n: vspec(imps[n]) for n in names}
    nmin = min(imps[n].shape[0] for n in names)
    fv = np.fft.rfftfreq(nmin, d=dt)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    zb = np.linspace(-4, 4, len(next(iter(Hs.values()))))
    for n in names:
        ax[0].plot(zb, Hs[n], label=n)
    ax[0].set_title("Impedance value distribution (standardized)")
    ax[0].set_xlabel("std. impedance"); ax[0].set_ylabel("density"); ax[0].legend(fontsize=8)
    L2 = min(len(Vs[n]) for n in names)
    for n in names:
        ax[1].plot(fv[:L2], Vs[n][:L2], label=n)
    ax[1].set_xlim(0, 60); ax[1].set_xlabel("Frequency (Hz)")
    ax[1].set_title("Vertical (stratigraphic) amplitude spectrum")
    fig.suptitle("Alignment-free cross-line consistency signatures")
    fig.savefig(os.path.join(OUTPUT_DIR, "crossline_signatures.png"), dpi=130); plt.close(fig)

    def offdiag_mean(D):
        vals = []
        for i in range(k):
            for j in range(i+1, k):
                a, b = D[names[i]], D[names[j]]; L3 = min(len(a), len(b))
                vals.append(pcc(a[:L3], b[:L3]))
        return float(np.mean(vals)) if vals else 1.0

    log("\n  cross-line consistency (alignment-free; same stratigraphy -> similar signatures):")
    log(f"    impedance value-distribution correlation (mean of pairs): {offdiag_mean(Hs):.3f}")
    log(f"    vertical spectral-signature correlation (mean of pairs):  {offdiag_mean(Vs):.3f}")
    log("    within-line lateral coherence: "
        + ", ".join(f"{n}={lateral_coherence(imps[n]):.3f}" for n in names))
    with open(os.path.join(OUTPUT_DIR, "crossline_consistency.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["pair", "distribution_corr", "spectrum_corr"])
        for i in range(k):
            for j in range(i+1, k):
                a, b = Hs[names[i]], Hs[names[j]]
                va, vb = Vs[names[i]], Vs[names[j]]; Lv = min(len(va), len(vb))
                w.writerow([f"{names[i]}|{names[j]}", f"{pcc(a, b):.3f}",
                            f"{pcc(va[:Lv], vb[:Lv]):.3f}"])

    # secondary (weak) mean-profile figure, kept but explicitly flagged
    L = min(len(means[n]) for n in names); t = np.arange(L) * dt
    plt.figure(figsize=(6, 7))
    for n in names:
        m = means[n][:L] - means[n][:L].mean(); plt.plot(m, t, label=n)
    plt.gca().invert_yaxis(); plt.xlabel("Mean relative impedance (weak metric)")
    plt.ylabel("Time (s)"); plt.legend(fontsize=8); plt.grid(alpha=0.3)
    plt.title("Mean impedance-time profile\n(laterally varying structure -> differences are expected)")
    plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR, "crossline_mean_profiles.png"), dpi=130); plt.close()
    with open(os.path.join(OUTPUT_DIR, "field_report.txt"), "w") as fh:
        fh.write("\n".join(report))

    log("\n  [saved] *_inverted_impedance.npy, *_inversion.png, crossline_sections.png,")
    log("          crossline_signatures.png, crossline_consistency.csv, "
        "crossline_mean_profiles.png, field_report.txt")
    log("  NOTE: relative/band-limited impedance; quality = reconstruction consistency + "
        "cross-line agreement, NOT calibrated accuracy.")


if __name__ == "__main__":
    main()
