"""
00_data_diagnostics.py
-------------------------------------------------------------------------------
Answers three questions about a set of post-stack SEG-Y lines, needed before
building a physics-guided 1D-CNN impedance-inversion workflow:

  Q1  Do the lines intersect (grid / tie-points) or are they parallel/separate?
  Q2  What is the sample interval dt and the dominant frequency / bandwidth?
  Q3  Do the files carry stacking/RMS velocities (for a low-frequency model),
      or should we target band-limited (relative) impedance only?

It reads trace headers and a sample of traces, prints explicit answers, and
saves:
  outputs_diag/geometry_map.png
  outputs_diag/amplitude_spectra.png
  outputs_diag/diagnostics_report.txt
  outputs_diag/diagnostics_summary.json

segyio is used if available; a tolerant raw reader is used otherwise.
-------------------------------------------------------------------------------
"""
import os, struct, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

# ============================ USER CONFIG ====================================
SEGY_FILES = ["my_data_1.sgy", "my_data_2.sgy", "my_data_3.sgy", "my_data_4.sgy"]
OUTPUT_DIR = "outputs_diag"
N_SPEC_TRACES = 400          # max traces sampled per line for the spectrum
PARALLEL_ANGLE_DEG = 12.0    # azimuth difference below this = "sub-parallel"
DB_BAND = -6.0               # band edges reported at this level below the peak
DB_BAND_WIDE = -20.0         # also report the wider usable band
VEL_RANGE_MS = (1400.0, 7000.0)    # plausible velocity window (m/s) for header scan
DEFAULT_DT = 0.004
# ============================================================================

VEL_KEYWORDS = ["VELOCITY", "VRMS", "V_RMS", "RMS VEL", "STACKING VEL", "STACK VEL",
                "VINT", "INTERVAL VEL", "NMO", "SEMBLANCE", "DIX", " VEL "]


# --------------------------------------------------------------------------- #
# SEG-Y readers (return a common dict)
# --------------------------------------------------------------------------- #
def _decode_textual(b):
    def score(s):
        if not s:
            return -1.0
        return sum((c.isalnum() or c in " .,:;/-()_#=") for c in s) / len(s)
    best, best_enc, best_score = "", "latin-1", -1.0
    for enc in ("cp037", "cp500", "ascii", "latin-1"):
        try:
            s = b.decode(enc, errors="ignore")
        except Exception:
            continue
        sc = score(s)
        if sc > best_score:
            best, best_enc, best_score = s, enc, sc
    return best, best_enc


def _apply_scalco(coords, scalco):
    coords = coords.astype(float)
    s = np.asarray(scalco, dtype=float)
    out = coords.copy()
    out[s > 0] = coords[s > 0] * s[s > 0]
    out[s < 0] = coords[s < 0] / np.abs(s[s < 0])
    return out


def _raw_textual_header(path):
    with open(path, "rb") as f:
        return f.read(3200)


def read_segyio(path):
    import segyio
    with segyio.open(path, "r", ignore_geometry=True) as f:
        f.mmap()
        ntr = f.tracecount
        ns = len(f.samples)
        try:
            dt = segyio.tools.dt(f) / 1e6
        except Exception:
            dt = DEFAULT_DT
        if not dt or dt <= 0:
            dt = DEFAULT_DT
        A = segyio.TraceField
        def attr(field):
            try:
                return np.asarray(f.attributes(field)[:], dtype=np.int64)
            except Exception:
                return np.zeros(ntr, np.int64)
        d = dict(path=path, ns=ns, dt=float(dt), ntr=ntr,
                 cdp=attr(A.CDP), cdpx=attr(A.CDP_X), cdpy=attr(A.CDP_Y),
                 sx=attr(A.SourceX), sy=attr(A.SourceY),
                 gx=attr(A.GroupX), gy=attr(A.GroupY),
                 inline=attr(A.INLINE_3D), xline=attr(A.CROSSLINE_3D),
                 scalco=attr(A.SourceGroupScalar))
        d["text"], d["text_enc"] = _decode_textual(_raw_textual_header(path))
        idx = np.unique(np.linspace(0, ntr - 1, min(ntr, N_SPEC_TRACES)).astype(int))
        d["sample_idx"] = idx
        d["sample_traces"] = np.stack([f.trace[i] for i in idx]).astype(np.float32)
    return d


def _ibm_to_ieee(u32):
    u32 = u32.astype(np.uint32)
    sign = ((u32 >> 31) & 1).astype(np.float64)
    expo = ((u32 >> 24) & 0x7F).astype(np.float64)
    frac = (u32 & 0x00FFFFFF).astype(np.float64) / float(0x01000000)
    val = (16.0 ** (expo - 64.0)) * frac
    val = np.where(sign > 0, -val, val)
    val[u32 == 0] = 0.0
    return val.astype(np.float32)


def read_raw(path):
    with open(path, "rb") as f:
        text_b = f.read(3200)
        binhdr = f.read(400)
        if len(binhdr) < 400:
            raise RuntimeError("Not a SEG-Y file (header too short).")
        dt_us = struct.unpack(">H", binhdr[16:18])[0]
        ns = struct.unpack(">H", binhdr[20:22])[0]
        fmt = struct.unpack(">H", binhdr[24:26])[0]
        n_ext = struct.unpack(">H", binhdr[304:306])[0]
        ext = 3200 * n_ext if 0 < n_ext < 1000 else 0
        if ext:
            f.read(ext)
        bps = {1: 4, 2: 4, 3: 2, 5: 4}.get(fmt, 4)
        dt = (dt_us / 1e6) if dt_us else DEFAULT_DT
        body = f.read()
    tsize = 240 + ns * bps
    ntr = len(body) // tsize if tsize else 0
    if ntr == 0:
        raise RuntimeError("No traces parsed.")
    def col_i32(off):
        return np.array([struct.unpack(">i", body[i*tsize+off:i*tsize+off+4])[0] for i in range(ntr)], np.int64)
    def col_i16(off):
        return np.array([struct.unpack(">h", body[i*tsize+off:i*tsize+off+2])[0] for i in range(ntr)], np.int64)
    d = dict(path=path, ns=ns, dt=float(dt), ntr=ntr,
             cdp=col_i32(20), cdpx=col_i32(180), cdpy=col_i32(184),
             sx=col_i32(72), sy=col_i32(76), gx=col_i32(80), gy=col_i32(84),
             inline=col_i32(188), xline=col_i32(192), scalco=col_i16(70))
    d["text"], d["text_enc"] = _decode_textual(text_b)
    idx = np.unique(np.linspace(0, ntr - 1, min(ntr, N_SPEC_TRACES)).astype(int))
    samp = np.empty((len(idx), ns), np.float32)
    for k, i in enumerate(idx):
        raw = body[i*tsize+240:i*tsize+240+ns*bps]
        if fmt == 1:
            samp[k] = _ibm_to_ieee(np.frombuffer(raw, dtype=">u4", count=ns))
        elif fmt == 3:
            samp[k] = np.frombuffer(raw, dtype=">i2", count=ns).astype(np.float32)
        elif fmt == 2:
            samp[k] = np.frombuffer(raw, dtype=">i4", count=ns).astype(np.float32)
        else:
            samp[k] = np.frombuffer(raw, dtype=">f4", count=ns).astype(np.float32)
    d["sample_idx"] = idx
    d["sample_traces"] = samp
    return d


def read_line(path):
    try:
        d = read_segyio(path)
        d["reader"] = "segyio"
        return d
    except Exception as e:
        d = read_raw(path)
        d["reader"] = f"raw (segyio failed: {e})"
        return d


# --------------------------------------------------------------------------- #
# Q1  geometry
# --------------------------------------------------------------------------- #
def pick_coords(d):
    """Return (source_name, x, y) using the first populated, varying coordinate set."""
    for name, xx, yy in [("CDP", d["cdpx"], d["cdpy"]),
                         ("GROUP", d["gx"], d["gy"]),
                         ("SOURCE", d["sx"], d["sy"])]:
        x = _apply_scalco(xx, d["scalco"]); y = _apply_scalco(yy, d["scalco"])
        if (np.any(x != 0) or np.any(y != 0)) and (np.ptp(x) > 0 or np.ptp(y) > 0):
            return name, x, y
    return None, None, None


def fit_segment(x, y):
    pts = np.column_stack([x, y]).astype(float)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    dirv = vt[0]
    t = (pts - c) @ dirv
    p0, p1 = c + dirv * t.min(), c + dirv * t.max()
    az = np.degrees(np.arctan2(dirv[1], dirv[0])) % 180.0
    return p0, p1, az, float(np.hypot(*(p1 - p0))), c, dirv


def seg_intersect(p0, p1, q0, q1):
    r, s = p1 - p0, q1 - q0
    rxs = r[0]*s[1] - r[1]*s[0]
    if abs(rxs) < 1e-9:
        return None
    qp = q0 - p0
    t = (qp[0]*s[1] - qp[1]*s[0]) / rxs
    u = (qp[0]*r[1] - qp[1]*r[0]) / rxs
    if -1e-6 <= t <= 1+1e-6 and -1e-6 <= u <= 1+1e-6:
        return p0 + t*r
    return None


def _pt_seg(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / ((ab @ ab) + 1e-12), 0, 1)
    return float(np.hypot(*(p - (a + t*ab))))


def seg_seg_dist(p0, p1, q0, q1):
    if seg_intersect(p0, p1, q0, q1) is not None:
        return 0.0
    return min(_pt_seg(p0, q0, q1), _pt_seg(p1, q0, q1),
               _pt_seg(q0, p0, p1), _pt_seg(q1, p0, p1))


def analyze_geometry(lines):
    geo = {}
    for name, d in lines.items():
        src, x, y = pick_coords(d)
        if src is None:
            geo[name] = dict(has_coords=False)
            continue
        p0, p1, az, length, c, dirv = fit_segment(x, y)
        geo[name] = dict(has_coords=True, source=src, p0=p0, p1=p1, az=az,
                         length=length, c=c, dirv=dirv, x=x, y=y)
    names = [n for n in lines if geo[n].get("has_coords")]
    pairs, n_inter, n_parallel = [], 0, 0
    for i in range(len(names)):
        for j in range(i+1, len(names)):
            a, b = geo[names[i]], geo[names[j]]
            ip = seg_intersect(a["p0"], a["p1"], b["p0"], b["p1"])
            dist = seg_seg_dist(a["p0"], a["p1"], b["p0"], b["p1"])
            dz = abs(a["az"] - b["az"]); dz = min(dz, 180 - dz)
            rel = ("intersecting" if ip is not None
                   else ("sub-parallel" if dz < PARALLEL_ANGLE_DEG else "oblique-separate"))
            if ip is not None: n_inter += 1
            if rel == "sub-parallel": n_parallel += 1
            pairs.append(dict(a=names[i], b=names[j], rel=rel,
                              angle_deg=round(dz, 2), min_dist=round(dist, 2),
                              tie=(None if ip is None else [round(float(ip[0]), 2), round(float(ip[1]), 2)])))
    npair = len(pairs)
    if npair == 0:
        overall = "unknown (no coordinates)"
    elif n_inter == npair:
        overall = "grid (all lines intersect)"
    elif n_inter > 0:
        overall = "partial grid (some lines intersect)"
    elif n_parallel == npair:
        overall = "parallel set (no intersections)"
    else:
        overall = "separate/oblique (no intersections within extent)"

    # ordering + spacing for the parallel case
    spacing_info = None
    if names and "parallel" in overall:
        ref = geo[names[0]]
        normal = np.array([-ref["dirv"][1], ref["dirv"][0]])
        offs = [(n, float((geo[n]["c"] - ref["c"]) @ normal)) for n in names]
        offs.sort(key=lambda t: t[1])
        order = [n for n, _ in offs]
        gaps = [round(offs[k+1][1] - offs[k][1], 2) for k in range(len(offs)-1)]
        spacing_info = dict(order=order, spacings=gaps)
    return geo, pairs, overall, spacing_info


def plot_geometry(geo, pairs, path):
    plt.figure(figsize=(8, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for k, (name, g) in enumerate(geo.items()):
        if not g.get("has_coords"):
            continue
        c = colors[k % 10]
        plt.plot(g["x"], g["y"], ".", ms=3, color=c, alpha=0.5)
        plt.plot([g["p0"][0], g["p1"][0]], [g["p0"][1], g["p1"][1]], "-", color=c, lw=2,
                 label=f"{name} (az {g['az']:.0f}\u00b0)")
        plt.annotate(name, g["p0"], fontsize=9, color=c, weight="bold")
    for p in pairs:
        if p["tie"] is not None:
            plt.plot(p["tie"][0], p["tie"][1], "kx", ms=12, mew=2)
    plt.gca().set_aspect("equal", "box")
    plt.xlabel("X (survey units)"); plt.ylabel("Y (survey units)")
    plt.title("Line geometry (map view) \u2014 X marks line intersections")
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(path, dpi=130); plt.close()


# --------------------------------------------------------------------------- #
# Q2  frequency content
# --------------------------------------------------------------------------- #
def mean_spectrum(sample, dt):
    x = sample.astype(float)
    keep = np.abs(x).sum(1) > 0           # drop dead/zero traces
    x = x[keep] if keep.any() else x
    x = x - x.mean(1, keepdims=True)
    w = np.hanning(x.shape[1])[None, :]
    amp = np.abs(np.fft.rfft(x * w, axis=1)).mean(0)
    f = np.fft.rfftfreq(x.shape[1], d=dt)
    return f, amp


def band_estimate(f, amp, db):
    a = amp.copy(); a[0] = 0.0
    a = uniform_filter1d(a, size=max(3, int(len(a) * 0.01)))
    pk = int(np.argmax(a))
    thr = a[pk] * 10 ** (db / 20.0)
    lo = pk
    while lo > 0 and a[lo] > thr: lo -= 1
    hi = pk
    while hi < len(a) - 1 and a[hi] > thr: hi += 1
    centroid = float(np.sum(f * a) / (np.sum(a) + 1e-12))
    return dict(f_peak=round(float(f[pk]), 2), f_low=round(float(f[lo]), 2),
                f_high=round(float(f[hi]), 2), f_centroid=round(centroid, 2)), a


def plot_spectra(specs, path):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for k, (name, (f, amp, smooth, b6)) in enumerate(specs.items()):
        c = colors[k % 10]
        norm = amp / (amp.max() + 1e-12)
        ax[0].plot(f, norm, color=c, label=f"{name} (peak {b6['f_peak']:.0f} Hz)")
        ax[0].axvspan(b6["f_low"], b6["f_high"], color=c, alpha=0.05)
        db = 20 * np.log10(amp / (amp.max() + 1e-12) + 1e-12)
        ax[1].plot(f, db, color=c)
    fmax = max(b6["f_high"] for _, (_, _, _, b6) in specs.items()) * 2.0
    for a in ax:
        a.set_xlim(0, fmax); a.set_xlabel("Frequency (Hz)"); a.grid(alpha=0.3)
    ax[0].set_ylabel("Normalized amplitude"); ax[0].set_title("Mean amplitude spectrum")
    ax[0].legend(fontsize=8)
    ax[1].set_ylabel("dB"); ax[1].set_ylim(-60, 2); ax[1].axhline(-6, ls="--", c="k", lw=0.8)
    ax[1].set_title("Spectrum (dB);  dashed = -6 dB")
    fig.savefig(path, dpi=130); plt.close(fig)


# --------------------------------------------------------------------------- #
# Q3  velocities
# --------------------------------------------------------------------------- #
def scan_velocity_keywords(text):
    S = text.upper()
    return [k.strip() for k in VEL_KEYWORDS if k in S]


def populated_fields(d):
    out = {}
    for key in ["cdp", "cdpx", "cdpy", "sx", "sy", "gx", "gy", "inline", "xline"]:
        v = d[key]
        out[key] = bool(np.any(v != 0) and np.ptp(v) >= 0)
    return out


def velocity_verdict(lines):
    hits = {n: scan_velocity_keywords(d["text"]) for n, d in lines.items()}
    any_hit = any(len(h) > 0 for h in hits.values())
    return hits, any_hit


# --------------------------------------------------------------------------- #
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    lines, missing = {}, []
    for p in SEGY_FILES:
        name = os.path.splitext(os.path.basename(p))[0]
        if not os.path.exists(p):
            missing.append(p); continue
        try:
            lines[name] = read_line(p)
        except Exception as e:
            print(f"[ERROR] could not read {p}: {e}")
    if not lines:
        raise SystemExit(f"No readable SEG-Y files. Missing: {missing}")

    report = []
    def line(s=""):
        print(s); report.append(s)

    line("=" * 74)
    line("SEG-Y DATA DIAGNOSTICS")
    line("=" * 74)
    for name, d in lines.items():
        line(f"  {name:12s} reader={d['reader']:<22s} traces={d['ntr']:<6d} "
             f"samples={d['ns']:<6d} dt={d['dt']*1000:.3f} ms  "
             f"record={d['ns']*d['dt']:.3f} s")
    if missing:
        line(f"  [note] not found / skipped: {missing}")

    # ----- Q1 -----
    geo, pairs, overall, spacing = analyze_geometry(lines)
    plot_geometry(geo, pairs, os.path.join(OUTPUT_DIR, "geometry_map.png"))
    line("\n" + "-" * 74)
    line("Q1  GEOMETRY  (do lines intersect, or parallel/separate?)")
    line("-" * 74)
    for name, g in geo.items():
        if g.get("has_coords"):
            line(f"  {name:12s} coords={g['source']:<6s} azimuth={g['az']:6.1f}\u00b0 "
                 f"length={g['length']:.1f}  "
                 f"start=({g['p0'][0]:.1f},{g['p0'][1]:.1f}) end=({g['p1'][0]:.1f},{g['p1'][1]:.1f})")
        else:
            line(f"  {name:12s} NO usable coordinates in headers")
    if pairs:
        line("  pairwise:")
        for p in pairs:
            tie = f" tie@({p['tie'][0]},{p['tie'][1]})" if p["tie"] else ""
            line(f"    {p['a']} \u2194 {p['b']}: {p['rel']:<17s} "
                 f"angle={p['angle_deg']:5.1f}\u00b0 min_dist={p['min_dist']:.1f}{tie}")
    if spacing:
        line(f"  order across strike: {' \u2192 '.join(spacing['order'])}")
        line(f"  inter-line spacings: {spacing['spacings']} (survey units)")
    line(f"  >> ANSWER Q1: {overall.upper()}")
    if "parallel" in overall:
        line("     Cross-line validation -> STRUCTURAL CONTINUITY between adjacent "
             "lines (no tie-points to use).")
    elif "grid" in overall:
        line("     Cross-line validation -> TIE-POINT consistency at the intersections.")
    else:
        line("     Cross-line validation -> limited; supply acquisition geometry if coords are missing.")

    # ----- Q2 -----
    specs, q2 = {}, {}
    for name, d in lines.items():
        f, amp = mean_spectrum(d["sample_traces"], d["dt"])
        b6, smooth = band_estimate(f, amp, DB_BAND)
        bw, _ = band_estimate(f, amp, DB_BAND_WIDE)
        specs[name] = (f, amp, smooth, b6)
        q2[name] = dict(dt_ms=round(d["dt"]*1000, 3), nyquist_hz=round(0.5/d["dt"], 1),
                        **b6, f_low_wide=bw["f_low"], f_high_wide=bw["f_high"])
    plot_spectra(specs, os.path.join(OUTPUT_DIR, "amplitude_spectra.png"))
    line("\n" + "-" * 74)
    line("Q2  SAMPLE INTERVAL & FREQUENCY CONTENT")
    line("-" * 74)
    for name, q in q2.items():
        line(f"  {name:12s} dt={q['dt_ms']:.3f} ms (Nyquist {q['nyquist_hz']:.0f} Hz) | "
             f"peak={q['f_peak']:.1f} Hz  centroid={q['f_centroid']:.1f} Hz")
        line(f"               -6 dB band \u2248 [{q['f_low']:.1f}, {q['f_high']:.1f}] Hz | "
             f"-20 dB band \u2248 [{q['f_low_wide']:.1f}, {q['f_high_wide']:.1f}] Hz")
    dts = sorted(set(q["dt_ms"] for q in q2.values()))
    peaks = [q["f_peak"] for q in q2.values()]
    pk_lo, pk_hi = min(peaks), max(peaks)
    line(f"  >> ANSWER Q2: dt = {dts[0] if len(dts)==1 else dts} ms; dominant frequency "
         f"\u2248 {pk_lo:.0f}\u2013{pk_hi:.0f} Hz across lines.")
    line(f"     Recommended synthetic wavelet: Ricker at \u2248{int(round(np.mean(peaks)))} Hz "
         f"(or band-pass matched to the -6 dB band above); set the Marmousi forward dt "
         f"equal to {dts[0] if len(dts)==1 else 'each line\u2019s'} ms.")

    # ----- Q3 -----
    hits, any_hit = velocity_verdict(lines)
    line("\n" + "-" * 74)
    line("Q3  VELOCITIES  (stacking/RMS available for a low-frequency model?)")
    line("-" * 74)
    for name, d in lines.items():
        pf = populated_fields(d)
        present = [k for k, v in pf.items() if v]
        line(f"  {name:12s} textual-header encoding={d['text_enc']:<8s} "
             f"velocity-keyword hits={hits[name] if hits[name] else 'none'}")
        line(f"               populated header fields: {present}")
    line("  Note: standard SEG-Y trace headers have NO dedicated stacking/RMS-velocity "
         "field, and post-stack")
    line("        sections almost never embed velocities \u2014 they are normally a separate "
         "product (velocity")
    line("        SEG-Y volume, or text Vrms(t) per CDP, or stacking-velocity picks).")
    if any_hit:
        line("  >> ANSWER Q3: velocity-related KEYWORDS were found in the textual header(s) "
             "above \u2014 you may")
        line("     have an associated velocity field/file. If you can export Vrms(t) per CDP "
             "(or an interval-")
        line("     velocity volume), we can build a field low-frequency model and target "
             "ABSOLUTE impedance.")
    else:
        line("  >> ANSWER Q3: NO velocity information detected in these files. Two options:")
        line("     (a) if you have a separate stacking/RMS velocity file, share it \u2192 "
             "absolute impedance;")
        line("     (b) otherwise we target BAND-LIMITED (relative) impedance on the field "
             "data (recommended default).")

    # ----- save -----
    summary = dict(
        files={n: dict(ntr=int(d["ntr"]), ns=int(d["ns"]), dt_s=d["dt"], reader=d["reader"])
               for n, d in lines.items()},
        Q1=dict(overall=overall, pairs=pairs, spacing=spacing,
                lines={n: (dict(source=g["source"], azimuth_deg=round(g["az"], 2),
                                length=round(g["length"], 2),
                                start=[round(float(g["p0"][0]), 2), round(float(g["p0"][1]), 2)],
                                end=[round(float(g["p1"][0]), 2), round(float(g["p1"][1]), 2)])
                            if g.get("has_coords") else dict(has_coords=False))
                       for n, g in geo.items()}),
        Q2=q2,
        Q3=dict(keyword_hits=hits, any_velocity_keyword=any_hit))

    line("\n" + "=" * 74)
    line(f"Saved: {OUTPUT_DIR}/geometry_map.png, {OUTPUT_DIR}/amplitude_spectra.png,")
    line(f"       {OUTPUT_DIR}/diagnostics_report.txt, {OUTPUT_DIR}/diagnostics_summary.json")
    line("Send me the report (or the JSON) and I will finalize the inversion design.")
    line("=" * 74)

    with open(os.path.join(OUTPUT_DIR, "diagnostics_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(report))
    with open(os.path.join(OUTPUT_DIR, "diagnostics_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
