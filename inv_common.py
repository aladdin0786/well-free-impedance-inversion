"""
inv_common.py
-------------------------------------------------------------------------------
Shared code for the physics-guided semi-supervised 1D-CNN impedance inversion.
Imported by:
    02_train_inversion.py
    03_apply_and_evaluate.py   (Stage 3)

Defining the network, the differentiable forward operator, the SEG-Y reader and
the normalization in ONE place guarantees training and field application stay
identical (the consistency lesson from earlier stages).

Honesty: the network predicts BAND-LIMITED (relative) log-impedance. With no
wells / low-frequency model, the absolute low-frequency trend is not recoverable
from band-limited data; the reconstruction loss only constrains the seismic band.
-------------------------------------------------------------------------------
"""
import os, struct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import hilbert

OUTPUT_DIR = "outputs_inv"
DEFAULT_DT = 0.003


# --------------------------------------------------------------------------- #
def set_seed(seed=7):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def std_per_trace(x, eps=1e-6):
    """Standardize each trace (last dim) to zero-mean/unit-std. Makes the
    reconstruction loss scale-invariant, so synthetic and (arbitrarily gained)
    field traces are treated identically."""
    m = x.mean(-1, keepdim=True)
    s = x.std(-1, keepdim=True) + eps
    return (x - m) / s


# --------------------------------------------------------------------------- #
# 1D dilated-convolution network (TCN): trace -> band-limited log-impedance
# --------------------------------------------------------------------------- #
class ResBlock(nn.Module):
    def __init__(self, ch, k, d):
        super().__init__()
        p = d * (k - 1) // 2                       # keep length (odd k)
        self.c1 = nn.Conv1d(ch, ch, k, padding=p, dilation=d)
        self.c2 = nn.Conv1d(ch, ch, k, padding=p, dilation=d)
        self.n1 = nn.GroupNorm(8, ch)
        self.n2 = nn.GroupNorm(8, ch)
        self.act = nn.GELU()

    def forward(self, x):
        h = self.act(self.n1(self.c1(x)))
        h = self.act(self.n2(self.c2(h)))
        return x + h


class TCN(nn.Module):
    """Fully-convolutional, length-agnostic: train on crops, apply to full traces."""
    def __init__(self, ch=48, levels=7, k=3):
        super().__init__()
        self.inp = nn.Conv1d(1, ch, 1)
        self.blocks = nn.ModuleList([ResBlock(ch, k, 2 ** i) for i in range(levels)])
        self.out = nn.Conv1d(ch, 1, 1)
        self.ch, self.levels, self.k = ch, levels, k

    def forward(self, x):                          # x: (B,1,L)
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        return self.out(h)                         # (B,1,L) normalized band-limited log-imp


# --------------------------------------------------------------------------- #
# Differentiable forward operator: log-impedance -> reflectivity -> trace
# --------------------------------------------------------------------------- #
class ForwardModel(nn.Module):
    """
    pred (normalized band-limited log-impedance) -> de-normalize -> reflectivity
    r = 0.5 d(lnZ) -> convolve with the field-matched wavelet -> synthetic trace.

    The wavelet amplitude spectrum is fixed (from Stage 1); only a single scalar
    PHASE rotation is learnable, because the field wavelet phase is unknown but a
    free wavelet would let the network/wavelet co-adapt to a degenerate solution.
    """
    def __init__(self, wavelet_np, zf_mean, zf_std, learnable_phase=True):
        super().__init__()
        w0 = np.asarray(wavelet_np, np.float32)
        self.register_buffer("w0", torch.tensor(w0))
        self.register_buffer("w0q", torch.tensor(np.imag(hilbert(w0)).astype(np.float32)))
        self.phi = nn.Parameter(torch.zeros(1)) if learnable_phase else None
        self.register_buffer("zf_mean", torch.tensor(float(zf_mean)))
        self.register_buffer("zf_std", torch.tensor(float(zf_std)))
        self.klen = len(w0)

    def wavelet(self):
        if self.phi is None:
            return self.w0
        return torch.cos(self.phi) * self.w0 + torch.sin(self.phi) * self.w0q

    def forward(self, logimp_norm):                # (B,1,L) -> (B,1,L)
        logimp = logimp_norm * self.zf_std + self.zf_mean
        r = 0.5 * (logimp[:, :, 1:] - logimp[:, :, :-1])
        r = F.pad(r, (0, 1))
        w = self.wavelet().flip(0).view(1, 1, -1)  # flip -> true convolution
        s = F.conv1d(r, w, padding=self.klen // 2)
        return s[:, :, :logimp_norm.shape[-1]]


# --------------------------------------------------------------------------- #
# SEG-Y reading (raw; handles the ProMAX files segyio rejects)
# --------------------------------------------------------------------------- #
def _ibm_to_ieee(u32):
    u32 = u32.astype(np.uint32)
    s = ((u32 >> 31) & 1).astype(np.float64)
    e = ((u32 >> 24) & 0x7F).astype(np.float64)
    f = (u32 & 0x00FFFFFF).astype(np.float64) / float(0x01000000)
    v = (16.0 ** (e - 64.0)) * f
    v = np.where(s > 0, -v, v); v[u32 == 0] = 0.0
    return v.astype(np.float32)


def read_segy_full(path):
    """Return (section[ns, ntr], dt) with section as (time, trace)."""
    with open(path, "rb") as fh:
        fh.read(3200)
        bh = fh.read(400)
        dt_us = struct.unpack(">H", bh[16:18])[0]
        ns = struct.unpack(">H", bh[20:22])[0]
        fmt = struct.unpack(">H", bh[24:26])[0]
        n_ext = struct.unpack(">H", bh[304:306])[0]
        if 0 < n_ext < 1000:
            fh.read(3200 * n_ext)
        body = fh.read()
    bps = {1: 4, 2: 4, 3: 2, 5: 4}.get(fmt, 4)
    dt = (dt_us / 1e6) if dt_us else DEFAULT_DT
    tsize = 240 + ns * bps
    ntr = len(body) // tsize
    out = np.empty((ntr, ns), np.float32)
    for i in range(ntr):
        raw = body[i*tsize+240:i*tsize+240+ns*bps]
        if fmt == 1:
            out[i] = _ibm_to_ieee(np.frombuffer(raw, dtype=">u4", count=ns))
        elif fmt == 3:
            out[i] = np.frombuffer(raw, dtype=">i2", count=ns).astype(np.float32)
        elif fmt == 2:
            out[i] = np.frombuffer(raw, dtype=">i4", count=ns).astype(np.float32)
        else:
            out[i] = np.frombuffer(raw, dtype=">f4", count=ns).astype(np.float32)
    return out.T.astype(np.float32), float(dt)     # (ns, ntr)


def read_field_lines(paths):
    """Return list of (name, section[ns, ntr]) and dt; only existing files."""
    lines, dt = [], None
    for p in paths:
        if not os.path.exists(p):
            continue
        sec, d = read_segy_full(p)
        dt = dt or d
        lines.append((os.path.splitext(os.path.basename(p))[0], sec))
    if not lines:
        raise SystemExit("No SEG-Y files found.")
    return lines, float(dt or DEFAULT_DT)


def load_synth(npz_path):
    d = np.load(npz_path)
    return d
