"""Feature definitions (report 4.1) + spectral features (T7).
spec string: components joined by '+':  level | dyn | spectral | spectral_ant | smooth(modifier for dyn)
examples: 'dyn', 'dyn+smooth', 'level', 'both' (=level+dyn), 'both+smooth', 'dyn+smooth+spectral'"""
import numpy as np
from scipy.ndimage import uniform_filter1d
from .config import N_FEAT, N_SUB

SMOOTH_WINDOW = 9
ALIASES = {"both": "level+dyn"}
VALID = {"level", "dyn", "spectral", "spectral_ant", "smooth"}


def moving_average(X, window=SMOOTH_WINDOW):
    return X if window <= 1 else uniform_filter1d(X, size=window, axis=1, mode="nearest")


def parse_spec(spec):
    toks = []
    for t in spec.split("+"):
        toks += ALIASES.get(t, t).split("+")
    bad = set(toks) - VALID
    if bad:
        raise ValueError(f"unknown feature component(s) {bad} in '{spec}'")
    comps = [t for t in toks if t != "smooth"]
    return comps, ("smooth" in toks)


def _meta(family, stat, n=N_FEAT, per_antenna=False):
    if per_antenna:
        return [dict(family=family, stat=stat, antenna=a, sub=-1) for a in range(3)]
    return [dict(family=family, stat=stat, antenna=f // N_SUB, sub=f % N_SUB) for f in range(n)]


def level_block(X):
    return X.mean(1), _meta("level", "mean")


def dyn_block(X, smooth=False):
    if smooth:
        X = moving_average(X)
    Xc = X - X.mean(1, keepdims=True)
    d = np.abs(np.diff(X, axis=1))
    arr = np.concatenate([Xc.std(1), d.mean(1), d.max(1)], 1)
    return arr, _meta("dyn", "std") + _meta("dyn", "meanabsdiff") + _meta("dyn", "maxabsdiff")


def spectral_block(X, n_bands=6, per_antenna=False):
    """Per feature: relative power in n_bands log-spaced bands (DC removed, Hann window),
    spectral centroid (cycles/step) and log total power."""
    N, T, F = X.shape
    Xc = X - X.mean(1, keepdims=True)
    P = np.abs(np.fft.rfft(Xc * np.hanning(T)[None, :, None], axis=1)) ** 2
    P = P[:, 1:, :]
    nb = P.shape[1]
    edges = np.unique(np.round(np.geomspace(1, nb + 1, n_bands + 1)).astype(int)) - 1
    total = P.sum(1) + 1e-12
    bands = [P[:, a:b].sum(1) / total for a, b in zip(edges[:-1], edges[1:])]
    freqs = (np.arange(1, nb + 1) / T)[None, :, None]
    centroid = (freqs * P).sum(1) / total
    logp = np.log10(total)
    blocks = bands + [centroid, logp]
    stats = [f"band{i}" for i in range(len(bands))] + ["centroid", "logpower"]
    if per_antenna:
        blocks = [b.reshape(N, 3, N_SUB).mean(2) for b in blocks]
        meta = sum([_meta("spectral_ant", s, per_antenna=True) for s in stats], [])
    else:
        meta = sum([_meta("spectral", s) for s in stats], [])
    return np.concatenate(blocks, 1), meta


def _compute(X, spec):
    comps, smooth = parse_spec(spec)
    arrs, metas = [], []
    for c in comps:
        if c == "level":
            a, m = level_block(X)
        elif c == "dyn":
            a, m = dyn_block(X, smooth)
        elif c == "spectral":
            a, m = spectral_block(X)
        else:
            a, m = spectral_block(X, per_antenna=True)
        arrs.append(a); metas += m
    return np.concatenate(arrs, 1).astype(np.float32), metas


def make_features(X, spec, batch=256):
    parts = [_compute(X[i:i + batch], spec)[0] for i in range(0, len(X), batch)]
    return np.concatenate(parts, 0)


def feature_meta(spec):
    return _compute(np.random.default_rng(0).normal(size=(2, 250, N_FEAT)).astype(np.float32), spec)[1]


def feature_names(spec):
    return [f"{m['family']}_{m['stat']}_a{m['antenna']}" + (f"_s{m['sub']:02d}" if m['sub'] >= 0 else "")
            for m in feature_meta(spec)]
