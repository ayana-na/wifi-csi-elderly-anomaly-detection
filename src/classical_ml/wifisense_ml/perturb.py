"""Simulated perturbations (report 4.2). These are simulations, NOT a new room/person/device."""
from dataclasses import dataclass
import numpy as np
from .config import AUG_VARIANTS
from .features import _compute


@dataclass
class Scales:
    level_scale: np.ndarray   # per-feature (90,) std across samples of the time-mean  [= notebook level_sd]
    noise_scale: float        # global std of the time-mean-removed data               [= notebook time_sd]


def fit_scales(X, batch=512):
    """Matches the team notebook (DataGiven.ipynb):
       level_sd = X.mean(axis=1).std(axis=0);  time_sd = (X - X.mean(axis=1, keepdims=True)).std()"""
    means, ss, n = [], 0.0, 0
    for i in range(0, len(X), batch):
        xb = X[i:i + batch].astype(np.float64)
        means.append(xb.mean(1))
        xc = xb - xb.mean(1, keepdims=True)
        ss += float((xc ** 2).sum()); n += xc.size    # xc has zero mean per sample -> global mean is 0
    return Scales(np.concatenate(means).std(0).astype(np.float32), float(np.sqrt(ss / n)))


def perturb(X, level, noise, scales, rng):
    out = X.astype(np.float32, copy=True)
    if level:
        out += (rng.standard_normal((len(X), 1, X.shape[2]), dtype=np.float32)
                * (scales.level_scale * np.float32(level)))
    if noise:
        out += rng.standard_normal(X.shape, dtype=np.float32) * np.float32(scales.noise_scale * noise)
    return out


def condition_features(X, spec, cond, scales, seed, batch=256):
    """Perturb in chunks (low memory) then compute features."""
    level, noise = cond
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(0, len(X), batch):
        xb = X[i:i + batch]
        if level or noise:
            xb = perturb(xb, level, noise, scales, rng)
        parts.append(_compute(xb, spec)[0])
    return np.concatenate(parts, 0)


def augmented_training_set(X, y, spec, scales, seed, variants=AUG_VARIANTS):
    Fs = [condition_features(X, spec, (0, 0), scales, seed)]
    for j, v in enumerate(variants):
        Fs.append(condition_features(X, spec, v, scales, seed * 1000 + 17 + j))
    return np.concatenate(Fs, 0), np.tile(y, len(Fs))
