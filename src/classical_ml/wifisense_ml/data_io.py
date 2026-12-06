"""Load UT-HAR. Files are NumPy binaries with a .csv extension -> np.load (NOT pandas/Excel).
Accepts a folder (containing data/ and label/), or a .zip of it."""
import zipfile
from pathlib import Path
import numpy as np
from .config import N_STEPS, N_FEAT, N_CLASSES

SPLITS = ("train", "val", "test")


def resolve_root(path, extract_dir=".ut_har_extracted"):
    p = Path(path)
    if p.suffix.lower() == ".zip":
        dest = Path(extract_dir)
        if not (dest.exists() and any(dest.rglob("X_train.csv"))):
            print(f"[data] extracting {p} -> {dest} (one time)")
            dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(p) as z:
                z.extractall(dest)
        return dest
    return p


def _find(root, name):
    hits = sorted(Path(root).rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def _load(path):
    try:                                   # memory-map: avoids holding float64 + float32 copies at once
        return np.load(path, mmap_mode="r", allow_pickle=False)
    except Exception:
        with open(path, "rb") as f:
            return np.load(f, allow_pickle=True)


def load_ut_har(root, dtype=np.float32, verbose=True):
    root = resolve_root(root)
    out = {}
    for s in SPLITS:
        X = _load(_find(root, f"X_{s}.csv"))
        y = _load(_find(root, f"y_{s}.csv"))
        X = np.asarray(X).reshape(len(X), N_STEPS, N_FEAT).astype(dtype)   # copy into RAM as float32
        y = np.asarray(y).ravel().astype(np.int64)
        assert len(X) == len(y), f"{s}: X/y length mismatch"
        out[f"X_{s}"], out[f"y_{s}"] = X, y
    validate(out, verbose)
    return out


def validate(d, verbose=True):
    for s in SPLITS:
        X, y = d[f"X_{s}"], d[f"y_{s}"]
        assert X.shape[1:] == (N_STEPS, N_FEAT), f"{s}: bad shape {X.shape}"
        assert not np.isnan(X).any(), f"{s}: NaNs in X"
        assert y.min() >= 0 and y.max() < N_CLASSES, f"{s}: labels outside 0..{N_CLASSES-1}"
        if verbose:
            cnt = np.bincount(y, minlength=N_CLASSES).tolist()
            print(f"[data] {s:5s} X={X.shape} range=({X.min():.3g},{X.max():.3g}) counts={cnt}")


def stratified_subsample(d, frac, seed=0):
    """Subsample TRAIN only (for quick tests / slow models)."""
    if frac >= 1:
        return d
    rng = np.random.default_rng(seed)
    y = d["y_train"]
    idx = np.concatenate([rng.permutation(np.where(y == c)[0])[: max(2, int(frac * (y == c).sum()))]
                          for c in np.unique(y)])
    idx.sort()
    d = dict(d)
    d["X_train"], d["y_train"] = d["X_train"][idx], d["y_train"][idx]
    return d
