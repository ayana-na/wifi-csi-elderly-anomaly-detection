"""Create FAKE UT-HAR-shaped data (same file names/format) to test the code before real data arrives.
NOT real data. Never report numbers from it."""
import argparse
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="demo_data")
ap.add_argument("--n-train", type=int, default=700)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
out = Path(a.out)
(out / "data").mkdir(parents=True, exist_ok=True)
(out / "label").mkdir(parents=True, exist_ok=True)
t = np.arange(250)[:, None]
freqs = [0.0, 0.02, 0.03, 0.05, 0.09, 0.04, 0.06]
amps = [0.05, 0.8, 0.6, 0.7, 1.0, 0.5, 0.55]
base = np.repeat(rng.normal(0, 3, size=3), 30) + rng.normal(0, 0.3, 90)


def make(n):
    y = rng.choice(7, size=n, p=[.13, .09, .29, .1, .24, .08, .07])
    X = np.empty((n, 250, 90), np.float64)
    for i, c in enumerate(y):
        lvl = base + rng.normal(0, 1.0, 90) + 0.3 * c
        ph = rng.uniform(0, 6.28, 90)
        X[i] = lvl + amps[c] * np.sin(2 * np.pi * freqs[c] * t + ph) + 0.1 * rng.normal(size=(250, 90))
    return X.reshape(n, 1, 250, 90), y


for s, n in [("train", a.n_train), ("val", a.n_train // 8), ("test", a.n_train // 8)]:
    X, y = make(n)
    with open(out / "data" / f"X_{s}.csv", "wb") as f:
        np.save(f, X)
    with open(out / "label" / f"y_{s}.csv", "wb") as f:
        np.save(f, y)
print("synthetic data written to", out)
