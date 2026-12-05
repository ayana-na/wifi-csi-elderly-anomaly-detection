"""Regression check: reproduces numbers printed in the team notebook (DataGiven.ipynb) with THIS library.
Run once on the real data. A single RF on 496 validation samples (smallest class = 30) varies by ~0.02 from tiny numeric
or random differences, so rows within 0.03 are treated as matching; > 0.03 is a real mismatch."""
import argparse
import numpy as np
import _common  # noqa
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score
from wifisense_ml.data_io import load_ut_har
from wifisense_ml.features import make_features
from wifisense_ml.runner import Runner
from wifisense_ml.config import GRID

ap = argparse.ArgumentParser(); ap.add_argument("--data-root", required=True); a = ap.parse_args()
d = load_ut_har(a.data_root, dtype=np.float64); R = Runner(d); yv = d["y_val"]   # float64 like the notebook
print(f"scales: level_sd mean={R.scales.level_scale.mean():.4f}  time_sd={R.scales.noise_scale:.4f}")
ref_clean = {"level": (0.966, 0.954), "dyn": (0.913, 0.889), "both": (0.962, 0.948)}   # acc, macro-F1 (report 4.4)
ok = True
for spec, (ra, rf1) in ref_clean.items():
    Ft, Fv = make_features(d["X_train"], spec), make_features(d["X_val"], spec)
    p = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=0).fit(Ft, d["y_train"]).predict(Fv)
    acc, f1 = accuracy_score(yv, p), f1_score(yv, p, average="macro")
    diff = abs(f1 - rf1); good = diff < 0.03; ok &= good
    tag = "OK (exact)" if diff < 0.005 else ("OK (within chance)" if good else "MISMATCH")
    print(f"{spec:6s} acc={acc:.3f} (nb {ra})  F1={f1:.3f} (nb {rf1})  {tag}")
# grid reference for dyn+smooth aug (200 trees in notebook)
ref = {"dyn+smooth:aug": [0.917, 0.915, 0.911, 0.884, 0.590, 0.172, 0.917, 0.896],
       "dyn+smooth:plain": [0.900, 0.904, 0.883, 0.766, 0.378, 0.163, 0.900, 0.765]}
for key, vals in ref.items():
    spec, mode = key.split(":")
    from wifisense_ml.models import make_model, fit_model
    F, y = R.train_feats(spec, mode, 0)
    m = RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=0).fit(F, y)
    got = [f1_score(yv, m.predict(R.eval_feats("val", spec, c, 0)), average="macro") for c in GRID]
    for c, g, r in zip(GRID, got, vals):
        flag = "OK" if abs(g - r) < 0.03 else "CHECK"; ok &= flag == "OK"
        print(f"{key:18s} {str(c):10s} mine={g:.3f} notebook={r:.3f} {flag}")
print("\nALL OK - library matches the team notebook." if ok else "\nSome rows differ: check scales/feature order/seeds before trusting results.")
