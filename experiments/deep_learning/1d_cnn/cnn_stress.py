"""Stress tests with perturbations the CNN was NOT trained for (training only used Gaussian noise + a per-subcarrier level shift).
They are SIMULATIONS on the held-out fold of each grouped CV fold, not a new room / person / device:

  gain0.7, gain1.3   whole signal scaled (like an automatic-gain-control change)
  ant0/1/2_dead      one receive antenna (30 subcarriers) replaced by its training mean (no information)
  loss10, loss25     10% / 25% of the time steps lost (each lost step repeats the previous value = packet loss)

The saved fold models from cnn_optimize.py are evaluated (no retraining). Optionally the strongest classical model is refitted
per fold and tested on the very same stressed windows, so the comparison is like-for-like."""
import json, sys, zlib
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
N_SUB = 30
STRESS = {"gain0.7": ("gain", 0.7), "gain1.3": ("gain", 1.3),
          "ant0_dead": ("ant", 0), "ant1_dead": ("ant", 1), "ant2_dead": ("ant", 2),
          "loss10": ("loss", 0.10), "loss25": ("loss", 0.25)}


def stress_windows(X, name, train_mean):
    kind, val = STRESS[name]
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    X = X.astype(np.float32, copy=True)
    if kind == "gain":
        X *= np.float32(val)
    elif kind == "ant":
        X[:, :, val * N_SUB:(val + 1) * N_SUB] = train_mean[val * N_SUB:(val + 1) * N_SUB]
    else:                                                       # packet loss: forward-fill the lost steps
        n, t, _ = X.shape
        drop = rng.random((n, t)) < val
        drop[:, 0] = False
        src = np.maximum.accumulate(np.where(drop, 0, np.arange(t)[None, :]), axis=1)
        X = np.take_along_axis(X, src[:, :, None], axis=1)
    return X


def tf_loader(out):
    """Returns load(variant, fold) -> predict(X) for the fold models saved by cnn_optimize.py."""
    import tensorflow as tf
    from cnn_optimize import time_center_layer
    time_center_layer()                                         # registers the custom layer before loading

    def load(variant, k):
        m = tf.keras.models.load_model(Path(out) / variant / f"fold{k}.keras", compile=False)
        return lambda X: np.concatenate([np.asarray(m.predict_on_batch(X[i:i + 256])).argmax(1) for i in range(0, len(X), 256)])
    return load


def classical_predictor_factory(spec, mode, model, params, Xtr, ytr, Xte, yte):
    from wifisense_ml.runner import Runner
    from wifisense_ml.features import _compute
    R = Runner(dict(X_train=Xtr, y_train=ytr, X_val=Xte, y_val=yte), params=params)
    m, _ = R.fit(spec, mode, model, 0)
    return lambda X: m.predict(np.concatenate([_compute(X[i:i + 256], spec)[0] for i in range(0, len(X), 256)]))


def run_stress(out, variants, X_all, y, folds, idx, load_predictor, classical=None, params=None, names=None):
    """classical = (model, spec, mode) or None. Returns the summary table (mean macro-F1 over folds)."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    names = ["clean"] + list(names or STRESS); rows = []
    for k in sorted(set(folds)):
        te, tr = folds == k, folds != k
        Xte, Xtr, yte, ytr = X_all[idx[te]], X_all[idx[tr]], y[te], y[tr]
        tm = Xtr.mean((0, 1))
        stressed = {nm: (Xte if nm == "clean" else stress_windows(Xte, nm, tm)) for nm in names}
        models = {f"CNN-{v}": load_predictor(v, k) for v in variants}
        if classical:
            cm, cs, cmo = classical
            print(f"[stress] fold {k}: refitting {cm} {cs}/{cmo} for the like-for-like comparison ...", flush=True)
            models[f"{cm} {cs}/{cmo}"] = classical_predictor_factory(cs, cmo, cm, params or {}, Xtr, ytr, Xte, yte)
        for mname, predict in models.items():
            for nm in names:
                p = predict(stressed[nm])
                rows.append(dict(model=mname, fold=k, test=nm, macro_f1=float(f1_score(yte, p, average="macro")), acc=float((p == yte).mean())))
        print(f"[stress] fold {k} done", flush=True)
    df = pd.DataFrame(rows); df.to_csv(out / "stress_per_fold.csv", index=False)
    g = df.groupby(["model", "test"]).macro_f1.agg(["mean", "std"]).reset_index()
    g.columns = ["model", "test", "F1_mean", "F1_sd"]; g.to_csv(out / "stress_summary.csv", index=False)
    tab = g.pivot(index="model", columns="test", values="F1_mean")[names]
    tab["worst_case"] = tab[names[1:]].min(axis=1)             # worst of the stress tests (clean excluded)
    tab.to_csv(out / "stress_table.csv")
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w = 0.8 / len(tab); fig, ax = plt.subplots(figsize=(11, 4.6))
    for i, (mname, r) in enumerate(tab.iterrows()):
        ax.bar(np.arange(len(names)) + i * w, [r[n] for n in names], w, label=mname)
    ax.set_xticks(np.arange(len(names)) + 0.4 - w / 2); ax.set_xticklabels(names, rotation=20); ax.set_ylim(0, 1)
    ax.set_ylabel("macro-F1 (mean of 5 folds)"); ax.set_title("Stress tests with perturbations not used in training (simulated)")
    ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(out / "stress_robustness.png", dpi=150); plt.close()
    print("[stress] wrote stress_table.csv, stress_summary.csv, stress_per_fold.csv, stress_robustness.png ->", out)
    return tab