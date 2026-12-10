"""Convolutional autoencoder for anomaly detection on Wi-Fi CSI windows.

Trained on NORMAL windows only (every class except the anomaly class).
Anomaly score = reconstruction MSE per window. Evaluated with the official grouped
5-fold CV on the development groups (same folds as the classical baselines).

By default each window's per-channel time-mean (signal level) is removed, so the model
has to rely on motion rather than level. A level-only score is reported as a control.

Run from the repo root:
    python -m src.anomaly_detection.autoencoder
    python -m src.anomaly_detection.autoencoder --keep-level --far 0.05
"""
import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from src.data.data_loader import get_cv_fold
from src.utils.config import RANDOM_SEED, REPO_ROOT

MODEL_DIR = os.path.join(REPO_ROOT, "models", "anomaly_detection", "autoencoder")
RESULTS_DIR = os.path.join(REPO_ROOT, "experiments", "anomaly_detection")
FIG_DIR = os.path.join(REPO_ROOT, "reports", "figures")


def build_autoencoder(input_shape=(250, 90), latent_filters=16):
    """250 -> pad 256 -> three stride-2 convs (32 steps x latent_filters) -> mirrored decoder -> crop 250."""
    from tensorflow.keras import layers, models

    inp = layers.Input(shape=input_shape)
    x = layers.ZeroPadding1D((3, 3))(inp)
    for f in (32, 64, 64):
        x = layers.Conv1D(f, 5, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv1D(latent_filters, 3, padding="same", activation="relu", name="bottleneck")(x)
    for f in (64, 64, 32):
        x = layers.Conv1DTranspose(f, 5, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv1D(input_shape[1], 3, padding="same")(x)
    out = layers.Cropping1D((3, 3))(x)

    model = models.Model(inp, out, name="csi_autoencoder")
    model.compile(optimizer="adam", loss="mse")
    return model


def reconstruction_scores(model, X, batch_size=128):
    recon = model.predict(X, batch_size=batch_size, verbose=0)
    return np.mean((X - recon) ** 2, axis=(1, 2))


def prepare_fold(fold, anomaly_class, remove_level=True, raw_dir=None, split_dir=None):
    d = get_cv_fold(raw_dir, split_dir, fold)
    tr_normal = d["y_train"] != anomaly_class
    X_tr, X_va = d["X_train"][tr_normal], d["X_val"]

    # Control: how well does signal LEVEL alone separate the anomaly class? (computed on raw windows)
    lvl_tr, lvl_va = X_tr.mean(axis=(1, 2)), X_va.mean(axis=(1, 2))
    level_score = np.abs(lvl_va - lvl_tr.mean()) / (lvl_tr.std() + 1e-6)

    if remove_level:  # per-window, per-channel time-mean removed
        X_tr = X_tr - X_tr.mean(axis=1, keepdims=True)
        X_va = X_va - X_va.mean(axis=1, keepdims=True)

    mean = X_tr.mean(axis=(0, 1), keepdims=True)
    std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    return {
        "X_train_normal": ((X_tr - mean) / std).astype(np.float32),
        "X_val": ((X_va - mean) / std).astype(np.float32),
        "y_val": d["y_val"],
        "g_val": d["g_val"],
        "is_anomaly": (d["y_val"] == anomaly_class).astype(int),
        "level_score": level_score,
    }


def run_fold(fold, data, args):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed + fold)
    model = build_autoencoder(latent_filters=args.latent_filters)

    # Early stopping uses NORMAL validation windows only -> no anomaly labels leak into training.
    val_normal = data["X_val"][data["is_anomaly"] == 0]
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True)
    hist = model.fit(
        data["X_train_normal"], data["X_train_normal"],
        validation_data=(val_normal, val_normal),
        epochs=args.epochs, batch_size=args.batch_size, callbacks=[stop], verbose=2,
    )

    scores = reconstruction_scores(model, data["X_val"])
    y, g = data["is_anomaly"], data["g_val"]
    out = {
        "fold": fold,
        "epochs_run": len(hist.history["loss"]),
        "n_val": int(len(y)),
        "n_val_anomaly": int(y.sum()),
        "roc_auc": float(roc_auc_score(y, scores)),
        "roc_auc_level_only_control": float(roc_auc_score(y, data["level_score"])),
    }

    # Diagnostics: is the reconstruction error just measuring how much the window varies over time?
    win_var = data["X_val"].var(axis=1).mean(axis=1)
    out["roc_auc_window_variance_control"] = float(roc_auc_score(y, win_var))
    out["roc_auc_mse_per_variance"] = float(roc_auc_score(y, scores / (win_var + 1e-6)))

    keep = ~np.isin(g, args.exclude_groups)
    if (y[~keep] == 1).any() and (y[keep] == 1).any():
        out["roc_auc_excl_groups"] = float(roc_auc_score(y[keep], scores[keep]))

    # Operating point: threshold = (1 - FAR) quantile of NORMAL validation scores.
    thr = float(np.quantile(scores[y == 0], 1 - args.far))
    pred = scores > thr
    out.update({
        "threshold": thr,
        "false_alarm_rate": float(pred[y == 0].mean()),
        "anomaly_recall": float(pred[y == 1].mean()),
    })

    per_class = {}
    for c in np.unique(data["y_val"][y == 0]):
        m = (y == 1) | (data["y_val"] == c)
        per_class[int(c)] = float(roc_auc_score(y[m], scores[m]))
    out["auc_anomaly_vs_class"] = per_class

    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(os.path.join(MODEL_DIR, f"ae_fold{fold}.keras"))
    return out, scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--anomaly-class", type=int, default=1, help="Label id treated as anomaly (1 = fall, inferred)")
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    p.add_argument("--far", type=float, default=0.05, help="Target false-alarm rate on normal val windows")
    p.add_argument("--keep-level", action="store_true", help="Do NOT remove per-window signal level")
    p.add_argument("--exclude-groups", type=int, nargs="*", default=[135],
                   help="Groups to drop for the sensitivity AUC (135 = fall recording of level outliers)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--latent-filters", type=int, default=16)
    p.add_argument("--raw-dir", default=None)
    p.add_argument("--split-dir", default=None)
    args = p.parse_args()

    results, oof = [], {"fold": [], "score": [], "label": [], "is_anomaly": [], "group": []}
    for f in args.folds:
        data = prepare_fold(f, args.anomaly_class, not args.keep_level, args.raw_dir, args.split_dir)
        print(f"fold {f}: train normal {len(data['X_train_normal'])} | val {len(data['X_val'])} "
              f"(anomalies {data['is_anomaly'].sum()})")
        r, sc = run_fold(f, data, args)
        results.append(r)
        print(f"fold {f}: AUC={r['roc_auc']:.4f} (level-only {r['roc_auc_level_only_control']:.4f}) "
              f"recall@FAR={r['anomaly_recall']:.3f}")
        oof["fold"].append(np.full(len(sc), f)); oof["score"].append(sc); oof["label"].append(data["y_val"])
        oof["is_anomaly"].append(data["is_anomaly"]); oof["group"].append(data["g_val"])

    def ms(key):
        v = np.array([r[key] for r in results if key in r])
        return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": int(len(v))}

    summary = {
        "anomaly_class": args.anomaly_class, "remove_level": not args.keep_level, "far": args.far,
        "roc_auc": ms("roc_auc"), "roc_auc_level_only_control": ms("roc_auc_level_only_control"),
        "roc_auc_window_variance_control": ms("roc_auc_window_variance_control"),
        "roc_auc_mse_per_variance": ms("roc_auc_mse_per_variance"),
        "roc_auc_excl_groups": ms("roc_auc_excl_groups") if any("roc_auc_excl_groups" in r for r in results) else None,
        "anomaly_recall_at_far": ms("anomaly_recall"), "folds": results,
    }
    print(f"\nROC-AUC over folds: {summary['roc_auc']['mean']:.4f} +/- {summary['roc_auc']['std']:.4f}")
    print(f"Level-only control: {summary['roc_auc_level_only_control']['mean']:.4f}")
    print(f"Window-variance control: {summary['roc_auc_window_variance_control']['mean']:.4f} | "
          f"MSE/variance: {summary['roc_auc_mse_per_variance']['mean']:.4f}")

    tag = "keeplevel" if args.keep_level else "nolevel"
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"autoencoder_cv_{tag}.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    # Out-of-fold scores with group ids, for paired tests / group-bootstrap against the classical baselines.
    np.savez(os.path.join(RESULTS_DIR, f"autoencoder_oof_{tag}.npz"), **{k: np.concatenate(v) for k, v in oof.items()})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(FIG_DIR, exist_ok=True)
    plt.figure(figsize=(5, 5))
    for f, sc, y in zip(args.folds, oof["score"], oof["is_anomaly"]):
        fpr, tpr, _ = roc_curve(y, sc)
        plt.plot(fpr, tpr, alpha=0.7, label=f"fold {f}")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("Autoencoder anomaly detection (grouped CV)")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"anomaly_autoencoder_roc_{tag}.png"), dpi=150)


if __name__ == "__main__":
    main()