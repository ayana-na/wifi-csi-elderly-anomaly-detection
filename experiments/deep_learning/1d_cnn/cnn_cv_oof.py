"""1D-CNN grouped 5-fold CV on the SAME rows and folds as the classical T11 run.

Why: the report compares the CNN's Fold-0 score with SVM's 5-fold MEAN. This script gives the CNN its own out-of-fold
predictions in the identical row order as t11_cv_oof_predictions.npz, so t11_stats.py `compare` can do a paired,
group-bootstrap comparison against SVM / HGB / XGB / CAT.

Differences from the original Fold-0 notebook run (all on purpose):
  * early stopping / LR reduction use a held-out 15% of the TRAINING GROUPS, never the test fold (removes the mild
    selection bias of monitoring the same fold you report);
  * normalisation mean/std are fitted per fold on the fit part only, and SAVED (the dashboard needs them);
  * every fold's model is saved, so the noise tests (task 2) need no retraining;
  * USE_CLASS_WEIGHT=False keeps the original recipe (no class weights). Set --class-weight to match the
    classical models' 'balanced' weighting.
Resumable: each finished fold is saved at once; re-running the same command skips the folds already done.
Locked-test rows are excluded from every fit, validation, selection, and evaluation step (cv_fold == -1); the combined arrays are read only to preserve the original row alignment.

Colab usage (after `pip install -q openpyxl`):
  %run cnn_cv_oof.py --oof /content/.../t11_cv_oof_merged.npz --out /content/drive/MyDrive/cnn_cv
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

DATA_ROOT = "/content/drive/MyDrive/Capstone Project/UT_HAR/UT_HAR"
META_PATH = "/content/wifi-csi-elderly-anomaly-detection/splits/group_aware_split/Group with Splits.xlsx"


def load_all(data_root=DATA_ROOT, meta_path=META_PATH):
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Data folder not found: {root}\n -> Is Google Drive mounted in THIS session "
                                "(from google.colab import drive; drive.mount('/content/drive')) and is the path correct?")
    if not Path(meta_path).exists():
        raise FileNotFoundError(f"Split file not found: {meta_path}\n -> Is the repo cloned and on feature/cnn-optimization?")

    def find(sub, name):                       # the layout used in the training notebook: <root>/data/X_*.csv, <root>/label/y_*.csv
        q = root / sub / name
        if q.exists():
            return q
        hits = list(root.rglob(name))
        if not hits:
            raise FileNotFoundError(f"{name} not found under {root}")
        return hits[0]
    X = np.concatenate([np.load(find("data", f"X_{s}.csv"), allow_pickle=False).astype(np.float32).reshape(-1, 250, 90)
                        for s in ("train", "val", "test")])
    y = np.concatenate([np.load(find("label", f"y_{s}.csv"), allow_pickle=False).ravel().astype(np.int64)
                        for s in ("train", "val", "test")])
    meta = pd.read_excel(meta_path, sheet_name="Group_with_Splits")
    assert len(X) == len(meta) == 4973 and np.array_equal(y, meta["label"].to_numpy()), "data / metadata mismatch"
    return X, y, meta


def align_rows(z, meta, y_all):
    """Index into X_all of every row of the T11 OOF file. Tries three possible row orders and ACCEPTS one only if the
    labels AND group ids match exactly, so a wrong alignment cannot slip through silently."""
    y, g = z["y"], z["g"].astype(str)
    mg = meta["group"].to_numpy().astype(str)
    part = meta["default_partition"].to_numpy()
    cands = {"'pos' column of the OOF file": z["pos"],
             "train rows, then val rows": np.concatenate([np.where(part == "train")[0], np.where(part == "val")[0]]),
             "development rows in metadata order": np.where(meta["cv_fold"].to_numpy() != -1)[0]}
    for name, idx in cands.items():
        if len(idx) == len(y) and idx.max() < len(y_all) and np.array_equal(y_all[idx], y) and np.array_equal(mg[idx], g):
            return idx, name
    raise RuntimeError("Could not align the OOF rows with the CSI windows (labels/groups do not match any known row order). "
                       "Check that --oof comes from the official split and that group ids are the same in both files.")


def get_folds(z, meta, idx):
    folds = meta["cv_fold"].to_numpy()[idx]
    assert (folds >= 0).all(), "a locked-test row (cv_fold = -1) is in the pool"
    if (z["fold"] >= 0).any():
        assert np.array_equal(z["fold"], folds), "fold ids in the OOF file differ from the metadata"
    return folds


def build_cnn():
    from tensorflow.keras import layers, models
    inp = layers.Input(shape=(250, 90))
    x = inp
    for filters, k, pool in ((64, 7, True), (128, 5, True), (256, 3, False)):       # identical to the reported model
        x = layers.Conv1D(filters, k, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        if pool:
            x = layers.MaxPooling1D(2)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    return models.Model(inp, layers.Dense(7, activation="softmax")(x))


def train_one_fold(Xtr, ytr, gtr, Xte, k, out, seed=42, epochs=100, batch=32, class_weight=False):
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    tf.keras.utils.set_random_seed(seed + k)
    i_fit, i_es = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed + k).split(Xtr, ytr, gtr))
    assert not (set(gtr[i_fit]) & set(gtr[i_es])), "group leak between fit and early-stopping parts"
    mean = Xtr[i_fit].mean(axis=(0, 1), keepdims=True)
    std = np.maximum(Xtr[i_fit].std(axis=(0, 1), keepdims=True), 1e-7)
    norm = lambda a: ((a - mean) / std).astype(np.float32)
    model = build_cnn()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cw = None
    if class_weight:
        cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(7), y=ytr[i_fit])))
    es = EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=0)
    hist = model.fit(norm(Xtr[i_fit]), ytr[i_fit], validation_data=(norm(Xtr[i_es]), ytr[i_es]), epochs=epochs,
                     batch_size=batch, class_weight=cw, verbose=0,
                     callbacks=[es, ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=0)])
    pred = model.predict(norm(Xte), verbose=0).argmax(1)
    model.save(out / f"fold{k}_model.keras")
    np.savez(out / f"fold{k}_norm.npz", mean=mean, std=std)
    best_epoch = int(np.argmin(hist.history["val_loss"])) + 1
    return pred, dict(best_epoch=best_epoch, epochs_run=len(hist.history["loss"]), n_fit=len(i_fit), n_es=len(i_es))


def run(X_all, y_all, meta, z, out, trainer=train_one_fold, **kw):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    idx, how = align_rows(z, meta, y_all)
    print(f"[cnn-cv] OOF rows aligned via: {how}")
    y, g = y_all[idx], z["g"].astype(str)
    folds = get_folds(z, meta, idx)
    oof, rows = np.full(len(y), -1, int), []
    for k in sorted(set(folds)):
        te, tr = folds == k, folds != k
        assert not (set(g[tr]) & set(g[te])), "group on both sides of a CV fold"
        fp, fj = out / f"fold{k}_pred.npy", out / f"fold{k}_info.json"
        if fp.exists() and fj.exists() and len(np.load(fp)) == int(te.sum()):      # finished in an earlier session
            pred, info = np.load(fp), json.loads(fj.read_text())
            print(f"[cnn-cv] fold {k}: found saved result, skipping training", flush=True)
        else:
            pred, info = trainer(X_all[idx[tr]], y[tr], g[tr], X_all[idx[te]], k, out, **kw)
            np.save(fp, pred); fj.write_text(json.dumps(info))                      # saved immediately, survives a disconnect
        oof[te] = pred
        rows.append(dict(fold=k, macro_f1=f1_score(y[te], pred, average="macro"), acc=float((pred == y[te]).mean()),
                         n_test=int(te.sum()), n_test_groups=len(set(g[te])), **info))
        print(f"[cnn-cv] fold {k}: macro-F1 {rows[-1]['macro_f1']:.4f}  acc {rows[-1]['acc']:.4f}  best epoch {info['best_epoch']}", flush=True)
    assert (oof >= 0).all()
    df = pd.DataFrame(rows); df.to_csv(out / "cnn_cv_per_fold.csv", index=False)
    np.save(out / "cnn_oof_pred.npy", oof)
    mu, sd = df.macro_f1.mean(), df.macro_f1.std(ddof=1)
    print(f"[cnn-cv] macro-F1 over folds: {mu:.3f} +- {sd:.3f}   pooled OOF macro-F1: {f1_score(y, oof, average='macro'):.3f}")
    return oof, df


def export_for_compare(z, oof, out, spec_mode="dyn+smooth:plain"):
    """Write y / groups / every classical model's clean-condition OOF + the CNN, ready for t11_stats.py compare."""
    out = Path(out); spec, mode = spec_mode.split(":")
    np.save(out / "y.npy", z["y"]); np.save(out / "g.npy", z["g"].astype(str)); names = ["CNN=" + str(out / "cnn_oof_pred.npy")]
    for key in z.files:
        if "|" in key:
            m, s, md, l, n = key.split("|")
            if (s, md, float(l), float(n)) == (spec, mode, 0.0, 0.0):
                np.save(out / f"{m}.npy", z[key]); names.append(f"{m}={out / (m + '.npy')}")
    print("\n[cnn-cv] paired comparison, run from experiments/classical_ml/scripts/:\n  python t11_stats.py compare --y "
          f"{out/'y.npy'} --groups {out/'g.npy'} --reference SVM --pred " + " ".join(names[1:] + names[:1]) + f" --out {out/'compare'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", required=True, help="t11_cv_oof_predictions.npz (old or merged); only y, g, pos, fold and the model keys are used")
    ap.add_argument("--out", default="results/cnn_cv")
    ap.add_argument("--data-root", default=DATA_ROOT); ap.add_argument("--meta", default=META_PATH)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--class-weight", action="store_true")
    ap.add_argument("--epochs", type=int, default=100, help="max epochs (early stopping usually ends sooner; use 40 on CPU)")
    ap.add_argument("--batch", type=int, default=32, help="use 64 on CPU: faster, usually similar accuracy")
    ap.add_argument("--spec", default="dyn+smooth:plain", help="classical config to export for the paired comparison")
    a = ap.parse_args()
    z = np.load(a.oof); X_all, y_all, meta = load_all(a.data_root, a.meta)
    oof, df = run(X_all, y_all, meta, z, a.out, seed=a.seed, class_weight=a.class_weight, epochs=a.epochs, batch=a.batch)
    export_for_compare(z, oof, a.out, a.spec)