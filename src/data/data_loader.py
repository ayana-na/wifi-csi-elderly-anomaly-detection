import os
import numpy as np
import pandas as pd
from src.utils.config import SAMPLE_SHAPE, NUM_CLASSES, resolve_raw_dir, resolve_split_dir


def validate_tensors(X: np.ndarray, y: np.ndarray) -> None:
    """Validate CSI tensor dimensions (N, 250, 90), float32 dtype, finite values, and label range 0..6."""
    if X.ndim != 3 or X.shape[1:] != SAMPLE_SHAPE:
        raise ValueError(f"Expected X shape (N, {SAMPLE_SHAPE[0]}, {SAMPLE_SHAPE[1]}), got {X.shape}")
    if len(X) != len(y):
        raise ValueError(f"Sample count mismatch: X has {len(X)}, y has {len(y)}")
    if not np.isfinite(X).all():
        raise ValueError("CSI tensor contains NaN or Inf values")
    unique_labels = set(np.unique(y).tolist())
    if not unique_labels.issubset(set(range(NUM_CLASSES))):
        raise ValueError(f"Unexpected labels found: {unique_labels}")


def load_stacked_data(raw_dir: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load and stack UT-HAR train, val, and test CSI tensors (4,973 x 250 x 90) in groups.csv order."""
    raw_dir = raw_dir or resolve_raw_dir()
    x_tr = np.load(os.path.join(raw_dir, "x_train.npy")).astype(np.float32)
    y_tr = np.load(os.path.join(raw_dir, "y_train.npy")).ravel().astype(np.int64)
    x_va = np.load(os.path.join(raw_dir, "x_val.npy")).astype(np.float32)
    y_va = np.load(os.path.join(raw_dir, "y_val.npy")).ravel().astype(np.int64)
    x_te = np.load(os.path.join(raw_dir, "x_test.npy")).astype(np.float32)
    y_te = np.load(os.path.join(raw_dir, "y_test.npy")).ravel().astype(np.int64)

    X = np.concatenate([x_tr, x_va, x_te], axis=0)
    y = np.concatenate([y_tr, y_va, y_te], axis=0)
    validate_tensors(X, y)
    return X, y


def load_split_metadata(split_dir: str | None = None) -> pd.DataFrame:
    """Load the 4,973-row group-aware split mapping table from splits/group_aware_split/."""
    split_dir = split_dir or resolve_split_dir()
    xlsx_path = os.path.join(split_dir, "Group with Splits.xlsx")
    meta = pd.read_excel(xlsx_path, sheet_name="Group_with_Splits")
    if len(meta) != 4973:
        raise ValueError(f"Expected 4,973 metadata rows, got {len(meta)}")
    return meta


def get_conventional_split(raw_dir: str | None = None, split_dir: str | None = None) -> dict:
    """Return original SenseFi split (3,977 train / 496 val) for leaky-vs-clean baseline comparison."""
    X, y = load_stacked_data(raw_dir)
    meta = load_split_metadata(split_dir)
    tr = meta["original_part"] == "train"
    va = meta["original_part"] == "val"
    return {
        "X_train": X[tr], "y_train": y[tr],
        "X_val":   X[va], "y_val":   y[va],
    }


def get_default_split(raw_dir: str | None = None, split_dir: str | None = None) -> dict:
    """Return leakage-free dev partitions (361 train groups / 91 val groups). Locked test is excluded."""
    X, y = load_stacked_data(raw_dir)
    meta = load_split_metadata(split_dir)
    tr = meta["default_partition"] == "train"
    va = meta["default_partition"] == "val"
    return {
        "X_train": X[tr], "y_train": y[tr], "g_train": meta.loc[tr, "group"].values,
        "X_val":   X[va], "y_val":   y[va], "g_val":   meta.loc[va, "group"].values,
    }


def get_cv_fold(raw_dir: str | None = None, split_dir: str | None = None, fold: int = 0) -> dict:
    """Return fold (0..4) from the 452 dev groups. Locked test (-1) is never included."""
    if fold not in (0, 1, 2, 3, 4):
        raise ValueError("fold must be an integer in 0..4")
    X, y = load_stacked_data(raw_dir)
    meta = load_split_metadata(split_dir)
    dev_mask = meta["cv_fold"] != -1
    tr = dev_mask & (meta["cv_fold"] != fold)
    va = dev_mask & (meta["cv_fold"] == fold)
    return {
        "X_train": X[tr], "y_train": y[tr], "g_train": meta.loc[tr, "group"].values,
        "X_val":   X[va], "y_val":   y[va], "g_val":   meta.loc[va, "group"].values,
    }


def get_anomaly_split(
    raw_dir: str | None = None,
    split_dir: str | None = None,
    anomaly_class_id: int = 1,
) -> dict:
    """Return normal-only dev train windows and mixed dev val windows for Autoencoder/Isolation Forest."""
    d = get_default_split(raw_dir, split_dir)
    normal_tr = d["y_train"] != anomaly_class_id
    return {
        "X_train_normal": d["X_train"][normal_tr],
        "X_val": d["X_val"],
        "y_val_is_anomaly": (d["y_val"] == anomaly_class_id).astype(np.int64),
    }


def get_locked_test(
    raw_dir: str | None = None,
    split_dir: str | None = None,
    freeze_confirmed: bool = False,
) -> dict:
    """Single-use final exam loader (104 locked groups). Blocked until Dec 12 model freeze."""
    if not freeze_confirmed:
        raise PermissionError(
            "LOCKED TEST SET: Do not access before Dec 12 experiment freeze (pass freeze_confirmed=True)."
        )
    X, y = load_stacked_data(raw_dir)
    meta = load_split_metadata(split_dir)
    te = meta["default_partition"] == "locked_test"
    return {
        "X_test": X[te],
        "y_test": y[te],
        "g_test": meta.loc[te, "group"].values,
    }
