import numpy as np
import pandas as pd
from pathlib import Path


DATA_ROOT = Path(
    "/content/drive/MyDrive/Capstone Project/UT_HAR/UT_HAR"
)

REPO = Path(
    "/content/wifi-csi-elderly-anomaly-detection"
)


def load_array(name):
    matches = list(DATA_ROOT.rglob(name))
    if not matches:
        raise FileNotFoundError(f"{name} not found")
    return np.load(matches[0], allow_pickle=False)

data = {}

for split in ["train", "val", "test"]:
    data[f"X_{split}"] = np.asarray(
        load_array(f"X_{split}.csv"),
        dtype=np.float32
    ).reshape(-1, 250, 90)

    data[f"y_{split}"] = np.asarray(
        load_array(f"y_{split}.csv")
    ).ravel().astype(np.int64)

meta = pd.read_excel(
    REPO / "splits/group_aware_split/Group with Splits.xlsx",
    sheet_name="Group_with_Splits"
)

X_all = np.concatenate([
    data["X_train"],
    data["X_val"],
    data["X_test"]
], axis=0)

y_all = np.concatenate([
    data["y_train"],
    data["y_val"],
    data["y_test"]
])

assert len(X_all) == len(meta) == 4973
assert np.array_equal(
    y_all, meta["label"].to_numpy()
)


train_mask = meta["default_partition"].eq("train").to_numpy()
val_mask = meta["default_partition"].eq("val").to_numpy()

X_train = X_all[train_mask].copy()
y_train = y_all[train_mask].copy()

X_val = X_all[val_mask].copy()
y_val = y_all[val_mask].copy()


mean = X_train.mean(axis=(0, 1), keepdims=True)
std = X_train.std(axis=(0, 1), keepdims=True)
std = np.maximum(std, 1e-7)

X_train = ((X_train - mean) / std).astype(np.float32)
X_val = ((X_val - mean) / std).astype(np.float32)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

assert X_train.shape == (3181, 250, 90)
assert X_val.shape == (801, 250, 90)

print("CSI data preparation completed successfully!")


import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
    CSVLogger
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


SEED = 42
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

assert X_train.shape[1:] == (250, 90)
assert X_val.shape[1:] == (250, 90)


def tcn_block(x, filters, kernel_size, dilation_rate, dropout=0.2):

    shortcut = x

    x = layers.Conv1D(
        filters,
        kernel_size,
        padding="causal",
        dilation_rate=dilation_rate
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout)(x)

    x = layers.Conv1D(
        filters,
        kernel_size,
        padding="causal",
        dilation_rate=dilation_rate
    )(x)
    x = layers.BatchNormalization()(x)

    
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv1D(
            filters, 1, padding="same"
        )(shortcut)

    x = layers.Add()([shortcut, x])
    x = layers.Activation("relu")(x)

    return x


def build_tcn():

    inputs = layers.Input(shape=(250, 90))
    x = inputs

    
    for dilation in [1, 2, 4, 8, 16, 32]:
        x = tcn_block(
            x,
            filters=64,
            kernel_size=3,
            dilation_rate=dilation
        )

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)

    outputs = layers.Dense(
        7, activation="softmax"
    )(x)

    return Model(inputs, outputs, name="CSI_TCN")


tcn_model = build_tcn()

tcn_model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

tcn_model.summary()


classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, weights))

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=12,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1
    ),
    ModelCheckpoint(
        "best_tcn.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),
    CSVLogger("tcn_training_log.csv")
]

history_tcn = tcn_model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)


y_prob_tcn = tcn_model.predict(X_val, verbose=0)
y_pred_tcn = np.argmax(y_prob_tcn, axis=1)

tcn_accuracy = accuracy_score(y_val, y_pred_tcn)
tcn_macro_f1 = f1_score(
    y_val, y_pred_tcn, average="macro"
)
tcn_weighted_f1 = f1_score(
    y_val, y_pred_tcn, average="weighted"
)

print("===== TCN VALIDATION RESULTS =====")
print(f"Accuracy:    {tcn_accuracy:.4f}")
print(f"Macro-F1:    {tcn_macro_f1:.4f}")
print(f"Weighted-F1: {tcn_weighted_f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_val,
    y_pred_tcn,
    labels=list(range(7)),
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_val,
    y_pred_tcn,
    labels=list(range(7))
))

tcn_model.save("tcn_model.keras")
