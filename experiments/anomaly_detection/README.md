# Autoencoder anomaly detection — results

Code: `src/anomaly_detection/autoencoder.py`. Run from the repo root:

```
python -m src.anomaly_detection.autoencoder --far 0.0074
python -m src.anomaly_detection.autoencoder --far 0.0074 --keep-level
```

## Setup

- Anomaly class: label 1, "fall (inferred)". The label mapping is not yet confirmed
  (`label_name_confirmed` is False for all classes in the split file).
- 1D convolutional autoencoder trained on windows of the other six classes only.
  Anomaly score = per-window reconstruction MSE.
- Evaluation: the official grouped 5-fold CV on the development groups (`cv_fold`
  column), one model per fold. The locked test set is not used.
- Normalisation uses training-normal statistics of each fold. By default each window's
  per-channel time-mean (signal level) is removed; `--keep-level` disables this.
- Early stopping uses normal validation windows only, so no anomaly labels enter training.
- Operating point: threshold at the 1 − FAR quantile of normal validation scores, with
  FAR = 0.0074, the false-alarm rate of the SVM baseline (both+smooth/aug, clean;
  27 false alarms on 3,628 non-fall clips, computed from `t11_cv_confusion_long.csv`).

## Results (mean ± std over 5 folds)

| Variant | ROC-AUC | Recall at FAR 0.0074 |
|---|---|---|
| Autoencoder, level removed (default) | 0.197 ± 0.043 | 0.003 |
| Autoencoder, level kept (`--keep-level`) | 0.431 ± 0.033 | 0.000 |
| SVM baseline (grouped CV, fall inferred) | n/a | 0.960 [0.925, 0.988] |

Controls (same folds, no neural network):

| Score | ROC-AUC |
|---|---|
| Signal level only | 0.611 ± 0.091 |
| Window variance over time only | 0.196 ± 0.020 (level removed) |
| Autoencoder MSE / window variance, exploratory | 0.719 ± 0.045 (level removed); 0.854 ± 0.023 (level kept) |

## Interpretation

- ROC-AUC is below 0.5 in every fold and against every other class
  (`auc_anomaly_vs_class` in the JSON files). Windows labelled 1 get a lower
  reconstruction error than windows of any other class.
- The autoencoder AUC (0.197) matches the window-variance control (0.196). The
  reconstruction error is consistent with acting as a measure of how much a window varies
  over time, and windows labelled 1 are the least variable class. We found no evidence
  that the autoencoder detects the inferred fall class beyond that.
- At the SVM's false-alarm rate the autoencoder recalls almost none of the inferred falls
  (0.003 against 0.960).
- The ratio MSE / window variance was added after seeing the first results, so it is
  exploratory. It is consistent with flagging quiet windows (a trivial low-variance score
  reaches 1 − 0.196 = 0.804), and with the level kept it may also reflect level offsets.
  It is not reported as a detection result.
- Group 135 (fall recording, level outliers) is in fold 4. Excluding it changes that fold's
  AUC from 0.247 to 0.191, and the effect is small next to the overall result.
- We make no claim about what label 1 physically contains; the label mapping must be
  verified first. The result is consistent with label 1 being a low-motion class.

## Files

- `autoencoder_cv_nolevel.json`, `autoencoder_cv_keeplevel.json`: per-fold metrics.
- `autoencoder_oof_nolevel.npz`, `autoencoder_oof_keeplevel.npz`: out-of-fold scores with
  labels and group ids, for paired tests or group-bootstrap intervals.