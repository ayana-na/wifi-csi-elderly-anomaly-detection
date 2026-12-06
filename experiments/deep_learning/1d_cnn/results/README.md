# 1D-CNN Validation Results

Validation results for the 1D-CNN trained on UT-HAR CSI data.

## Setup

- Input shape: `(250, 90)`
- Number of classes: 7 (numeric labels 0–6)
- Training samples: 3,181
- Validation samples: 801
- Model parameters: 215,623
- Evaluation split: official group-aware development split

## Validation metrics

| Metric | Value |
|---|---:|
| Accuracy | 0.9501 |
| Macro-F1 | 0.9294 |
| Weighted-F1 | 0.9502 |
| Loss | 0.2112 |

## Files

- `validation_results.json`: overall validation metrics and experiment metadata
- `classification_report.csv`: per-class precision, recall, F1-score, and support
- `confusion_matrix.csv`: validation confusion matrix (rows = true labels, columns = predicted labels)
- `training_log.csv`: per-epoch training and validation metrics

## Important notes

- The locked test set was not accessed.
- Class labels are kept numeric (0–6); semantic class names have not yet been confirmed.
- These are validation results, not final test results.
