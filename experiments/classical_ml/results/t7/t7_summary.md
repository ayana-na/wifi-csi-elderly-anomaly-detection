# T7 feature exploration - findings are READ FROM FIGURES/TABLES, not conclusions

Class numbers: mapping to activities is UNCONFIRMED (T2).

## Per-antenna bands
See `band_analysis.csv/png`, `per_feature_profiles.png`. If level differs a lot between classes but also varies a lot between samples of one class, level may reflect recording session rather than activity (cannot be decided from this alone).

## Spectral
`class_power_spectra.png`, `stft_examples.png`. Frequency axis is cycles per step: the true sampling rate of the processed 250-step windows is not documented in what we have (assumption A7).

## Level-PCA outliers
39 clips flagged (robust z > 8 or PC2 <= -30). See `pca_level_outliers.csv` (group id, label, original file position). If one group holds most of them, the outlier is one recording/session (a recording-condition fingerprint), not an activity effect.

## PCA
`pca.png`. Compare the level scatter with the dynamics scatter: clusters in level space that do not follow class may indicate session/baseline structure.

## Feature-set comparison (RF, validation, 1 seed)

| features | n_features | acc | macro_f1 |
|---|---|---|---|
| level | 90 | 0.895 | 0.875 |
| dyn | 270 | 0.885 | 0.844 |
| dyn+smooth | 270 | 0.839 | 0.805 |
| spectral | 720 | 0.775 | 0.708 |
| spectral_ant | 24 | 0.735 | 0.662 |
| dyn+smooth+spectral | 990 | 0.848 | 0.803 |
| both+smooth | 360 | 0.909 | 0.885 |
| dyn+smooth+spectral_ant | 294 | 0.871 | 0.838 |

Differences of about 0.02 or less are not evidence of a difference (see T11). Note: spectral/dynamics sets ignore static level; level-containing sets are fragile to level shift (see T6).

## RF importance
`rf_top_features.png`, `rf_grouped_permutation.png`. Grouped permutation shuffles a whole feature group at once so correlated features do not hide each other. Importance = what THIS model uses, not proof of what is physically meaningful.

| group | n_features | macro_f1_drop_mean | sd |
|---|---|---|---|
| antenna 0 | 360 | 0.547 | 0.016 |
| family:dyn | 270 | 0.435 | 0.025 |
| level:mean | 90 | 0.374 | 0.008 |
| family:level | 90 | 0.367 | 0.012 |
| antenna 1 | 360 | 0.283 | 0.020 |
| dyn:meanabsdiff | 90 | 0.244 | 0.009 |
| antenna 2 | 360 | 0.178 | 0.016 |
| family:spectral | 720 | 0.147 | 0.012 |
| spectral:band3 | 90 | 0.050 | 0.009 |
| dyn:maxabsdiff | 90 | 0.029 | 0.010 |
| spectral:logpower | 90 | 0.017 | 0.004 |
| spectral:band4 | 90 | 0.014 | 0.004 |
| dyn:std | 90 | 0.012 | 0.007 |
| spectral:band0 | 90 | 0.002 | 0.001 |
| spectral:centroid | 90 | 0.002 | 0.002 |
