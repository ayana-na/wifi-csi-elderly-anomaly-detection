# Results summary (auto-generated from the result files; all macro-F1)

**How to read:** configurations were chosen on validation, so validation numbers are selection-biased. The grouped cross-validation (development groups only) is the main result. The locked test set has not been used. Differences are called findings only when the paired interval excludes 0; 'no evidence of a difference' does not mean 'equal'.

**CV pool:** development data only: 452 groups, 3982 clips (train + validation of the official split). Locked-test groups excluded: 104 groups, 991 clips; group overlap with the CV pool = 0 (asserted). The locked-test arrays were deleted from memory before any model was fitted.

**Hyper-parameters:** T6 validation tables use the tuned values (best_params.json); the grouped CV below uses default (untuned) hyper-parameters - see REPRODUCIBILITY.md.

## 1. Validation: released (leaky) split vs official group-aware split (each model's own selected config)

| model | config (original split) | config (group-aware) | clean: original | clean: group-aware | change | noise .15: group-aware | noise .30: group-aware (as selected) |
|---|---|---|---|---|---|---|---|
| HGB | both / aug | both+smooth / aug | 0.958 | 0.891 | -0.066 | 0.896 | 0.778 |
| KNN | both / aug | both+smooth / aug | 0.976 | 0.916 | -0.061 | 0.914 | 0.849 |
| RF | both / aug | both / aug | 0.934 | 0.888 | -0.046 | 0.880 | 0.423 |
| SVM | both+smooth / aug | both+smooth / aug | 0.981 | 0.935 | -0.046 | 0.927 | 0.910 |

The lower scores are consistent with leakage in the released split, but this is not an exact like-for-like measurement: the two validation sets differ (496 released clips vs 801 group-aware clips) and each model's selected config can differ. Source of the 'original' numbers: `results\t6_original/t6_comparison_val.csv` (`--split original`, released validation set). **The noise 0.30 column compares different configs** (e.g. RF's selected config has no smoothing); like-for-like numbers are in table 1b.

## 1b. Like-for-like noise robustness (same config for every model, validation)

| config | model | noise 0 | noise 0.15 | noise 0.3 | noise 0.5 |
|---|---|---|---|---|---|
| both+smooth/aug | HGB | 0.891 | 0.896 | 0.778 | 0.276 |
| both+smooth/aug | KNN | 0.916 | 0.914 | 0.849 | 0.351 |
| both+smooth/aug | RF | 0.878 | 0.871 | 0.751 | 0.191 |
| both+smooth/aug | SVM | 0.935 | 0.927 | 0.910 | 0.364 |
| dyn+smooth/aug | HGB | 0.843 | 0.845 | 0.636 | 0.174 |
| dyn+smooth/aug | KNN | 0.855 | 0.838 | 0.659 | 0.244 |
| dyn+smooth/aug | RF | 0.838 | 0.836 | 0.621 | 0.178 |
| dyn+smooth/aug | SVM | 0.853 | 0.853 | 0.800 | 0.361 |
| both/aug | HGB | 0.892 | 0.881 | 0.668 | 0.072 |
| both/aug | KNN | 0.912 | 0.873 | 0.586 | 0.119 |
| both/aug | RF | 0.888 | 0.880 | 0.423 | 0.057 |
| both/aug | SVM | 0.907 | 0.910 | 0.891 | 0.102 |

## 2. Grouped 5-fold cross-validation, ALL configurations (mean ± sd over folds)

**clean**

| cfg | HGB | KNN | RF | SVM |
|---|---|---|---|---|
| both / aug | 0.870 ± 0.037 | 0.865 ± 0.027 | 0.849 ± 0.037 | 0.888 ± 0.030 |
| both / plain | 0.856 ± 0.020 | 0.874 ± 0.028 | 0.861 ± 0.042 | 0.902 ± 0.029 |
| both+smooth / aug | 0.868 ± 0.038 | 0.878 ± 0.033 | 0.848 ± 0.028 | 0.899 ± 0.023 |
| both+smooth / plain | 0.879 ± 0.020 | 0.873 ± 0.023 | 0.870 ± 0.024 | 0.914 ± 0.025 |
| dyn+smooth / aug | 0.819 ± 0.032 | 0.820 ± 0.038 | 0.809 ± 0.032 | 0.839 ± 0.018 |
| dyn+smooth / plain | 0.805 ± 0.028 | 0.812 ± 0.020 | 0.798 ± 0.035 | 0.831 ± 0.029 |
| level / plain | 0.844 ± 0.031 | 0.879 ± 0.031 | 0.850 ± 0.029 | 0.900 ± 0.038 |

**noise 0.15**

| cfg | HGB | KNN | RF | SVM |
|---|---|---|---|---|
| both / aug | 0.863 ± 0.029 | 0.852 ± 0.029 | 0.846 ± 0.033 | 0.887 ± 0.029 |
| both / plain | 0.617 ± 0.043 | 0.743 ± 0.031 | 0.674 ± 0.032 | 0.745 ± 0.034 |
| both+smooth / aug | 0.869 ± 0.029 | 0.874 ± 0.033 | 0.852 ± 0.025 | 0.898 ± 0.021 |
| both+smooth / plain | 0.851 ± 0.023 | 0.871 ± 0.021 | 0.859 ± 0.025 | 0.906 ± 0.025 |
| dyn+smooth / aug | 0.820 ± 0.032 | 0.808 ± 0.020 | 0.807 ± 0.029 | 0.834 ± 0.019 |
| dyn+smooth / plain | 0.727 ± 0.018 | 0.766 ± 0.036 | 0.727 ± 0.038 | 0.781 ± 0.016 |
| level / plain | 0.844 ± 0.030 | 0.879 ± 0.031 | 0.849 ± 0.030 | 0.900 ± 0.039 |

**noise 0.30 (outside training range)**

| cfg | HGB | KNN | RF | SVM |
|---|---|---|---|---|
| both / aug | 0.641 ± 0.044 | 0.588 ± 0.029 | 0.350 ± 0.048 | 0.864 ± 0.033 |
| both / plain | 0.215 ± 0.020 | 0.246 ± 0.022 | 0.100 ± 0.006 | 0.101 ± 0.017 |
| both+smooth / aug | 0.774 ± 0.016 | 0.841 ± 0.025 | 0.738 ± 0.020 | 0.888 ± 0.021 |
| both+smooth / plain | 0.653 ± 0.037 | 0.739 ± 0.041 | 0.665 ± 0.026 | 0.694 ± 0.024 |
| dyn+smooth / aug | 0.649 ± 0.014 | 0.675 ± 0.017 | 0.612 ± 0.022 | 0.798 ± 0.016 |
| dyn+smooth / plain | 0.341 ± 0.038 | 0.481 ± 0.023 | 0.378 ± 0.035 | 0.446 ± 0.009 |
| level / plain | 0.844 ± 0.033 | 0.879 ± 0.031 | 0.850 ± 0.030 | 0.900 ± 0.038 |

**level shift 1 + noise 0.15**

| cfg | HGB | KNN | RF | SVM |
|---|---|---|---|---|
| both / aug | 0.804 ± 0.034 | 0.841 ± 0.025 | 0.796 ± 0.025 | 0.856 ± 0.025 |
| both / plain | 0.397 ± 0.044 | 0.743 ± 0.032 | 0.504 ± 0.042 | 0.694 ± 0.039 |
| both+smooth / aug | 0.823 ± 0.028 | 0.861 ± 0.029 | 0.805 ± 0.023 | 0.861 ± 0.015 |
| both+smooth / plain | 0.564 ± 0.028 | 0.853 ± 0.022 | 0.707 ± 0.024 | 0.823 ± 0.016 |
| dyn+smooth / aug | 0.816 ± 0.024 | 0.807 ± 0.021 | 0.808 ± 0.023 | 0.829 ± 0.023 |
| dyn+smooth / plain | 0.723 ± 0.016 | 0.764 ± 0.033 | 0.726 ± 0.036 | 0.778 ± 0.020 |
| level / plain | 0.363 ± 0.025 | 0.719 ± 0.025 | 0.432 ± 0.027 | 0.453 ± 0.024 |

**Trade-off.** Level-only features reach 0.84-0.90 macro-F1 under grouped CV, above motion-only (smoothed dynamics with augmentation, 0.81-0.84), but drop to 0.36-0.72 under a simulated level shift (level 1 + noise 0.15). This trade-off is a caveat for any cross-room claim: the level may be a recording-condition fingerprint (all data come from one environment), so its high clean score does not show it will transfer.

## 3. Per-class out-of-fold results, SVM (both+smooth/aug, clean), 95% whole-group bootstrap intervals

| label | support | recall | precision | F1 |
|---|---|---|---|---|
| 0 | 526 | 0.886 [0.827, 0.936] | 0.912 [0.867, 0.948] | 0.899 [0.857, 0.930] |
| 1 | 354 | 0.960 [0.925, 0.988] | 0.926 [0.874, 0.965] | 0.943 [0.914, 0.968] |
| 2 | 1173 | 0.969 [0.955, 0.982] | 0.966 [0.945, 0.982] | 0.968 [0.955, 0.978] |
| 3 | 396 | 0.889 [0.818, 0.947] | 0.882 [0.823, 0.931] | 0.886 [0.837, 0.926] |
| 4 | 968 | 0.966 [0.944, 0.983] | 0.953 [0.924, 0.974] | 0.959 [0.942, 0.973] |
| 5 | 322 | 0.817 [0.746, 0.878] | 0.846 [0.764, 0.910] | 0.831 [0.770, 0.880] |
| 6 | 243 | 0.802 [0.726, 0.870] | 0.826 [0.751, 0.891] | 0.814 [0.756, 0.864] |

Label 1 is assumed to be fall (inferred, not confirmed by SenseFi). Confusion matrices: `t11_cv_confusion_selected.png`, `t11_cv_confusion_long.csv`.

**Fall (label 1, inferred) in the T6-selected config of each model**

| model | config | condition | fall_recall | fall_precision |
|---|---|---|---|---|
| HGB | both+smooth/aug | clean | 0.935 [0.893, 0.968] | 0.912 [0.858, 0.951] |
| HGB | both+smooth/aug | noise 0.15 | 0.929 [0.886, 0.967] | 0.922 [0.872, 0.956] |
| HGB | both+smooth/aug | noise 0.30 (outside training range) | 0.845 [0.787, 0.893] | 0.872 [0.806, 0.919] |
| HGB | both+smooth/aug | level shift 1 + noise 0.15 | 0.856 [0.804, 0.899] | 0.839 [0.776, 0.890] |
| KNN | both+smooth/aug | clean | 0.949 [0.911, 0.979] | 0.926 [0.879, 0.963] |
| KNN | both+smooth/aug | noise 0.15 | 0.949 [0.910, 0.979] | 0.913 [0.859, 0.949] |
| KNN | both+smooth/aug | noise 0.30 (outside training range) | 0.924 [0.880, 0.957] | 0.896 [0.839, 0.940] |
| KNN | both+smooth/aug | level shift 1 + noise 0.15 | 0.935 [0.892, 0.969] | 0.904 [0.851, 0.946] |
| RF | both/aug | clean | 0.949 [0.910, 0.977] | 0.882 [0.820, 0.926] |
| RF | both/aug | noise 0.15 | 0.932 [0.892, 0.964] | 0.904 [0.848, 0.943] |
| RF | both/aug | noise 0.30 (outside training range) | 0.209 [0.139, 0.282] | 0.987 [0.952, 1.000] |
| RF | both/aug | level shift 1 + noise 0.15 | 0.864 [0.808, 0.910] | 0.843 [0.777, 0.896] |
| SVM | both+smooth/aug | clean | 0.960 [0.925, 0.988] | 0.926 [0.874, 0.965] |
| SVM | both+smooth/aug | noise 0.15 | 0.960 [0.925, 0.986] | 0.937 [0.886, 0.974] |
| SVM | both+smooth/aug | noise 0.30 (outside training range) | 0.946 [0.906, 0.977] | 0.936 [0.886, 0.971] |
| SVM | both+smooth/aug | level shift 1 + noise 0.15 | 0.918 [0.875, 0.953] | 0.881 [0.821, 0.927] |

## 4. Paired comparisons against RF (out-of-fold, whole-group bootstrap)

Each table has 3 comparisons, so intervals are also shown Bonferroni-adjusted (`ci_*_adj`, 98.3%) and p-values Holm-adjusted. Neither adjustment makes 'no evidence' mean 'equal'.

**Like-for-like config both+smooth/aug L0 N0**

| comparison | dF1 | ci_lo | ci_hi | ci_lo_adj | ci_hi_adj | p_boot_holm | verdict | verdict_adjusted |
|---|---|---|---|---|---|---|---|---|
| KNN - RF | 0.029 | 0.012 | 0.044 | 0.010 | 0.047 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | 0.051 | 0.037 | 0.066 | 0.033 | 0.069 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | 0.019 | 0.008 | 0.031 | 0.005 | 0.034 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |

**Like-for-like config dyn+smooth/aug L0 N0**

| comparison | dF1 | ci_lo | ci_hi | ci_lo_adj | ci_hi_adj | p_boot_holm | verdict | verdict_adjusted |
|---|---|---|---|---|---|---|---|---|
| KNN - RF | 0.011 | -0.007 | 0.028 | -0.011 | 0.031 | 0.354 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| SVM - RF | 0.029 | 0.013 | 0.047 | 0.009 | 0.051 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | 0.009 | -0.003 | 0.022 | -0.006 | 0.025 | 0.354 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |

**Like-for-like config both+smooth/aug L0 N0.3**

| comparison | dF1 | ci_lo | ci_hi | ci_lo_adj | ci_hi_adj | p_boot_holm | verdict | verdict_adjusted |
|---|---|---|---|---|---|---|---|---|
| KNN - RF | 0.102 | 0.081 | 0.124 | 0.075 | 0.128 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | 0.149 | 0.128 | 0.172 | 0.123 | 0.177 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | 0.036 | 0.021 | 0.052 | 0.018 | 0.056 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |

**each model's T6-selected config, L0 N0** (each model's own T6-selected config)

| comparison | dF1 | ci_lo | ci_hi | ci_lo_adj | ci_hi_adj | p_boot_holm | verdict | verdict_adjusted |
|---|---|---|---|---|---|---|---|---|
| KNN - RF | 0.029 | 0.013 | 0.044 | 0.010 | 0.048 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | 0.051 | 0.038 | 0.065 | 0.035 | 0.069 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | 0.019 | 0.007 | 0.031 | 0.004 | 0.033 | 0.003 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |

**each model's T6-selected config, L0 N0.15** (each model's own T6-selected config)

| comparison | dF1 | ci_lo | ci_hi | ci_lo_adj | ci_hi_adj | p_boot_holm | verdict | verdict_adjusted |
|---|---|---|---|---|---|---|---|---|
| KNN - RF | 0.028 | 0.012 | 0.044 | 0.008 | 0.048 | 0.002 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | 0.052 | 0.037 | 0.068 | 0.034 | 0.070 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | 0.023 | 0.009 | 0.036 | 0.005 | 0.040 | 0.002 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |

## 5. T7: feature sets (RF, validation)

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

## 6. Antenna ablation (grouped CV, clean). Reliance ≠ necessity

| model | variant | n_features | level | noise | F1_mean | F1_sd | mean_change_vs_all | change_sd |
|---|---|---|---|---|---|---|---|---|
| RF | all | 360 | 0 | 0.000 | 0.848 | 0.028 | 0.000 | 0.000 |
| RF | noA0 | 240 | 0 | 0.000 | 0.825 | 0.032 | -0.024 | 0.022 |
| RF | noA1 | 240 | 0 | 0.000 | 0.821 | 0.015 | -0.027 | 0.023 |
| RF | noA2 | 240 | 0 | 0.000 | 0.823 | 0.033 | -0.026 | 0.012 |
| SVM | all | 360 | 0 | 0.000 | 0.899 | 0.023 | 0.000 | 0.000 |
| SVM | noA0 | 240 | 0 | 0.000 | 0.853 | 0.016 | -0.046 | 0.021 |
| SVM | noA1 | 240 | 0 | 0.000 | 0.857 | 0.026 | -0.042 | 0.022 |
| SVM | noA2 | 240 | 0 | 0.000 | 0.861 | 0.031 | -0.039 | 0.013 |

## 7. Level-PCA outliers

39 clips flagged; most common groups (group: clips): {275: 17, 62: 7, 371: 5}. Full list: `pca_level_outliers.csv`.
