# Classical ML, feature exploration and statistics (T6 / T7 / T11)
Owner: EDA & Feature Engineering Lead + Classical ML Engineer. Project: Wi-Fi CSI activity recognition (UT-HAR) for elderly home safety.

## 1. What this folder does (one paragraph)
It takes the UT-HAR clips (250 time steps x 90 CSI features), turns each clip into hand-built features (static LEVEL, MOVEMENT/dynamics, smoothed movement, spectral), trains classical models (Random Forest, KNN, SVM, gradient boosting) and measures how well they recognise 7 activities - on clean data and under simulated noise and level shifts - using the team's OFFICIAL group-aware split, so no recording appears on both sides of a train/test boundary.

## 2. Why the split matters (instructor remarks 1-2)
The released split cut each recording into windows that overlap by 80% and then shuffled them randomly, so ~80% of validation/test rows also appear in training (Perla). Accuracy on it rewards memorising near-duplicates. Perla grouped the 4,973 clips into 556 recordings (groups); Anthony built the official split from those groups:
- 452 development groups in 5 CV folds (train = folds 1-4 = 3,181 clips; validation = fold 0 = 801 clips) and 104 LOCKED-test groups (991 clips), single-use final exam.
- Files: `inputs/Group_with_Splits.xlsx` (canonical) and `locked_test_indices.npz` agree with Anthony's `data_loader.py`. `split_indices.npz` does NOT (969 vs 991 locked clips, different folds): the OLD version was inconsistent (969 vs 991 locked clips); Anthony regenerated it (v2, seed 42) and it now matches the xlsx exactly (verified with `check_official_split.py`). Only the regenerated file may be used. Check anytime: `python scripts/check_official_split.py --xlsx inputs/Group_with_Splits.xlsx --locked-npz <..> --split-npz <..>`

## 3. Definitions (identical to the team notebook DataGiven.ipynb)
| Name | Meaning |
|---|---|
| level | mean of each of the 90 features over time (static signal strength) |
| dyn | after removing each feature's time mean: std, mean abs step change, max abs step change (270 features) |
| smooth | moving average, window 9, applied before dyn |
| spectral (T7) | per-feature relative power in 6 log-spaced bands + centroid + log power (frequency in cycles/step; real Hz unknown) |
| level shift L | N(0,1) per sample per feature x level_sd x L (mimics another room/device baseline) |
| noise N | N(0,1) x time_sd x N (time_sd = global std of mean-removed train data) |
| aug | training on clean + (L,N) = (0,.05),(0,.1),(0,.2),(1,0),(1,.1) |
All models use balanced class weights. Metric: macro-F1 (accuracy is misleading: classes are imbalanced, always-guess-biggest = 29.4%).

## 4. Commands (run from the project root; see docs/RUN_GUIDE.md for first-time setup)
    python scripts/check_official_split.py --xlsx inputs/Group_with_Splits.xlsx
    python scripts/verify_against_notebook.py --data-root <UT_HAR folder>
    python scripts/t7_feature_exploration.py --data-root <..> --split official --split-file inputs/Group_with_Splits.xlsx --groups-csv inputs/groups.csv --out results/t7
    python scripts/t6_classical_models.py --data-root <..> --split official --split-file inputs/Group_with_Splits.xlsx --groups-csv inputs/groups.csv --out results/t6_official --tune
    python scripts/t6_classical_models.py --data-root <..> --split original --out results/t6_original      # leaky baseline for comparison
    python scripts/t11_stats.py cv --data-root <..> --split official --split-file inputs/Group_with_Splits.xlsx --groups-csv inputs/groups.csv --out results/t11_cv
    python scripts/make_summary.py --t6-original results/t6_original --t6-official results/t6_official --t11-cv results/t11_cv --t7 results/t7 --out results/summary
    # AFTER the Dec 12 freeze, once only:
    python scripts/t6_classical_models.py ... --out results/t6_official --final --freeze-confirmed

## 5. What every output means
| File | What it gives |
|---|---|
| t6_comparison_val.csv / t6_report_tables.md | best (features, plain/aug) per model chosen on validation; macro-F1 clean, noise .15, shift+noise .15, noise .30 |
| t6_robustness_val.csv | full grid: every model x feature set x train mode x (level, noise) |
| t6_noise_robustness.png | macro-F1 vs noise; plain vs augmented training |
| t6_final_test*.csv, FINAL_TEST_DONE.json | the one-time locked-test result and its lock |
| t7 figures | csv images, band analysis, power spectra, STFT, PCA, RF importance (see t7_summary.md) |
| feature_set_comparison_val.csv | which feature families carry the information |
| t11_cv_summary.csv / t11_cv_report.md | mean +- sd over the 5 official folds, CIs that resample whole recordings, paired tests vs RF |
| RESULTS_SUMMARY.md, slack_message.txt | auto-built from the above (no invented numbers) |

## 6. How to read results (and what we can/cannot claim)
- Released split -> group-aware split: the macro-F1 drop is consistent with leakage (not an exact like-for-like: the two validation sets differ). The group-aware number is the honest one.
- Level features are strongest on a leaky split but break under a level shift (reference: 0.954 -> 0.162 as shift grows) - level may be a session signature. Motion features are immune to level shifts by construction but fragile to noise, because step-to-step differences amplify white noise; smoothing + augmentation recover most of it inside the noise range seen in training and fail beyond it.
- A difference between two models is a finding only if the paired group-bootstrap CI excludes 0 (95% CI, and also Bonferroni-adjusted / Holm for the 3 comparisons). 'No evidence of a difference' does not mean 'equal'. Validation numbers are selection-biased (configs chosen on validation): the grouped CV is the main result.
- We CANNOT claim: works in a new room/person/hardware (only simulated perturbations); sees through walls (no wall data); the label names are confirmed (Perla: consistent but not confirmed by SenseFi); results are stable beyond 5 folds of one dataset recorded in one environment.
- Locked test: single use, only after the Dec 12 freeze; never choose or retune a model because of it. The team notebook already used the OLD released test once; that result is not a final exam.

## 7. Likely questions
- *Why not accuracy?* Imbalance; macro-F1 treats each class equally.
- *Why Random Forest on hand features?* Transparent baseline for the CNN and anomaly detector; same features as the notebook.
- *Why did scores drop?* Group-aware split removes near-duplicate windows. Expected - main finding.
- *Why augmentation?* Teaches the model noise/level variation; works only inside the simulated range.
- *Which label is fall?* 1, inferred (Perla: matches the original code's label order and the SenseFi README, but SenseFi never states it, so always write names as "(inferred)"; the data also cannot tell sit down (5) from stand up (6)). It is also the calmest class by movement - plausible if the window shows the person lying still afterwards.
- *Why group bootstrap?* Clips of one recording are correlated; resampling clips would make CIs too narrow.
- *Is the test set used?* No, until the Dec 12 freeze.

## 8. Layout
`src/wifisense_ml/` library (data_io, features, perturb, models, runner, groups, stats_utils) - `scripts/` runnable steps - `inputs/` groups.csv + official split - `results/` outputs - `docs/` guides. Only `data_io.py`, `features.py`, `perturb.py` would need swapping to use another loader.

## 9. Added after Aya's review (see docs/FINAL_RUN_ORDER.md for the commands)
| Aya's point | Where it is answered |
|---|---|
| 1 CV used only development groups | `t11_cv_pool.txt`, assertion in `t11_stats.py cv` (locked arrays deleted before fitting) |
| 2 per-class recall/F1 + confusion + group-bootstrap CIs | `t11_cv_per_class.csv`, `t11_cv_fall_recall.csv`, `t11_cv_confusion_selected.png` |
| 3 selected configs cross-validated + paired vs RF | `t11 cv --selected-from results/t6_official/t6_comparison_val.csv` -> `t11_cv_pairwise*.csv` |
| 4 all configs in the summary + trade-off sentence | `RESULTS_SUMMARY.md` section 2 (auto) |
| 5 reproducibility + saved pipelines | `results/summary/REPRODUCIBILITY.md`, `scripts/t6_save_models.py` -> `models/classical_ml` |
| 6 wording | summary sections 1 and 1b, 'no evidence of a difference' |
| 7 antenna ablation | `scripts/t7_antenna_ablation.py` |
| 8 PCA outliers | `results/t7/pca_level_outliers.csv`, `pca_level_outliers.png` |
| 9 multiple comparisons | Bonferroni-adjusted CI + Holm p in every paired table |
