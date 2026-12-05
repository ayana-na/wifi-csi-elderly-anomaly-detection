# Reproducibility notes (generated from the code, not typed by hand)

## Environment
python 3.14.6, numpy 2.5.1, scipy 1.18.0, scikit-learn 1.9.0, pandas 3.0.5

## Data and split
- UT-HAR (SenseFi processed), 4,973 clips x 250 x 90; official group-aware split (Group_with_Splits.xlsx): train = CV folds 1-4 (361 groups, 3,181 clips), validation = fold 0 (91 groups, 801 clips), locked test = 104 groups, 991 clips (never used so far).
- Split file used: `inputs/Group_with_Splits.xlsx` (sha256 85fe9fc5a891...)
- Grouped CV: the official `cv_fold` column (5 folds over the 452 development groups); no random shuffling, so no CV seed effect on fold membership.
- Locked test: `t11 cv` deletes it from memory before fitting and asserts zero group overlap with the CV pool.

## Features
- level (90), dyn (270: std, mean|diff|, max|diff| after removing the time mean), smooth = moving average window 9 (mode 'nearest') applied before dyn only, spectral (6 log-spaced bands + centroid + log power per feature; frequency in cycles/step, real Hz unknown).
- Code: `src/wifisense_ml/features.py`; `both` = level + dyn.

## Perturbations and augmentation
- Scales fitted on the TRAINING data of each fit: level_sd = std across clips of each feature's time-mean (per feature); time_sd = global std of the time-mean-removed data.
- Level shift L: N(0,1) per clip and per feature x level_sd x L. Noise N: N(0,1) per value x time_sd x N.
- Augmented training set = clean + (level, noise) variants [(0, 0.05), (0, 0.1), (0, 0.2), (1, 0), (1, 0.1)]  (each variant is a full extra copy of the training clips, so aug trains on 6x the clips).
- Largest noise seen in training: 0.2. **Noise 0.30 and 0.50 are OUTSIDE the training range** (and 0.5 far outside); noise 0.03-0.15 and level shift [1] are inside. Level 1 + noise 0.15 is a combination not trained exactly (trained: (1,0) and (1,0.1)).
- Evaluation grid: [(0, 0), (0, 0.03), (0, 0.07), (0, 0.15), (0, 0.3), (0, 0.5), (1, 0), (1, 0.15)]. Selection criterion in T6: mean validation macro-F1 over [(0, 0), (0, 0.03), (0, 0.07), (0, 0.15), (1, 0), (1, 0.15)] (conditions inside the training range).

## Models and hyper-parameters
- All with balanced class weights (HGB via sample_weight). Defaults:
```
RF: {'n_estimators': 300, 'min_samples_leaf': 1}
KNN: {'n_neighbors': 5}
SVM: {'C': 10.0, 'gamma': 'scale'}
HGB: {'max_iter': 250, 'learning_rate': 0.1, 'max_leaf_nodes': 31}
LR: {'C': 1.0}
```
- Grids searched on VALIDATION only, with `--tune`, on dyn+smooth/aug (then reused for the other feature sets):
```
RF: [{'n_estimators': 300, 'min_samples_leaf': 1, 'max_features': 'sqrt'}, {'n_estimators': 300, 'min_samples_leaf': 1, 'max_features': 0.3}, {'n_estimators': 300, 'min_samples_leaf': 3, 'max_features': 'sqrt'}, {'n_estimators': 300, 'min_samples_leaf': 3, 'max_features': 0.3}]
KNN: [{'n_neighbors': 3}, {'n_neighbors': 5}, {'n_neighbors': 11}, {'n_neighbors': 21}]
SVM: [{'C': 1.0, 'gamma': 'scale'}, {'C': 1.0, 'gamma': 0.0008}, {'C': 10.0, 'gamma': 'scale'}, {'C': 10.0, 'gamma': 0.0008}, {'C': 100.0, 'gamma': 'scale'}, {'C': 100.0, 'gamma': 0.0008}]
HGB: [{'max_iter': 250, 'learning_rate': 0.05, 'max_leaf_nodes': 15}, {'max_iter': 250, 'learning_rate': 0.05, 'max_leaf_nodes': 31}, {'max_iter': 250, 'learning_rate': 0.1, 'max_leaf_nodes': 15}, {'max_iter': 250, 'learning_rate': 0.1, 'max_leaf_nodes': 31}]
LR: [{'C': 0.1}, {'C': 1.0}, {'C': 10.0}]
```
- Chosen (best_params.json in the official T6 folder):
```
{
 "RF": {
  "n_estimators": 300,
  "min_samples_leaf": 3,
  "max_features": "sqrt"
 },
 "KNN": {
  "n_neighbors": 11
 },
 "SVM": {
  "C": 10.0,
  "gamma": "scale"
 },
 "HGB": {
  "max_iter": 250,
  "learning_rate": 0.05,
  "max_leaf_nodes": 31
 }
}
```

## Which hyper-parameters each table used
- T6 validation tables (sections 1, 1b of the summary): the tuned values above (best_params.json), if --tune was used; otherwise the defaults.
- Grouped CV (T11, summary sections 2-4): **model DEFAULTS (untuned): this CV run predates the --params option and was run without tuned parameters**. Tuning was done on validation fold 0, which is part of the CV pool, so using untuned defaults in the CV avoids reusing that tuning. To cross-validate with the tuned values, rerun `t11_stats.py cv ... --params results\t6_official\best_params.json`.
- Antenna ablation and saved pipelines: ablation uses defaults; `t6_save_models.py` uses best_params.json (the same fit that `t6 --final` evaluates).

## Seeds
- T6: model seed 0; augmentation noise draws seed*1000+17+j (j = variant index); evaluation perturbations seeded by crc32(condition)+100000*seed -> deterministic.
- T11 cv: model seed = --cv-seed (default 0); same perturbation seeding. T11 seeds: seeds 0..n-1. T7: seed 0 (PCA subsample, RF, permutation shuffles).
- Bootstrap: whole-group resampling, 1,000 (CIs) / 2,000 (paired) resamples, seed 0.

## Where the numbers come from
- Table 'original split' (clean: original): `results\t6_original\t6_comparison_val.csv` (sha256 055859278ee6...)
- Table 'group-aware validation': `results\t6_official\t6_comparison_val.csv` (sha256 43e54872a065...)
- Like-for-like noise table: `results\t6_official\t6_robustness_val.csv` (sha256 c006ae982ac3...)
- Grouped CV tables: `results\t11_cv\t11_cv_summary.csv` (sha256 159f7b718cf3...)
- Per-class / fall recall: `results\t11_cv\t11_cv_per_class.csv` (sha256 a6801712d031...)
- Paired comparisons: `results\t11_cv\t11_cv_pairwise.csv` (sha256 3717796ade37...)
- Out-of-fold predictions: `results\t11_cv\t11_cv_oof_predictions.npz` (sha256 7f38e432e920...)
- T7 feature sets: `results\t7\feature_set_comparison_val.csv` (sha256 c959a591fb54...)
- 'Original split' numbers: produced by `t6_classical_models.py --split original` on the RELEASED validation set (496 clips); each model's own best config on that split (it can differ from its group-aware config).
- Saved pipelines: `scripts/t6_save_models.py` -> `models/classical_ml/*.joblib` + `.json` (hyper-parameters, seed, training clips/groups, sklearn version, sha256). Files above the GitHub size limit are replaced by a retrain recipe.

## Commands (Windows, from the project root)
See README section 4 and docs/FINAL_RUN_ORDER.md.