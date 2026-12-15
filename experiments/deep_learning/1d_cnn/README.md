# 1D-CNN optimisation and robustness experiment

This experiment extends the existing 1D-CNN training work. It does not replace the original training notebook or the already committed model.

## What is included

- `cnn_cv_oof.py`: grouped five-fold out-of-fold evaluation of the baseline CNN, aligned to the same development rows and folds used by the classical T11 experiments.
- `cnn_optimize.py`: compares pre-declared CNN variants (`base`, `aug`, `center`, `aug_center`, `aug_reg`) under the same simulated perturbation conditions and seeds as the classical pipeline. It uses a group-held-out early-stopping subset within each training fold and saves resumable fold models and predictions.
- `cnn_stress.py`: evaluates saved CNN models under gain changes, a dead antenna, and simulated packet loss. It can also refit the selected classical reference on each fold for a like-for-like comparison.
- `CNN_Optimization_Task2.ipynb`: Google Colab workflow that writes/runs the scripts, displays comparisons, trains a final development-only model, checks inference speed, and packages compact result files.

## Evaluation safeguards

- Rows marked `cv_fold == -1` are excluded from model fitting, early stopping, model selection, and reported evaluation. The loader reads the combined arrays to preserve the original row indexing, but those locked-test rows are not passed to a model or scored.
- Group-aware folds and group-held-out early stopping are used to reduce leakage from overlapping CSI windows.
- The classical and CNN comparisons use matching development rows, fold assignments, perturbation definitions, and random seeds.
- Noise, gain, antenna failure, and packet-loss tests are simulations. They do not demonstrate generalization to new people, rooms, devices, or real elderly homes.
- Class labels remain numeric (0–6); semantic mappings must be treated as unconfirmed unless verified independently.

## Running in Google Colab

1. Open `CNN_Optimization_Task2.ipynb` in Colab and connect Google Drive.
2. Ensure the UT-HAR processed files and the group-split workbook are present at the paths configured in the notebook.
3. Run the notebook from top to bottom. Use a GPU runtime where available.
4. Results and resumable fold artifacts are written to `/content/drive/MyDrive/cnn_opt`; they are intentionally not committed to Git because they are generated artifacts and may be large.
5. If a session disconnects, rerun setup and the interrupted experiment cell. Completed folds are reused.

The notebook expects the repository's `src/classical_ml/wifisense_ml` package and the T11 OOF predictions produced by the classical-ML workflow. It installs `openpyxl`, `xgboost`, and `catboost`; TensorFlow and the core scientific Python packages must also be available in the Colab runtime.

## Outputs

The workflow produces fold predictions and model files, CNN ranking and paired-comparison tables, noise-robustness plots, stress-test tables, and a final `cnn_final.keras` model with a model card. The final model is trained using development data only; the locked test partition remains untouched for the project's final evaluation.
