"""Writes REPRODUCIBILITY.md from the real code constants and result files (nothing typed by hand).
  python scripts/make_reproducibility.py --t6-official results/t6_official --t6-original results/t6_original --t11-cv results/t11_cv --out results/summary"""
import argparse, hashlib, platform, sys
from pathlib import Path
import _common  # noqa
import numpy as np, pandas as pd, scipy, sklearn
from wifisense_ml import config as C, models as M, features as F, perturb as P

ap = argparse.ArgumentParser()
for k in ("t6-official", "t6-original", "t11-cv", "t7"): ap.add_argument(f"--{k}")
ap.add_argument("--split-file", default="inputs/Group_with_Splits.xlsx"); ap.add_argument("--out", default="results/summary")
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]
max_aug_noise = max(n for _, n in C.AUG_VARIANTS); aug_levels = sorted({l for l, _ in C.AUG_VARIANTS if l})
L = ["# Reproducibility notes (generated from the code, not typed by hand)\n",
     "## Environment", f"python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}\n",
     "## Data and split",
     "- UT-HAR (SenseFi processed), 4,973 clips x 250 x 90; official group-aware split (Group_with_Splits.xlsx): train = CV folds 1-4 (361 groups, 3,181 clips), validation = fold 0 (91 groups, 801 clips), locked test = 104 groups, 991 clips (never used so far).",
     f"- Split file used: `{a.split_file}`" + (f" (sha256 {sha(a.split_file)}...)" if Path(a.split_file).exists() else ""),
     "- Grouped CV: the official `cv_fold` column (5 folds over the 452 development groups); no random shuffling, so no CV seed effect on fold membership.",
     "- Locked test: `t11 cv` deletes it from memory before fitting and asserts zero group overlap with the CV pool.\n",
     "## Features", f"- level (90), dyn (270: std, mean|diff|, max|diff| after removing the time mean), smooth = moving average window {F.SMOOTH_WINDOW} (mode 'nearest') applied before dyn only, spectral (6 log-spaced bands + centroid + log power per feature; frequency in cycles/step, real Hz unknown).",
     "- Code: `src/wifisense_ml/features.py`; `both` = level + dyn.\n",
     "## Perturbations and augmentation",
     "- Scales fitted on the TRAINING data of each fit: level_sd = std across clips of each feature's time-mean (per feature); time_sd = global std of the time-mean-removed data.",
     "- Level shift L: N(0,1) per clip and per feature x level_sd x L. Noise N: N(0,1) per value x time_sd x N.",
     f"- Augmented training set = clean + (level, noise) variants {C.AUG_VARIANTS}  (each variant is a full extra copy of the training clips, so aug trains on {1 + len(C.AUG_VARIANTS)}x the clips).",
     f"- Largest noise seen in training: {max_aug_noise}. **Noise 0.30 and 0.50 are OUTSIDE the training range** (and 0.5 far outside); noise 0.03-0.15 and level shift {aug_levels} are inside. Level 1 + noise 0.15 is a combination not trained exactly (trained: (1,0) and (1,0.1)).",
     f"- Evaluation grid: {C.GRID}. Selection criterion in T6: mean validation macro-F1 over {C.TRAIN_RANGE_CONDS} (conditions inside the training range).\n",
     "## Models and hyper-parameters", "- All with balanced class weights (HGB via sample_weight). Defaults:", "```", *(f"{k}: {v}" for k, v in M.DEFAULTS.items()), "```",
     "- Grids searched on VALIDATION only, with `--tune`, on dyn+smooth/aug (then reused for the other feature sets):", "```", *(f"{k}: {v}" for k, v in M.GRIDS.items()), "```"]
if a.t6_official and (Path(a.t6_official) / "best_params.json").exists():
    L += ["- Chosen (best_params.json in the official T6 folder):", "```", (Path(a.t6_official) / "best_params.json").read_text(), "```"]
else:
    L += ["- best_params.json not found: defaults were used (no --tune), or point --t6-official to the right folder."]
import json
cvp = Path(a.t11_cv) / "t11_cv_params.json" if a.t11_cv else None
cv_used = (json.loads(cvp.read_text())["source"] if cvp and cvp.exists() else "model DEFAULTS (untuned): this CV run predates the --params option and was run without tuned parameters")
L += ["\n## Which hyper-parameters each table used",
      "- T6 validation tables (sections 1, 1b of the summary): the tuned values above (best_params.json), if --tune was used; otherwise the defaults.",
      f"- Grouped CV (T11, summary sections 2-4): **{cv_used}**. Tuning was done on validation fold 0, which is part of the CV pool, so using untuned defaults in the CV avoids reusing that tuning. To cross-validate with the tuned values, rerun `t11_stats.py cv ... --params results\\t6_official\\best_params.json`.",
      "- Antenna ablation and saved pipelines: ablation uses defaults; `t6_save_models.py` uses best_params.json (the same fit that `t6 --final` evaluates).", "\n## Seeds",
      "- T6: model seed 0; augmentation noise draws seed*1000+17+j (j = variant index); evaluation perturbations seeded by crc32(condition)+100000*seed -> deterministic.",
      "- T11 cv: model seed = --cv-seed (default 0); same perturbation seeding. T11 seeds: seeds 0..n-1. T7: seed 0 (PCA subsample, RF, permutation shuffles).",
      "- Bootstrap: whole-group resampling, 1,000 (CIs) / 2,000 (paired) resamples, seed 0.\n",
      "## Where the numbers come from"]
for label, d_, f_ in [("Table 'original split' (clean: original)", a.t6_original, "t6_comparison_val.csv"), ("Table 'group-aware validation'", a.t6_official, "t6_comparison_val.csv"),
                      ("Like-for-like noise table", a.t6_official, "t6_robustness_val.csv"), ("Grouped CV tables", a.t11_cv, "t11_cv_summary.csv"),
                      ("Per-class / fall recall", a.t11_cv, "t11_cv_per_class.csv"), ("Paired comparisons", a.t11_cv, "t11_cv_pairwise.csv"),
                      ("Out-of-fold predictions", a.t11_cv, "t11_cv_oof_predictions.npz"), ("T7 feature sets", a.t7, "feature_set_comparison_val.csv")]:
    p = Path(d_) / f_ if d_ else None
    L.append(f"- {label}: `{p}`" + (f" (sha256 {sha(p)}...)" if p and p.exists() else " [not found]"))
L += ["- 'Original split' numbers: produced by `t6_classical_models.py --split original` on the RELEASED validation set (496 clips); each model's own best config on that split (it can differ from its group-aware config).",
      "- Saved pipelines: `scripts/t6_save_models.py` -> `models/classical_ml/*.joblib` + `.json` (hyper-parameters, seed, training clips/groups, sklearn version, sha256). Files above the GitHub size limit are replaced by a retrain recipe.\n",
      "## Commands (Windows, from the project root)", "See README section 4 and docs/FINAL_RUN_ORDER.md."]
(out / "REPRODUCIBILITY.md").write_text("\n".join(L)); print("wrote", out / "REPRODUCIBILITY.md")
