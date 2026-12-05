"""Save the FINAL trained pipelines (feature code + classifier) for each model's T6-selected configuration.
Default --train-on train: the SAME fit that `t6 --final` evaluates on the locked test (train folds only).
--train-on dev: train on train+val (all development groups) - for shipping/dashboard; say so in the report.
Never touches the locked test. Files > --max-mb are not kept (GitHub limit) - a retrain recipe is written instead."""
import argparse, json, hashlib, sys, platform
from pathlib import Path
import numpy as np, joblib, sklearn
from _common import get_data, add_split_args
import pandas as pd
from wifisense_ml.runner import Runner
from wifisense_ml.models import DEFAULTS
from wifisense_ml.pipeline import FeaturePipeline
from wifisense_ml.config import AUG_VARIANTS

ap = argparse.ArgumentParser(); ap.add_argument("--data-root", required=True); add_split_args(ap)
ap.add_argument("--selected-from", required=True, help="results/t6_official/t6_comparison_val.csv")
ap.add_argument("--params", default=None, help="best_params.json (default: next to --selected-from)")
ap.add_argument("--out", default="results/models"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--train-on", choices=["train", "dev"], default="train"); ap.add_argument("--max-mb", type=float, default=90)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
d = get_data(a)
for k in ("X_test", "y_test"): d.pop(k, None)                       # locked test never used
if a.train_on == "dev":
    d["X_train"] = np.concatenate([d["X_train"], d["X_val"]]); d["y_train"] = np.concatenate([d["y_train"], d["y_val"]])
    if "g_train" in d: d["g_train"] = np.concatenate([d["g_train"], d["g_val"]])
d.pop("X_val", None)
R = Runner(dict(X_train=d["X_train"], y_train=d["y_train"]))
pj = Path(a.params) if a.params else Path(a.selected_from).parent / "best_params.json"
R.params = json.loads(pj.read_text()) if pj.exists() else {}
sel = {r.model: tuple(r.config.replace(" ", "").split("/")) for r in pd.read_csv(a.selected_from).itertuples()}
n_groups = len(set(d["g_train"])) if "g_train" in d else None
for m, (spec, mode) in sel.items():
    mdl, secs = R.fit(spec, mode, m, a.seed)
    pipe = FeaturePipeline(spec, mode, m, mdl, info=dict(seed=a.seed, train_on=a.train_on))
    name = f"{m}_{spec.replace('+', '-')}_{mode}_{a.train_on}"; f = out / f"{name}.joblib"
    joblib.dump(pipe, f, compress=3); mb = f.stat().st_size / 1e6
    meta = dict(model=m, features=spec, train_mode=mode, hyperparameters={**DEFAULTS[m], **R.params.get(m, {})}, seed=a.seed, train_on=a.train_on,
                n_train_clips=int(len(d["y_train"])), n_train_groups=n_groups, augmentation_variants_level_noise=AUG_VARIANTS if mode == "aug" else None,
                fit_seconds=round(secs, 1), size_mb=round(mb, 1), sklearn=sklearn.__version__, python=platform.python_version(), split=d["split_desc"],
                load_with="import joblib; p = joblib.load(path)  # needs src/classical_ml/wifisense_ml on PYTHONPATH; p.predict(X[N,250,90])")
    if mb > a.max_mb:
        f.unlink(); meta["file"] = None
        meta["note"] = f"model file would be {mb:.0f} MB (> {a.max_mb} MB GitHub limit): not stored. Retrain deterministically with: python scripts/t6_save_models.py (same args, seed {a.seed})"
    else:
        meta["file"] = f.name; meta["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
        chk = joblib.load(f); Xs = R.d["X_train"][:20]; assert (chk.predict(Xs) == pipe.predict(Xs)).all()   # round-trip check
    (out / f"{name}.json").write_text(json.dumps(meta, indent=1, default=str)); print(f"[saved] {name}: {mb:.1f} MB", "(KEPT)" if meta["file"] else "(too large, recipe only)")
