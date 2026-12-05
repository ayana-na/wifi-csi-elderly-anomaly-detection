"""T7 add-on (Aya #7): does removing an antenna hurt? Permutation importance measures RELIANCE, not whether other antennas can compensate.
Grouped CV (official folds, development groups only). Variants: all | noA0 | noA1 | noA2 | onlyA0 | onlyA1 | onlyA2."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from _common import get_data, add_split_args
import matplotlib.pyplot as plt
from wifisense_ml.runner import Runner
from wifisense_ml.models import make_model, fit_model, MODEL_NAMES
from wifisense_ml.metrics import score
from wifisense_ml.features import feature_meta
from wifisense_ml.stats_utils import md_table, t_interval

ap = argparse.ArgumentParser(); ap.add_argument("--data-root", required=True); add_split_args(ap)
ap.add_argument("--out", default="results/t7_antenna"); ap.add_argument("--models", nargs="+", default=["RF", "SVM"])
ap.add_argument("--spec", default="both+smooth"); ap.add_argument("--mode", default="aug", choices=["plain", "aug"])
ap.add_argument("--conds", nargs="+", default=["0,0", "1,0.15"]); ap.add_argument("--variants", nargs="+", default=["all", "noA0", "noA1", "noA2"])
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
d = get_data(a)
if "f_train" not in d: raise SystemExit("needs --split official (cv_fold column)")
yp = np.concatenate([d["y_train"], d["y_val"]]); fp = np.concatenate([d["f_train"], d["f_val"]])
Xp = np.concatenate([d["X_train"], d["X_val"]])
for k in ("X_test", "X_train", "X_val"): d.pop(k, None)               # locked test never used
ant = np.array([m["antenna"] for m in feature_meta(a.spec)])
masks = {"all": np.ones(len(ant), bool), **{f"noA{k}": ant != k for k in range(3)}, **{f"onlyA{k}": ant == k for k in range(3)}}
conds = [tuple(float(v) for v in c.split(",")) for c in a.conds]; conds = [(int(l) if l == int(l) else l, n) for l, n in conds]
rows = []
for k in sorted(set(fp)):
    tr, te = np.where(fp != k)[0], np.where(fp == k)[0]
    R = Runner(dict(X_train=Xp[tr], y_train=yp[tr], X_val=Xp[te], y_val=yp[te]))
    Ftr, ytr = R.train_feats(a.spec, a.mode, a.seed)
    for m in a.models:
        for v in a.variants:
            mk = masks[v]; mdl = make_model(m, a.seed); fit_model(m, mdl, Ftr[:, mk], ytr)
            for c in conds:
                p = mdl.predict(R.eval_feats("val", a.spec, c, a.seed)[:, mk])
                rows.append(dict(fold=k, model=m, variant=v, n_features=int(mk.sum()), level=c[0], noise=c[1], **score(yp[te], p)))
            print(f"[fold {k}] {m} {v}")
    R.drop_cache()
raw = pd.DataFrame(rows); raw.to_csv(out / "antenna_ablation_per_fold.csv", index=False)
sm = []
for (m, v, l, n), g in raw.groupby(["model", "variant", "level", "noise"]):
    mu, sd, lo, hi = t_interval(g.macro_f1.values)
    base = raw[(raw.model == m) & (raw.variant == "all") & (raw.level == l) & (raw.noise == n)].sort_values("fold").macro_f1.values
    dlt = g.sort_values("fold").macro_f1.values - base
    sm.append(dict(model=m, variant=v, n_features=int(g.n_features.iloc[0]), level=l, noise=n, F1_mean=mu, F1_sd=sd, mean_change_vs_all=dlt.mean(), change_sd=dlt.std(ddof=1) if len(dlt) > 1 else np.nan))
sm = pd.DataFrame(sm); sm.to_csv(out / "antenna_ablation_summary.csv", index=False)
(out / "antenna_ablation.md").write_text("\n".join(["# Antenna ablation (grouped CV, development groups only)\n",
    f"Features {a.spec}/{a.mode}. `mean_change_vs_all` = per-fold change in macro-F1 vs using all antennas. A small change means the other antennas can compensate; "
    "a large permutation-importance drop alone does not show an antenna is necessary.\n", md_table(sm.round(3))]))
fig, ax = plt.subplots(figsize=(7, 4)); piv = sm[(sm.level == conds[0][0]) & (sm.noise == conds[0][1])].pivot(index="variant", columns="model", values="F1_mean")
piv.plot(kind="bar", ax=ax); ax.set_ylabel("macro-F1 (grouped CV, clean)"); ax.set_title("Antenna ablation"); plt.tight_layout(); plt.savefig(out / "antenna_ablation.png", dpi=150)
print("[done]", out)
