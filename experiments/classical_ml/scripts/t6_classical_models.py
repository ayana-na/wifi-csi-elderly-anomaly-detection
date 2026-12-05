"""T6 - Classical models (RF, KNN, SVM, HistGradientBoosting) on the SAME features and
perturbation grid as report section 4.5. Selection on VALIDATION only; test is run ONCE (--final)."""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
from _common import get_data, add_split_args
import matplotlib.pyplot as plt
from wifisense_ml.config import GRID, TRAIN_RANGE_CONDS, FINAL_CONDS
from wifisense_ml.data_io import load_ut_har, stratified_subsample
from wifisense_ml.runner import Runner
from wifisense_ml.models import MODEL_NAMES, GRIDS
from wifisense_ml.metrics import score, per_class_f1
from wifisense_ml.stats_utils import md_table

DEFAULT_SPECS = ["level", "dyn", "dyn+smooth", "both", "both+smooth"]

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", required=True, help="folder with data/ and label/, or a .zip")
add_split_args(ap)
ap.add_argument("--out", default="results/t6")
ap.add_argument("--models", nargs="+", default=MODEL_NAMES)
ap.add_argument("--specs", nargs="+", default=DEFAULT_SPECS)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--train-frac", type=float, default=1.0, help="<1 for quick tests / slow SVM")
ap.add_argument("--tune", action="store_true", help="small hyper-parameter search on VALIDATION (dyn+smooth, aug)")
ap.add_argument("--final", action="store_true", help="ONE-TIME test-set evaluation of the val-selected configs")
ap.add_argument("--freeze-confirmed", action="store_true", help="official split only: team model freeze (Dec 12) has happened")
ap.add_argument("--force-final", action="store_true", help="override the one-time lock (you must say so in the report)")
a = ap.parse_args()
if a.final and a.split == "official" and not a.freeze_confirmed:
    raise SystemExit("LOCKED TEST SET: not before the team's model freeze (Dec 12). Re-run with --freeze-confirmed when Aya confirms the freeze.")
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

data = stratified_subsample(get_data(a), a.train_frac, a.seed)
R = Runner(data)
print(f"[scales] level_sd mean={R.scales.level_scale.mean():.4g}  time_sd={R.scales.noise_scale:.4g}")
yv = data["y_val"]
params_file = out / "best_params.json"

# ---------------------------------------------------------------- tuning (validation only)
if a.tune:
    best = {}
    for m in a.models:
        rows = []
        for p in GRIDS[m]:
            mdl, _ = R.fit("dyn+smooth", "aug", m, a.seed, params=p)
            preds = R.predict_conds(mdl, "dyn+smooth", a.seed, TRAIN_RANGE_CONDS)
            sc = np.mean([score(yv, preds[c])["macro_f1"] for c in TRAIN_RANGE_CONDS])
            rows.append((sc, p)); print(f"[tune] {m} {p} -> mean val macro-F1 {sc:.4f}")
        best[m] = max(rows, key=lambda r: r[0])[1]
    params_file.write_text(json.dumps(best, indent=1))
if params_file.exists():
    R.params = json.loads(params_file.read_text())
    print("[params] using", R.params)

# ---------------------------------------------------------------- validation robustness grid
res_csv = out / "t6_robustness_val.csv"
if not a.final or not res_csv.exists():
    rows = []
    for spec in a.specs:
        for mode in ("plain", "aug"):
            for m in a.models:
                mdl, secs = R.fit(spec, mode, m, a.seed)
                preds = R.predict_conds(mdl, spec, a.seed, GRID)
                for c in GRID:
                    s = score(yv, preds[c])
                    rows.append(dict(model=m, spec=spec, train=mode, level=c[0], noise=c[1], seed=a.seed, fit_sec=round(secs, 1), **s))
                print(f"[val] {m:4s} {spec:12s} {mode:5s} clean F1={rows[-len(GRID)]['macro_f1']:.3f} "
                      f"noise.15 F1={rows[-len(GRID)+3]['macro_f1']:.3f} ({secs:.0f}s)")
            R._c = {k: v for k, v in R._c.items() if k[0] == "ev"}   # free train feats, keep eval feats
        R.drop_cache()
    df = pd.DataFrame(rows)
    df.to_csv(res_csv, index=False)
else:
    df = pd.read_csv(res_csv)

# tables
df["cond"] = list(zip(df.level, df.noise))
sel = df[df.apply(lambda r: (r.level, r.noise) in TRAIN_RANGE_CONDS, axis=1)] \
    .groupby(["model", "spec", "train"]).macro_f1.mean().rename("sel_score").reset_index()
best = sel.loc[sel.groupby("model").sel_score.idxmax()].reset_index(drop=True)
print("\n[selected on validation: mean macro-F1 over in-training-range conditions]\n", best.to_string(index=False))

def cell(m, s, t, c):
    r = df[(df.model == m) & (df.spec == s) & (df.train == t) & (df.level == c[0]) & (df.noise == c[1])]
    return float(r.macro_f1.iloc[0]) if len(r) else np.nan

cols = [(0, 0), (0, 0.15), (1, 0.15), (0, 0.3)]
cmp_rows = [dict(model=r.model, config=f"{r.spec} / {r.train}", sel_score=r.sel_score,
                 **{f"F1 L{c[0]} N{c[1]}": cell(r.model, r.spec, r.train, c) for c in cols}) for r in best.itertuples()]
cmp_df = pd.DataFrame(cmp_rows)
cmp_df.to_csv(out / "t6_comparison_val.csv", index=False)
with open(out / "t6_report_tables.md", "w") as f:
    f.write("# T6 validation results (macro-F1). Single split, single seed: differences of about 0.02 or less are not evidence of a difference (see T11). Validation numbers are selection-biased (configs were chosen on validation): the grouped CV (T11) is the main result.\n")
    f.write(f"\nSplit used: {data['split_desc']}\n")
    f.write("\n## Best configuration per model (selected on validation)\n\n" + md_table(cmp_df) + "\n")
    for m in a.models:
        sub = df[df.model == m].pivot_table(index=["level", "noise"], columns=["spec", "train"], values="macro_f1")
        sub.columns = [f"{s} {t}" for s, t in sub.columns]
        f.write(f"\n## {m}: macro-F1 by (level, noise) - plain = trained clean, aug = trained with augmentation\n\n")
        f.write(md_table(sub.reset_index()) + "\n")
    f.write("\nCaveats: simulated perturbations only; no new room/person/device; possible window-overlap leakage (report 4.3); "
            "class meaning unconfirmed (T2).\n")

# chart
fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, mode in zip(axs, ("plain", "aug")):
    for m in a.models:
        sub = df[(df.model == m) & (df.spec == "dyn+smooth") & (df.train == mode) & (df.level == 0)].sort_values("noise")
        if len(sub):
            ax.plot(sub.noise, sub.macro_f1, "o-", label=m)
    ax.set_title(f"dyn+smooth, trained {mode}"); ax.set_xlabel("noise level"); ax.grid(alpha=.3)
axs[0].set_ylabel("validation macro-F1"); axs[0].legend()
plt.tight_layout(); plt.savefig(out / "t6_noise_robustness.png", dpi=150); plt.close()

# ---------------------------------------------------------------- final test (ONCE)
if a.final:
    lock = out / "FINAL_TEST_DONE.json"
    if lock.exists() and not a.force_final:
        raise SystemExit(f"REFUSED: test set already used ({lock}). Rule from report 4.6: do not re-run/re-tune on test. "
                         "Use --force-final only if you will state it in the report.")
    yt = data["y_test"]; rows = []; pcs = []
    for r in best.itertuples():
        mdl, _ = R.fit(r.spec, r.train, r.model, a.seed)
        preds = R.predict_conds(mdl, r.spec, a.seed, FINAL_CONDS, split="test")
        for c in FINAL_CONDS:
            rows.append(dict(model=r.model, config=f"{r.spec} / {r.train}", level=c[0], noise=c[1], **score(yt, preds[c])))
        pcs.append(dict(model=r.model, config=f"{r.spec} / {r.train}", **{f"F1_class{k}": v for k, v in enumerate(per_class_f1(yt, preds[(0, 0)]))}))
        R.drop_cache()
    pd.DataFrame(rows).to_csv(out / "t6_final_test.csv", index=False)
    pd.DataFrame(pcs).to_csv(out / "t6_final_test_per_class_clean.csv", index=False)
    lock.write_text(json.dumps(dict(split=data["split_desc"], date=time.ctime(), selected=best.to_dict("records"), seed=a.seed, train_frac=a.train_frac)))
    print(pd.DataFrame(rows).to_string(index=False)); print("[final] test set used. Do not retune because of this result.")
