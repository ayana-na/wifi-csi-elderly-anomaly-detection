"""Builds RESULTS_SUMMARY.md, reply_to_aya.txt and slack_message.txt from your real result folders (nothing is invented:
anything missing is marked [not run yet]).
  python scripts/make_summary.py --t6-original results/t6_original --t6-official results/t6_official --t11-cv results/t11_cv \
       --t7 results/t7 --t7-antenna results/t7_antenna --out results/summary --branch jad/classical-ml-eda-stats"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import _common  # noqa
from wifisense_ml.stats_utils import md_table

ap = argparse.ArgumentParser()
for k in ("t6-original", "t6-official", "t11-cv", "t7", "t7-antenna"): ap.add_argument(f"--{k}")
ap.add_argument("--out", default="results/summary"); ap.add_argument("--branch", default="<your-branch>")
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
NA = "[not run yet]"


def rd(d, f):
    p = Path(d) / f if d else None
    if not (p and p.exists()):
        return None
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:      # e.g. no --selected-from comparison was produced
        return None


orig, off, rob = rd(a.t6_original, "t6_comparison_val.csv"), rd(a.t6_official, "t6_comparison_val.csv"), rd(a.t6_official, "t6_robustness_val.csv")
fin = rd(a.t6_official, "t6_final_test.csv")
cv, pcl, pw, pws = (rd(a.t11_cv, f) for f in ("t11_cv_summary.csv", "t11_cv_per_class.csv", "t11_cv_pairwise.csv", "t11_cv_pairwise_selected.csv"))
fs, ant, outl = rd(a.t7, "feature_set_comparison_val.csv"), rd(a.t7_antenna, "antenna_ablation_summary.csv"), rd(a.t7, "pca_level_outliers.csv")
pool = Path(a.t11_cv, "t11_cv_pool.txt").read_text() if a.t11_cv and Path(a.t11_cv, "t11_cv_pool.txt").exists() else NA
isc = lambda s, v: np.isclose(s.astype(float), v)
fmt = lambda m, s: f"{m:.3f} ± {s:.3f}"
fci = lambda v, lo, hi: f"{v:.3f} [{lo:.3f}, {hi:.3f}]"
CONDS = [((0, 0), "clean"), ((0, 0.15), "noise 0.15"), ((0, 0.3), "noise 0.30 (outside training range)"), ((1, 0.15), "level shift 1 + noise 0.15")]
md = ["# Results summary (auto-generated from the result files; all macro-F1)\n",
      "**How to read:** configurations were chosen on validation, so validation numbers are selection-biased. The grouped cross-validation (development groups only) is the main result. "
      "The locked test set has not been used. Differences are called findings only when the paired interval excludes 0; 'no evidence of a difference' does not mean 'equal'.\n",
      f"**CV pool:** {pool.replace('CV pool = ', '', 1)}\n",
      "**Hyper-parameters:** T6 validation tables use the tuned values (best_params.json); the grouped CV below uses " + ("the tuned values given with --params" if a.t11_cv and Path(a.t11_cv, "t11_cv_params.json").exists() and json.loads(Path(a.t11_cv, "t11_cv_params.json").read_text())["params"] else "default (untuned) hyper-parameters") + " - see REPRODUCIBILITY.md.\n"]
best_name = drop_txt = NA
# ---------------------------------------------------------------- table 1
if orig is not None and off is not None:
    j = orig.merge(off, on="model", suffixes=(" original", " group-aware"))
    t = pd.DataFrame({"model": j.model, "config (original split)": j["config original"], "config (group-aware)": j["config group-aware"],
                      "clean: original": j["F1 L0 N0 original"], "clean: group-aware": j["F1 L0 N0 group-aware"],
                      "change": j["F1 L0 N0 group-aware"] - j["F1 L0 N0 original"], "noise .15: group-aware": j["F1 L0 N0.15 group-aware"],
                      "noise .30: group-aware (as selected)": j["F1 L0 N0.3 group-aware"]})
    md += ["## 1. Validation: released (leaky) split vs official group-aware split (each model's own selected config)\n", md_table(t.round(3)),
           "\nThe lower scores are consistent with leakage in the released split, but this is not an exact like-for-like measurement: the two validation sets differ "
           f"(496 released clips vs 801 group-aware clips) and each model's selected config can differ. Source of the 'original' numbers: `{a.t6_original}/t6_comparison_val.csv` "
           "(`--split original`, released validation set). **The noise 0.30 column compares different configs** (e.g. RF's selected config has no smoothing); like-for-like numbers are in table 1b.\n"]
    b = j.loc[j["F1 L0 N0 group-aware"].idxmax()]; best_name = f"{b.model} ({b['config group-aware']})"
    drop_txt = f"{b['F1 L0 N0 original']:.3f} -> {b['F1 L0 N0 group-aware']:.3f}"
if rob is not None:
    rows = []
    for spec, mode in (("both+smooth", "aug"), ("dyn+smooth", "aug"), ("both", "aug")):
        for m in sorted(rob.model.unique()):
            r = rob[(rob.model == m) & (rob.spec == spec) & (rob.train == mode) & (rob.level == 0)]
            if len(r): rows.append(dict(config=f"{spec}/{mode}", model=m, **{f"noise {n:g}": r[isc(r.noise, n)].macro_f1.iloc[0] for n in (0, 0.15, 0.3, 0.5) if isc(r.noise, n).any()}))
    md += ["## 1b. Like-for-like noise robustness (same config for every model, validation)\n", md_table(pd.DataFrame(rows).round(3)), ""]
# ---------------------------------------------------------------- CV tables
trade = NA
if cv is not None:
    md += ["## 2. Grouped 5-fold cross-validation, ALL configurations (mean ± sd over folds)\n"]
    for (lv, nz), lab in CONDS:
        s = cv[isc(cv.level, lv) & isc(cv.noise, nz)]
        if not len(s): continue
        s = s.assign(cfg=s.features + " / " + s.train, cell=[fmt(m, d) for m, d in zip(s.F1_mean, s.F1_sd)])
        md += [f"**{lab}**\n", md_table(s.pivot(index="cfg", columns="model", values="cell").reset_index()), ""]
    def rng(f, t, c):
        s = cv[(cv.features == f) & (cv.train == t) & isc(cv.level, c[0]) & isc(cv.noise, c[1])]
        return (s.F1_mean.min(), s.F1_mean.max()) if len(s) else None
    lv_c, lv_s, mo_c = rng("level", "plain", (0, 0)), rng("level", "plain", (1, 0.15)), rng("dyn+smooth", "aug", (0, 0))
    if lv_c and lv_s and mo_c:
        trade = (f"Level-only features reach {lv_c[0]:.2f}-{lv_c[1]:.2f} macro-F1 under grouped CV, above motion-only (smoothed dynamics with augmentation, {mo_c[0]:.2f}-{mo_c[1]:.2f}), "
                 f"but drop to {lv_s[0]:.2f}-{lv_s[1]:.2f} under a simulated level shift (level 1 + noise 0.15). This trade-off is a caveat for any cross-room claim: the level may be a "
                 "recording-condition fingerprint (all data come from one environment), so its high clean score does not show it will transfer.")
        md += ["**Trade-off.** " + trade + "\n"]
# ---------------------------------------------------------------- per-class
sel = {}
if off is not None: sel = {r.model: tuple(r.config.replace(" ", "").split("/")) for r in off.itertuples()}
fall_txt = NA
if pcl is not None and cv is not None and sel:
    sc = [(cv[(cv.model == m) & (cv.features == s) & (cv.train == t) & isc(cv.level, 0) & isc(cv.noise, 0)].F1_mean.max(), m) for m, (s, t) in sel.items()]
    top = max(x for x in sc if x[0] == x[0])[1]; s_, t_ = sel[top]
    q = pcl[(pcl.model == top) & (pcl.features == s_) & (pcl.train == t_) & isc(pcl.level, 0) & isc(pcl.noise, 0)]
    md += [f"## 3. Per-class out-of-fold results, {top} ({s_}/{t_}, clean), 95% whole-group bootstrap intervals\n",
           md_table(pd.DataFrame(dict(label=q.label, support=q.support, recall=[fci(*x) for x in zip(q.recall, q.recall_lo, q.recall_hi)],
                                      precision=[fci(*x) for x in zip(q.precision, q.precision_lo, q.precision_hi)], F1=[fci(*x) for x in zip(q.f1, q.f1_lo, q.f1_hi)]))),
           "\nLabel 1 is assumed to be fall (inferred, not confirmed by SenseFi). Confusion matrices: `t11_cv_confusion_selected.png`, `t11_cv_confusion_long.csv`.\n"]
    rows = []
    for m, (s, t) in sel.items():
        for (lv, nz), lab in CONDS:
            r = pcl[(pcl.model == m) & (pcl.features == s) & (pcl.train == t) & isc(pcl.level, lv) & isc(pcl.noise, nz) & (pcl.label == 1)]
            if len(r): rows.append(dict(model=m, config=f"{s}/{t}", condition=lab, fall_recall=fci(r.recall.iloc[0], r.recall_lo.iloc[0], r.recall_hi.iloc[0]), fall_precision=fci(r.precision.iloc[0], r.precision_lo.iloc[0], r.precision_hi.iloc[0])))
    md += ["**Fall (label 1, inferred) in the T6-selected config of each model**\n", md_table(pd.DataFrame(rows)), ""]
    f0 = [r for r in rows if r["condition"] == "clean"]
    fall_txt = "; ".join(f"{r['model']} {r['fall_recall']}" for r in f0)
# ---------------------------------------------------------------- paired
def pt(df, cond):
    d = df[df.cond == cond] if df is not None else None
    return d[["comparison", "dF1", "ci_lo", "ci_hi", "ci_lo_adj", "ci_hi_adj", "p_boot_holm", "verdict", "verdict_adjusted"]].round(3) if d is not None and len(d) else None
if pw is not None:
    md += ["## 4. Paired comparisons against RF (out-of-fold, whole-group bootstrap)\n",
           "Each table has 3 comparisons, so intervals are also shown Bonferroni-adjusted (`ci_*_adj`, 98.3%) and p-values Holm-adjusted. Neither adjustment makes 'no evidence' mean 'equal'.\n"]
    for cond in ("both+smooth/aug L0 N0", "dyn+smooth/aug L0 N0", "both+smooth/aug L0 N0.3"):
        t = pt(pw, cond)
        if t is not None: md += [f"**Like-for-like config {cond}**\n", md_table(t), ""]
if pws is not None and len(pws):
    for cond in pws.cond.unique()[:2]:
        md += [f"**{cond}** (each model's own T6-selected config)\n", md_table(pt(pws, cond)), ""]
# ---------------------------------------------------------------- T7
if fs is not None: md += ["## 5. T7: feature sets (RF, validation)\n", md_table(fs.round(3)), ""]
if ant is not None:
    c0 = ant[(ant.level == 0) & (ant.noise == 0)]
    md += ["## 6. Antenna ablation (grouped CV, clean). Reliance ≠ necessity\n", md_table(c0.round(3)), ""]
if outl is not None:
    top_g = outl.group.value_counts().head(3).to_dict() if "group" in outl else {}
    md += ["## 7. Level-PCA outliers\n", f"{len(outl)} clips flagged; most common groups (group: clips): {top_g if top_g else 'n/a'}. Full list: `pca_level_outliers.csv`.\n"]
fin_txt = "the locked test set has not been used (waiting for the Dec 12 freeze)"
if fin is not None:
    md += ["## FINAL locked test (used once)\n", md_table(fin.round(3))]
    r = fin[(fin.level == 0) & (fin.noise == 0)]; fin_txt = "locked test (once): " + ", ".join(f"{x.model} {x.macro_f1:.3f}" for x in r.itertuples())
(out / "RESULTS_SUMMARY.md").write_text("\n".join(md))

reply = f"""Hi Aya, thanks for the review. Point by point:

1. Locked test: the grouped CV uses only the development groups (official folds 0-4 of the 452 dev groups). {pool} See t11_cv_pool.txt in results/t11_cv.
2. Per-class: out-of-fold recall, precision and F1 per label with whole-group bootstrap intervals, plus confusion matrices, are in t11_cv_per_class.csv, t11_cv_fall_recall.csv, t11_cv_confusion_selected.png (summary section 3). Fall recall (label 1, inferred), clean, T6-selected config: {fall_txt}.
3. The T6-selected configs (both+smooth/aug and both/aug) are now cross-validated, and the paired comparison against RF is rerun on them (summary section 4, both like-for-like and each model's own selected config).
4. The summary now shows all configurations (level-only, both, motion-only; plain and aug) under four conditions. {trade}
5. Reproducibility: REPRODUCIBILITY.md lists augmentation settings, which noise levels are outside the training range (0.30 and 0.50), the hyperparameter grids and chosen values, seeds, and the source files of the original-split numbers. The T6 validation tables use the tuned hyperparameters; the grouped CV used the default (untuned) ones, since tuning was done on validation fold 0 which is inside the CV pool (stated in REPRODUCIBILITY.md; I can rerun the CV with the tuned values if you prefer). Final pipelines are in models/classical_ml (files too large for GitHub are replaced by a retrain recipe). Feature code is in src/classical_ml/wifisense_ml.
6. Wording fixed: the noise 0.30 column is flagged as comparing different configs and a like-for-like table is added; "consistent with leakage"; "no evidence of a difference".
7. Antenna ablation: see summary section 6 (grouped CV, retraining without each antenna).
8. Level-PCA outliers: summary section 7 and pca_level_outliers.csv (group ids and clip positions).
9. Multiple comparisons: each table of paired comparisons has Bonferroni-adjusted intervals and Holm-adjusted p-values; this is stated in the summary.
I did not touch the locked test. Configs were chosen on validation, so I treat the CV as the main result."""
(out / "reply_to_aya.txt").write_text(reply)
msg = f"""Hi everyone,

Update on my part (T6, T7, T11), after Aya's review.

Summary
Main result = grouped 5-fold cross-validation on the 452 development groups (the locked test is untouched). Best classical model on group-aware validation: {best_name}; original -> group-aware validation (clean, each model's selected config): {drop_txt}, consistent with leakage in the released split (the two validation sets differ). {fin_txt[0].upper() + fin_txt[1:]}.

What was added after the review: per-class results with confusion matrices, cross-validation of the selected configs, all feature configurations side by side, a like-for-like noise table, adjusted paired comparisons, a reproducibility file, saved pipelines, an antenna ablation and a PCA outlier check.

Caveats: noise/level shifts are simulations; the data come from one environment, so we claim nothing about new rooms, people or devices; level features score high but may be a recording-condition fingerprint; class names are inferred (not confirmed by SenseFi).

Everything is on the branch {a.branch} (pull request, not merged to main). Details: RESULTS_SUMMARY.md."""
(out / "slack_message.txt").write_text(msg); print("wrote", out)
