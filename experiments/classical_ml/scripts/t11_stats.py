"""T11 - Statistical rigor.
  cv      : GROUPED cross-validation on the DEVELOPMENT groups only (official folds). Locked test is released from memory
            before any fitting and a group-overlap assertion is run. Writes pooled/per-fold scores, per-class recall/precision/F1
            with whole-group bootstrap intervals, confusion matrices, paired comparisons vs RF (95% CI, Bonferroni-adjusted CI, Holm p),
            and out-of-fold predictions (reusable with --reuse-oof, no refitting).
  seeds   : repeat over seeds on the chosen split (validation only).
  compare : bootstrap + paired tests for ANY saved predictions (e.g. teammate's CNN). Optional --groups.
Limits: simulated perturbations only; no new room/person/device. Wording: 'no evidence of a difference' (not 'equal')."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from _common import get_data, add_split_args
from sklearn.model_selection import StratifiedGroupKFold
import matplotlib.pyplot as plt
from wifisense_ml.data_io import stratified_subsample
from wifisense_ml.runner import Runner
from wifisense_ml.models import MODEL_NAMES
from wifisense_ml.metrics import score
from wifisense_ml import stats_utils as su

CV_CONFIGS = ["dyn+smooth:aug", "dyn+smooth:plain", "both:plain", "both:aug", "both+smooth:aug", "both+smooth:plain", "level:plain"]
ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)


def common(p, configs, conds):
    p.add_argument("--data-root", required=True); add_split_args(p)
    p.add_argument("--out", default="results/t11"); p.add_argument("--models", nargs="+", default=MODEL_NAMES)
    p.add_argument("--configs", nargs="+", default=configs, help="spec:mode pairs")
    p.add_argument("--conds", nargs="+", default=conds, help="level,noise pairs")
    p.add_argument("--reference", default="RF")
    p.add_argument("--params", default=None, help="best_params.json to use for the models (default: model DEFAULTS, i.e. untuned)")


s1 = sub.add_parser("seeds"); common(s1, ["dyn+smooth:aug", "dyn+smooth:plain", "both:plain", "level:plain"], ["0,0", "0,0.15", "1,0.15"])
s1.add_argument("--seeds", type=int, default=5); s1.add_argument("--train-frac", type=float, default=1.0)
s3 = sub.add_parser("cv"); common(s3, CV_CONFIGS, ["0,0", "0,0.15", "0,0.3", "1,0.15"])
s3.add_argument("--folds", type=int, default=5); s3.add_argument("--cv-seed", type=int, default=0)
s3.add_argument("--selected-from", default=None, help="t6_comparison_val.csv: adds each model's T6-selected config and compares those")
s3.add_argument("--reuse-oof", default=None, help="t11_cv_oof_predictions.npz from an earlier run (skips fitting)")
s3.add_argument("--boot", type=int, default=1000)
s2 = sub.add_parser("compare")
s2.add_argument("--y", required=True); s2.add_argument("--pred", nargs="+", required=True, help="name=path.npy")
s2.add_argument("--groups", default=None); s2.add_argument("--reference", default=None); s2.add_argument("--out", default="results/t11")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
V_YES, V_NO = "evidence of a difference (95% CI excludes 0)", "no evidence of a difference (95% CI contains 0)"


def ci(y, p, g):
    return su.group_bootstrap_ci(y, p, g) if g is not None else su.bootstrap_ci(y, p)


def pairwise(y, preds, ref, tag, g=None):
    names = [n for n in preds if n != ref]; m = max(1, len(names)); rows = []
    for name in names:
        p = preds[name]
        d, lo, hi, pb, lo_a, hi_a = (su.group_paired_bootstrap(y, p, preds[ref], g, m=m) if g is not None
                                     else su.paired_bootstrap(y, p, preds[ref], m=m))
        b, c, pm = su.mcnemar_exact(y, p, preds[ref])
        rows.append(dict(comparison=f"{name} - {ref}", cond=tag, dF1=d, ci_lo=lo, ci_hi=hi, ci_lo_adj=lo_a, ci_hi_adj=hi_a, n_comparisons=m,
                         p_boot=pb, mcnemar_only_A=b, mcnemar_only_B=c, p_mcnemar=pm))
    df = pd.DataFrame(rows)
    if len(df):
        df["p_boot_holm"] = su.holm(df.p_boot); df["p_mcnemar_holm"] = su.holm(df.p_mcnemar)
        df["verdict"] = np.where((df.ci_lo > 0) | (df.ci_hi < 0), V_YES, V_NO)
        df["verdict_adjusted"] = np.where((df.ci_lo_adj > 0) | (df.ci_hi_adj < 0), "evidence of a difference after adjustment", "no evidence after adjustment")
    return df


def parse_conds(cs):
    o = []
    for c in cs:
        l, n = (float(v) for v in c.split(","))
        o.append((int(l) if l == int(l) else l, float(n)))
    return o


if a.cmd == "compare":
    y = np.load(a.y).ravel().astype(int); g = np.load(a.groups).ravel() if a.groups else None
    preds = {kv.split("=")[0]: np.load(kv.split("=")[1]).ravel().astype(int) for kv in a.pred}
    ref = a.reference or next(iter(preds)); rows = []
    for n, p in preds.items():
        f, lo, hi = ci(y, p, g); rows.append(dict(model=n, macro_f1=f, ci_lo=lo, ci_hi=hi, acc=float((y == p).mean())))
    cdf = pd.DataFrame(rows); pw = pairwise(y, preds, ref, "given", g)
    cdf.to_csv(out / "compare_ci.csv", index=False); pw.to_csv(out / "compare_pairwise.csv", index=False)
    (out / "compare.md").write_text(f"# 95% bootstrap CI ({'group' if g is not None else 'sample'} resampling)\n\n" + su.md_table(cdf) + "\n\n# Paired vs " + ref + "\n\n" + su.md_table(pw) + "\n")
    print(cdf.to_string(index=False)); print(pw.to_string(index=False)); raise SystemExit

conds = parse_conds(a.conds); cfgs = [tuple(c.split(":")) for c in a.configs]
data = get_data(a)
PARAMS = json.loads(Path(a.params).read_text()) if a.params else {}
(out / ("t11_cv_params.json" if a.cmd == "cv" else "t11_seeds_params.json")).write_text(json.dumps(dict(source=a.params or "model DEFAULTS (untuned)", params=PARAMS), indent=1))

# ============================================================== grouped CV
if a.cmd == "cv":
    if "g_train" not in data: raise SystemExit("cv needs --groups-csv (group ids)")
    if a.split != "official": print("WARNING: cv is meant for --split official")
    sel = {}
    if a.selected_from:
        t = pd.read_csv(a.selected_from)
        sel = {r.model: tuple(r.config.replace(" ", "").split("/")) for r in t.itertuples()}
        cfgs = list(dict.fromkeys(cfgs + list(sel.values())))
        print("[cv] T6-selected configs:", sel)
    yp = np.concatenate([data["y_train"], data["y_val"]]); gp = np.concatenate([data["g_train"], data["g_val"]])
    fp = np.concatenate([data["f_train"], data["f_val"]]) if "f_train" in data else None
    pos = np.concatenate([data["pos_train"], data["pos_val"]]) if "pos_train" in data else np.arange(len(yp))
    # ---- locked-test guarantee (Aya #1)
    pool_msg = f"CV pool = development data only: {len(set(gp))} groups, {len(yp)} clips (train + validation of the official split)."
    if "g_test" in data:
        assert not (set(gp) & set(data["g_test"])), "LOCKED TEST GROUPS FOUND IN CV POOL"
        pool_msg += (f" Locked-test groups excluded: {len(set(data['g_test']))} groups, {len(data['y_test'])} clips; "
                     "group overlap with the CV pool = 0 (asserted). The locked-test arrays were deleted from memory before any model was fitted.")
    print("[cv]", pool_msg); (out / "t11_cv_pool.txt").write_text(pool_msg)
    if fp is not None:
        assert (fp >= 0).all(), "a locked-test clip (cv_fold = -1) is in the pool"
        folds_iter = [(np.where(fp != k)[0], np.where(fp == k)[0]) for k in sorted(set(fp))]; print("[cv] using the OFFICIAL cv_fold column")
    else:
        folds_iter = list(StratifiedGroupKFold(a.folds, shuffle=True, random_state=a.cv_seed).split(np.zeros(len(yp)), yp, gp))
    for k, (tr, te) in enumerate(folds_iter):
        assert not (set(gp[tr]) & set(gp[te])), "group on both sides of a CV fold"
    if a.reuse_oof:
        z = np.load(a.reuse_oof); oof = {}
        for key in z.files:
            if "|" in key:
                m, spec, mode, l, n = key.split("|"); lf = float(l)
                oof[(m, spec, mode, (int(lf) if lf == int(lf) else lf, float(n)))] = z[key]
        assert (z["y"] == yp).all() and (z["g"] == gp).all(), "OOF file does not match this split"
        print(f"[cv] reused {len(oof)} out-of-fold prediction sets from {a.reuse_oof}")
    else:
        Xp = np.concatenate([data["X_train"], data["X_val"]])
        for key in ("X_test", "X_train", "X_val"): data.pop(key, None)       # locked test never used
        oof = {}
        for k, (tr, te) in enumerate(folds_iter):
            R = Runner(dict(X_train=Xp[tr], y_train=yp[tr], X_val=Xp[te], y_val=yp[te]), params=PARAMS)
            for spec, mode in cfgs:
                for m in a.models:
                    mdl, secs = R.fit(spec, mode, m, a.cv_seed); pr = R.predict_conds(mdl, spec, a.cv_seed, conds)
                    for c in conds:
                        oof.setdefault((m, spec, mode, c), np.full(len(yp), -1, int))[te] = pr[c]
                    print(f"[fold {k}] {m:4s} {spec:12s} {mode:5s} {secs:.0f}s")
                R._c = {kk: v for kk, v in R._c.items() if kk[0] == "ev"}
            R.drop_cache()
        np.savez_compressed(out / "t11_cv_oof_predictions.npz", y=yp, g=gp, pos=pos, fold=(fp if fp is not None else -np.ones(len(yp), int)),
                            **{f"{m}|{s}|{md}|{c[0]}|{c[1]}": v for (m, s, md, c), v in oof.items()})
    # ---- per-fold scores + summary
    rows = []
    for (m, spec, mode, c), pr in oof.items():
        for k, (tr, te) in enumerate(folds_iter):
            rows.append(dict(fold=k, model=m, spec=spec, train=mode, level=c[0], noise=c[1], n_test_groups=len(set(gp[te])), **score(yp[te], pr[te])))
    raw = pd.DataFrame(rows); raw.to_csv(out / "t11_cv_per_fold.csv", index=False)
    idxs = su.group_boot_indices(gp, a.boot, seed=0)
    summ, pcl, conf = [], [], []
    for (m, spec, mode, c), pr in oof.items():
        g_ = raw[(raw.model == m) & (raw.spec == spec) & (raw.train == mode) & (raw.level == c[0]) & (raw.noise == c[1])]
        mu, sd, lo, hi = su.t_interval(g_.macro_f1.values)
        v = np.array([su.fast_macro_f1(yp[i], pr[i]) for i in idxs]); f = su.fast_macro_f1(yp, pr)
        summ.append(dict(model=m, features=spec, train=mode, level=c[0], noise=c[1], folds=len(g_), F1_mean=mu, F1_sd=sd, fold_CI_lo=lo, fold_CI_hi=hi,
                         F1_min=g_.macro_f1.min(), F1_max=g_.macro_f1.max(), pooled_F1=f, pooled_group_boot_lo=np.quantile(v, .025), pooled_group_boot_hi=np.quantile(v, .975)))
        pt, plo, phi = su.per_class_ci(yp, pr, idxs); _, _, _, sup, cm = su.per_class_stats(yp, pr)
        for k_ in range(7):
            pcl.append(dict(model=m, features=spec, train=mode, level=c[0], noise=c[1], label=k_, support=int(sup[k_]),
                            recall=pt[0, k_], recall_lo=plo[0, k_], recall_hi=phi[0, k_], precision=pt[1, k_], precision_lo=plo[1, k_], precision_hi=phi[1, k_],
                            f1=pt[2, k_], f1_lo=plo[2, k_], f1_hi=phi[2, k_]))
            for j in range(7):
                conf.append(dict(model=m, features=spec, train=mode, level=c[0], noise=c[1], true=k_, pred=j, count=int(cm[k_, j])))
    sdf = pd.DataFrame(summ); sdf.to_csv(out / "t11_cv_summary.csv", index=False)
    pc = pd.DataFrame(pcl); pc.to_csv(out / "t11_cv_per_class.csv", index=False)
    pc[pc.label == 1].to_csv(out / "t11_cv_fall_recall.csv", index=False)
    cdf_ = pd.DataFrame(conf); cdf_.to_csv(out / "t11_cv_confusion_long.csv", index=False)
    # ---- confusion figure for the selected (or default) configs, clean condition
    show = {m: sel.get(m, ("both+smooth", "aug")) for m in a.models}
    fig, axs = plt.subplots(1, len(a.models), figsize=(4.6 * len(a.models), 4.4)); axs = np.atleast_1d(axs)
    for ax, m in zip(axs, a.models):
        spec, mode = show[m]; key = (m, spec, mode, (0, 0.0))
        if key not in oof: ax.axis("off"); continue
        cm = su.per_class_stats(yp, oof[key])[4]; cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
        for i in range(7):
            for j in range(7): ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cmn[i, j] > .5 else "black")
        ax.set_title(f"{m}: {spec}/{mode}", fontsize=9); ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_xticks(range(7)); ax.set_yticks(range(7))
    fig.suptitle("Out-of-fold confusion (row-normalised), grouped CV, clean. Labels 0-6 (names inferred, not confirmed)")
    plt.tight_layout(); plt.savefig(out / "t11_cv_confusion_selected.png", dpi=150); plt.close()
    # ---- paired comparisons: like-for-like per config, and each model's own selected config
    ref = a.reference; pws = []
    for spec, mode in cfgs:
        for c in conds:
            preds = {m: oof[(m, spec, mode, c)] for m in a.models if (m, spec, mode, c) in oof}
            if ref in preds and len(preds) > 1: pws.append(pairwise(yp, preds, ref, f"{spec}/{mode} L{c[0]} N{c[1]:g}", gp))
    pwd = pd.concat(pws) if pws else pd.DataFrame(); pwd.to_csv(out / "t11_cv_pairwise.csv", index=False)
    pws2 = []
    if sel and ref in sel:
        for c in conds:
            preds = {m: oof[(m, *sel[m], c)] for m in a.models if m in sel and (m, *sel[m], c) in oof}
            if ref in preds and len(preds) > 1: pws2.append(pairwise(yp, preds, ref, f"each model's T6-selected config, L{c[0]} N{c[1]:g}", gp))
    pwd2 = pd.concat(pws2) if pws2 else pd.DataFrame(); pwd2.to_csv(out / "t11_cv_pairwise_selected.csv", index=False)
    (out / "t11_cv_report.md").write_text("\n".join([
        "# T11 grouped cross-validation (whole recordings never split across folds)\n", f"Split: {data['split_desc']}", "", pool_msg, "",
        "- Official 5 folds over the development groups; the locked test set is not used.",
        "- `fold_CI` = t-interval of the mean over folds. `pooled_*` = out-of-fold predictions pooled, 95% CI by resampling whole groups.",
        "- Configs were chosen on validation (selection-biased); this CV is the main result.",
        "- Comparisons: 95% CI, Bonferroni-adjusted CI for the comparisons in each table, Holm-adjusted p-values. 'No evidence of a difference' does not mean equal.",
        "- Simulated noise only; no claim about a new room, person or device.\n", "## Per-model results\n", su.md_table(sdf.round(4)),
        "\n## Paired vs reference (like-for-like config)\n", su.md_table(pwd.round(4)) if len(pwd) else "(none)",
        "\n## Paired vs reference (each model's own T6-selected config)\n", su.md_table(pwd2.round(4)) if len(pwd2) else "(not requested: use --selected-from)"]))
    print("[t11 cv] done ->", out); raise SystemExit

# ============================================================== seeds (validation only)
data = stratified_subsample(data, a.train_frac)
R = Runner(data, params=PARAMS); yv = data["y_val"]; gv = data.get("g_val")
rows, store = [], {}
for seed in range(a.seeds):
    for spec, mode in cfgs:
        for m in a.models:
            mdl, secs = R.fit(spec, mode, m, seed); pr = R.predict_conds(mdl, spec, seed, conds)
            for c in conds:
                rows.append(dict(seed=seed, model=m, spec=spec, train=mode, level=c[0], noise=c[1], **score(yv, pr[c]))); store[(seed, m, spec, mode, c)] = pr[c]
            print(f"[seed {seed}] {m:4s} {spec:12s} {mode:5s} {secs:.0f}s")
        R._c = {k: v for k, v in R._c.items() if k[0] == "ev"}
    R.drop_cache()
raw = pd.DataFrame(rows); raw.to_csv(out / "t11_per_seed_val.csv", index=False)
summ = []
for (m, spec, mode, l, n), g_ in raw.groupby(["model", "spec", "train", "level", "noise"]):
    mu, sd, lo, hi = su.t_interval(g_.macro_f1.values); c = (int(l) if l == int(l) else l, float(n))
    f, blo, bhi = ci(yv, store[(0, m, spec, mode, c)], gv)
    summ.append(dict(model=m, features=spec, train=mode, level=l, noise=n, n_seeds=len(g_), F1_mean=mu, F1_sd=sd, seed_CI_lo=lo, seed_CI_hi=hi,
                     F1_min=g_.macro_f1.min(), F1_max=g_.macro_f1.max(), boot_CI_lo_seed0=blo, boot_CI_hi_seed0=bhi))
sdf = pd.DataFrame(summ); sdf.to_csv(out / "t11_summary_val.csv", index=False)
pw = [pairwise(yv, {m: store[(0, m, spec, mode, c)] for m in a.models}, a.reference, f"{spec}/{mode} L{c[0]} N{c[1]:g}", gv)
      for spec, mode in cfgs for c in conds if a.reference in a.models]
pwd = pd.concat(pw) if pw else pd.DataFrame(); pwd.to_csv(out / "t11_pairwise_vs_reference_val.csv", index=False)
(out / "t11_report.md").write_text("\n".join([
    "# T11 statistical rigor (validation; selection-biased, prefer the grouped CV)\n", f"Split: {data['split_desc']}",
    f"- {a.seeds} seeds vary model random state and augmentation/noise draws. NOT a new data split (use `cv`).",
    "- Paired tests vs reference: 95% CI, Bonferroni-adjusted CI, Holm p. 'No evidence of a difference' is not 'equal'.\n",
    "## Mean +- sd over seeds\n", su.md_table(sdf.round(4)), "\n## Paired vs reference\n", su.md_table(pwd.round(4)) if len(pwd) else "(no reference)"]))
print("[t11] done ->", out)
