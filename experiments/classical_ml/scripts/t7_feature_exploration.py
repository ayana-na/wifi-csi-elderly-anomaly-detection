"""T7 - Feature exploration (EDA + Feature Engineering Lead).
Outputs figures + CSV/MD tables in --out. Uses TRAIN for fitting/plots, VALIDATION for scoring. Test is never touched.
Class numbers are shown as numbers; names are the UNCONFIRMED hypothesis (task T2) and only appear with --hypothesis-names."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from _common import get_data, add_split_args
import matplotlib.pyplot as plt
from scipy.signal import spectrogram
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score
from wifisense_ml.config import N_CLASSES, class_name
from wifisense_ml.data_io import load_ut_har
from wifisense_ml.features import make_features, feature_meta, feature_names, moving_average
from wifisense_ml.stats_utils import md_table

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", required=True)
add_split_args(ap)
ap.add_argument("--out", default="results/t7")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--hypothesis-names", action="store_true", help="append UNCONFIRMED class names (?)")
ap.add_argument("--max-pca", type=int, default=2000, help="max samples for PCA scatter")
ap.add_argument("--skip", nargs="*", default=[], choices=["images", "bands", "spectral", "pca", "compare", "importance"])
a = ap.parse_args()
out = Path(a.out); fig_dir = out / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)
CN = [class_name(c, a.hypothesis_names) for c in range(N_CLASSES)]
NOTE = "Class numbers: mapping to activities is UNCONFIRMED (T2)."
colors = plt.cm.tab10(np.arange(N_CLASSES))
rng = np.random.default_rng(a.seed)

d = get_data(a)
Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
md = ["# T7 feature exploration - findings are READ FROM FIGURES/TABLES, not conclusions\n", NOTE + "\n"]


def save(name):
    plt.tight_layout(); plt.savefig(fig_dir / name, dpi=150); plt.close()


# 1 ---------------------------------------------------------------- CSI images (raw + mean-removed)
if "images" not in a.skip:
    for tag, fn in [("raw", lambda x: x), ("demeaned", lambda x: x - x.mean(0, keepdims=True))]:
        fig, axs = plt.subplots(3, N_CLASSES, figsize=(3 * N_CLASSES, 8))
        for c in range(N_CLASSES):
            idx = rng.choice(np.where(ytr == c)[0], 3, replace=False)
            for r, i in enumerate(idx):
                axs[r, c].imshow(fn(Xtr[i]).T, aspect="auto", cmap="viridis")
                axs[r, c].axhline(29.5, c="w", lw=.6); axs[r, c].axhline(59.5, c="w", lw=.6)
                if r == 0: axs[r, c].set_title(CN[c], fontsize=9)
        fig.suptitle(f"3 random train samples per class ({tag}); time -> x, 90 features -> y; white lines = antenna bands")
        save(f"csi_images_{tag}.png")

# 2 ---------------------------------------------------------------- per-antenna band analysis
if "bands" not in a.skip:
    lvl = make_features(Xtr, "level")                         # (N,90)
    dyn = make_features(Xtr, "dyn")[:, :90]                   # temporal std
    rows = []
    for c in range(N_CLASSES):
        m = ytr == c
        for ant in range(3):
            sl = slice(30 * ant, 30 * ant + 30)
            rows.append(dict(cls=c, antenna=ant, level_mean=lvl[m][:, sl].mean(), level_sd_between_samples=lvl[m][:, sl].mean(1).std(),
                             temporal_std_mean=dyn[m][:, sl].mean()))
    bd = pd.DataFrame(rows); bd.to_csv(out / "band_analysis.csv", index=False)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    for ax, col, ttl in zip(axs, ["level_mean", "level_sd_between_samples", "temporal_std_mean"],
                            ["mean level", "spread of level between samples (session/baseline variability)", "mean temporal std (movement)"]):
        piv = bd.pivot(index="cls", columns="antenna", values=col)
        piv.plot(kind="bar", ax=ax); ax.set_title(ttl, fontsize=9); ax.set_xlabel("class"); ax.legend(title="antenna")
    save("band_analysis.png")
    fig, axs = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    for c in range(N_CLASSES):
        axs[0].plot(lvl[ytr == c].mean(0), color=colors[c], label=CN[c])
        axs[1].plot(dyn[ytr == c].mean(0), color=colors[c])
    for ax in axs:
        [ax.axvline(x, c="k", ls="--", lw=.7) for x in (29.5, 59.5)]
    axs[0].set_ylabel("mean level per feature"); axs[1].set_ylabel("mean temporal std per feature")
    axs[1].set_xlabel("feature index (30 subcarriers x 3 antennas)"); axs[0].legend(ncol=7, fontsize=7)
    save("per_feature_profiles.png")
    md.append("## Per-antenna bands\nSee `band_analysis.csv/png`, `per_feature_profiles.png`. If level differs a lot between classes but "
              "also varies a lot between samples of one class, level may reflect recording session rather than activity (cannot be decided from this alone).\n")

# 3 ---------------------------------------------------------------- spectral analysis
if "spectral" not in a.skip:
    T = 250; fr = np.fft.rfftfreq(T)[1:]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
    for c in range(N_CLASSES):
        idx = np.where(ytr == c)[0][:200]
        Xc = Xtr[idx] - Xtr[idx].mean(1, keepdims=True)
        P = (np.abs(np.fft.rfft(Xc * np.hanning(T)[None, :, None], axis=1)) ** 2)[:, 1:, :]
        for ant in range(3):
            axs[ant].loglog(fr, P[:, :, 30 * ant:30 * ant + 30].mean((0, 2)), color=colors[c], label=CN[c])
    for ant in range(3):
        axs[ant].set_title(f"antenna {ant}: mean power spectrum"); axs[ant].set_xlabel("frequency (cycles/step; real Hz unknown)")
    axs[0].legend(fontsize=7); save("class_power_spectra.png")
    # spectrogram of first principal time-series of one sample per class (SVD over the 90 features)
    fig, axs = plt.subplots(2, 4, figsize=(18, 7)); axs = axs.ravel()
    for c in range(N_CLASSES):
        i = rng.choice(np.where(ytr == c)[0]); Z = Xtr[i] - Xtr[i].mean(0)
        u, s, vt = np.linalg.svd(Z, full_matrices=False); ts = u[:, 0] * s[0]
        f, t, S = spectrogram(ts, nperseg=64, noverlap=56)
        axs[c].pcolormesh(t, f, 10 * np.log10(S + 1e-12), shading="auto"); axs[c].set_title(CN[c]); axs[c].set_xlabel("step"); axs[c].set_ylabel("cycles/step")
    axs[7].axis("off"); fig.suptitle("STFT of first principal time-series (1 random train sample / class). Frequencies in cycles/step.")
    save("stft_examples.png")
    md.append("## Spectral\n`class_power_spectra.png`, `stft_examples.png`. Frequency axis is cycles per step: the true sampling rate of the processed "
              "250-step windows is not documented in what we have (assumption A7).\n")

# 4 ---------------------------------------------------------------- PCA
if "pca" not in a.skip:
    sub = rng.choice(len(Xtr), min(a.max_pca, len(Xtr)), replace=False)
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    for ax, (spec, ttl) in zip(axs[:2], [("level", "PCA of LEVEL features"), ("dyn+smooth", "PCA of DYNAMICS (smoothed) features")]):
        F = StandardScaler().fit_transform(make_features(Xtr[sub], spec)); p = PCA(5, random_state=a.seed).fit(F); Z = p.transform(F)
        for c in range(N_CLASSES):
            ax.scatter(Z[ytr[sub] == c, 0], Z[ytr[sub] == c, 1], s=6, color=colors[c], label=CN[c], alpha=.6)
        ax.set_title(f"{ttl}\nPC1 {p.explained_variance_ratio_[0]:.0%}, PC2 {p.explained_variance_ratio_[1]:.0%}")
    axs[0].legend(fontsize=7, markerscale=2)
    F = StandardScaler().fit_transform(make_features(Xtr[sub], "dyn+smooth")); p = PCA(30, random_state=a.seed).fit(F)
    axs[2].plot(np.cumsum(p.explained_variance_ratio_), "o-"); axs[2].set_title("dynamics: cumulative explained variance"); axs[2].set_xlabel("# components"); axs[2].grid(alpha=.3)
    save("pca.png")
    # ---- who are the outlying points of the LEVEL PCA? (identify groups / clips)
    sc_ = StandardScaler().fit(make_features(Xtr[sub], "level")); pc_ = PCA(5, random_state=a.seed).fit(sc_.transform(make_features(Xtr[sub], "level")))
    Zl = pc_.transform(sc_.transform(make_features(Xtr, "level")))
    mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v))) + 1e-9
    zr = np.maximum(np.abs(Zl[:, 0] - np.median(Zl[:, 0])) / mad(Zl[:, 0]), np.abs(Zl[:, 1] - np.median(Zl[:, 1])) / mad(Zl[:, 1]))
    flag = (zr > 8) | (Zl[:, 1] <= -30)
    od = pd.DataFrame(dict(index_in_train=np.where(flag)[0], label=ytr[flag], PC1=Zl[flag, 0], PC2=Zl[flag, 1], robust_z=zr[flag]))
    if "g_train" in d:
        gtr = d["g_train"]; od["group"] = gtr[flag]
        od["group_size_in_train"] = [int((gtr == g_).sum()) for g_ in od.group]
        od["clips_of_group_flagged"] = [int(((gtr == g_) & flag).sum()) for g_ in od.group]
    if "pos_train" in d:
        from wifisense_ml.groups import pos_to_part_index
        prt, ix = pos_to_part_index(d["pos_train"][flag]); od["original_part"] = prt; od["clip_index_in_file"] = ix
    od.sort_values("robust_z", ascending=False).to_csv(out / "pca_level_outliers.csv", index=False)
    plt.figure(figsize=(7, 5)); plt.scatter(Zl[~flag, 0], Zl[~flag, 1], s=4, c="lightgray")
    plt.scatter(Zl[flag, 0], Zl[flag, 1], s=14, c=ytr[flag], cmap="tab10", vmin=0, vmax=9)
    if "group" in od:
        for r in od.itertuples(): plt.annotate(f"g{r.group}", (r.PC1, r.PC2), fontsize=6)
    plt.title(f"Level PCA outliers: {int(flag.sum())} clips; labels = group ids"); save("pca_level_outliers.png")
    md.append(f"## Level-PCA outliers\n{int(flag.sum())} clips flagged (robust z > 8 or PC2 <= -30). See `pca_level_outliers.csv` (group id, label, original file position). "
              "If one group holds most of them, the outlier is one recording/session (a recording-condition fingerprint), not an activity effect.\n")
    md.append("## PCA\n`pca.png`. Compare the level scatter with the dynamics scatter: clusters in level space that do not follow class may indicate session/baseline structure.\n")

# 5 ---------------------------------------------------------------- feature-set comparison (RF, validation)
if "compare" not in a.skip:
    specs = ["level", "dyn", "dyn+smooth", "spectral", "spectral_ant", "dyn+smooth+spectral", "both+smooth", "dyn+smooth+spectral_ant"]
    rows = []
    for s in specs:
        Ft, Fv = make_features(Xtr, s), make_features(Xva, s)
        rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=a.seed).fit(Ft, ytr)
        p = rf.predict(Fv)
        rows.append(dict(features=s, n_features=Ft.shape[1], acc=accuracy_score(yva, p), macro_f1=f1_score(yva, p, average="macro")))
        print(f"[compare] {s:28s} n={Ft.shape[1]:4d} F1={rows[-1]['macro_f1']:.3f}")
    cdf = pd.DataFrame(rows); cdf.to_csv(out / "feature_set_comparison_val.csv", index=False)
    md.append("## Feature-set comparison (RF, validation, 1 seed)\n\n" + md_table(cdf) + "\n\nDifferences of about 0.02 or less are not evidence of a difference (see T11). "
              "Note: spectral/dynamics sets ignore static level; level-containing sets are fragile to level shift (see T6).\n")

# 6 ---------------------------------------------------------------- RF importance
if "importance" not in a.skip:
    spec = "level+dyn+smooth+spectral"
    Ft, Fv = make_features(Xtr, spec), make_features(Xva, spec)
    meta = feature_meta(spec); names = feature_names(spec)
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=a.seed).fit(Ft, ytr)
    base = f1_score(yva, rf.predict(Fv), average="macro")
    imp = pd.DataFrame(dict(name=names, family=[m["family"] for m in meta], stat=[m["stat"] for m in meta],
                            antenna=[m["antenna"] for m in meta], impurity=rf.feature_importances_))
    imp.sort_values("impurity", ascending=False).to_csv(out / "rf_feature_importance_impurity.csv", index=False)
    top = imp.sort_values("impurity", ascending=False).head(25)[::-1]
    plt.figure(figsize=(8, 8)); plt.barh(top.name, top.impurity); plt.title("Top 25 RF impurity importances (correlated features share credit)")
    save("rf_top_features.png")
    # grouped permutation importance on validation: permute a whole group jointly
    groups = {}
    for j, m in enumerate(meta):
        groups.setdefault(f"{m['family']}:{m['stat']}", []).append(j)
        groups.setdefault(f"antenna {m['antenna']}", []).append(j)
        groups.setdefault(f"family:{m['family']}", []).append(j)
    rows = []
    for g, cols in groups.items():
        drops = []
        for r in range(5):
            Fp = Fv.copy(); perm = rng.permutation(len(Fp)); Fp[:, cols] = Fp[perm][:, cols]
            drops.append(base - f1_score(yva, rf.predict(Fp), average="macro"))
        rows.append(dict(group=g, n_features=len(cols), macro_f1_drop_mean=np.mean(drops), sd=np.std(drops)))
    gp = pd.DataFrame(rows).sort_values("macro_f1_drop_mean", ascending=False); gp.to_csv(out / "rf_grouped_permutation_val.csv", index=False)
    plt.figure(figsize=(8, 7)); g2 = gp[::-1]
    plt.barh(g2.group, g2.macro_f1_drop_mean, xerr=g2.sd); plt.xlabel("drop in validation macro-F1 when group is shuffled")
    plt.title(f"Grouped permutation importance (baseline F1 {base:.3f})"); save("rf_grouped_permutation.png")
    md.append("## RF importance\n`rf_top_features.png`, `rf_grouped_permutation.png`. Grouped permutation shuffles a whole feature group at once "
              "so correlated features do not hide each other. Importance = what THIS model uses, not proof of what is physically meaningful.\n\n"
              + md_table(gp.head(15)) + "\n")

(out / "t7_summary.md").write_text("\n".join(md))
print("[t7] done ->", out)
