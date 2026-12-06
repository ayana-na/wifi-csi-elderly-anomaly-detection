"""T11 statistics. Bootstrap CIs capture EVALUATION-SET sampling noise only; they do NOT capture
split choice, recording-session leakage, or new room/person/device."""
import numpy as np
from scipy import stats

K = 7


def fast_macro_f1(y, p, k=K):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1)
    ok = den > 0
    return float(np.mean(2 * tp[ok] / den[ok]))


def _boot_idx(n, n_boot, seed):
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def bootstrap_ci(y, p, n_boot=2000, seed=0, alpha=0.05):
    y, p = np.asarray(y), np.asarray(p)
    idx = _boot_idx(len(y), n_boot, seed)
    v = np.array([fast_macro_f1(y[i], p[i]) for i in idx])
    return fast_macro_f1(y, p), *np.quantile(v, [alpha / 2, 1 - alpha / 2])


def _summ_diff(d, y, pa, pb, alpha, m):
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    lo_a, hi_a = np.quantile(d, [alpha / (2 * m), 1 - alpha / (2 * m)])      # Bonferroni for m comparisons
    pval = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return fast_macro_f1(y, pa) - fast_macro_f1(y, pb), lo, hi, pval, lo_a, hi_a


def paired_bootstrap(y, pa, pb, n_boot=2000, seed=0, alpha=0.05, m=1):
    """Difference in macro-F1 (A - B) on the same resampled samples. Returns diff, lo, hi, p, lo_adj, hi_adj."""
    y, pa, pb = map(np.asarray, (y, pa, pb))
    idx = _boot_idx(len(y), n_boot, seed)
    d = np.array([fast_macro_f1(y[i], pa[i]) - fast_macro_f1(y[i], pb[i]) for i in idx])
    return _summ_diff(d, y, pa, pb, alpha, m)


def _group_samples(g, n_boot, seed):
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(g, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(ug))]
    for _ in range(n_boot):
        yield np.concatenate([members[k] for k in rng.integers(0, len(ug), len(ug))])


def group_bootstrap_ci(y, p, g, n_boot=2000, seed=0, alpha=0.05):
    """Resample whole GROUPS (clips of one recording are not independent) -> honest, wider CI."""
    y, p = np.asarray(y), np.asarray(p)
    v = [fast_macro_f1(y[i], p[i]) for i in _group_samples(np.asarray(g), n_boot, seed)]
    return fast_macro_f1(y, p), *np.quantile(v, [alpha / 2, 1 - alpha / 2])


def group_paired_bootstrap(y, pa, pb, g, n_boot=2000, seed=0, alpha=0.05, m=1):
    y, pa, pb = map(np.asarray, (y, pa, pb))
    d = np.array([fast_macro_f1(y[i], pa[i]) - fast_macro_f1(y[i], pb[i]) for i in _group_samples(np.asarray(g), n_boot, seed)])
    return _summ_diff(d, y, pa, pb, alpha, m)


def group_boot_indices(g, n_boot=1000, seed=0):
    """Pre-computed whole-group bootstrap resamples (reused for many models/configs)."""
    return list(_group_samples(np.asarray(g), n_boot, seed))


def per_class_stats(y, p, k=K):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float); sup = cm.sum(1).astype(float); pred = cm.sum(0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        rec = np.where(sup > 0, tp / sup, np.nan); prec = np.where(pred > 0, tp / pred, np.nan)
        f1 = np.where(sup + pred > 0, 2 * tp / (sup + pred), np.nan)
    return rec, prec, f1, sup, cm


def per_class_ci(y, p, idxs, alpha=0.05):
    """Point values and group-bootstrap intervals of recall/precision/F1 per class. Returns pt, lo, hi each (3, k)."""
    y, p = np.asarray(y), np.asarray(p)
    pt = np.stack(per_class_stats(y, p)[:3])
    arr = np.array([np.stack(per_class_stats(y[i], p[i])[:3]) for i in idxs])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo = np.nanquantile(arr, alpha / 2, axis=0); hi = np.nanquantile(arr, 1 - alpha / 2, axis=0)
    return pt, lo, hi


def mcnemar_exact(y, pa, pb):
    y, pa, pb = map(np.asarray, (y, pa, pb))
    b = int(((pa == y) & (pb != y)).sum())
    c = int(((pa != y) & (pb == y)).sum())
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def t_interval(vals, alpha=0.05):
    v = np.asarray(vals, float)
    n = len(v)
    m = v.mean()
    if n < 2:
        return m, float("nan"), float("nan"), float("nan")
    sd = v.std(ddof=1)
    h = stats.t.ppf(1 - alpha / 2, n - 1) * sd / np.sqrt(n)
    return m, sd, m - h, m + h


def md_table(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)
