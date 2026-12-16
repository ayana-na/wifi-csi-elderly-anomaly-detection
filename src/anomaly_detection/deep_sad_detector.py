"""
Semi-supervised fall detection for Wi-Fi CSI windows (N, 250, 90).

This is a NEW module and does NOT modify or depend on the earlier files
(anomaly_detectors_enhanced.py / supervised_pipeline.py). Keep previous
results untouched; save outputs under a separate directory.

Implements a semi-supervised anomaly detector in the spirit of Deep SAD
(Ruff et al., 2020): it trains mostly on NORMAL windows but is allowed to
use a SMALL fraction of labeled anomalies. This keeps the "anomaly
detection" spirit (labels are scarce) while using the little supervision
that is available.

Two interchangeable detectors with the SAME interface:

  - DeepSADDetector        : PyTorch Deep SAD (1D-conv encoder, SAD loss)
  - SemiSupervisedPUDetector : scikit-learn fallback (PU-style classifier)

Both expose: fit(X_normal, X_anom=None) / score_batch / score_window /
flag / predict_batch / save / load.

Evaluation: evaluate_semisupervised_cv(...) uses the SAME grouped K-fold
protocol as before, but inside each fold only `anomaly_fraction` of the
training anomalies are revealed to the model; the rest stay hidden. This
gives an honest semi-supervised comparison against the fully-supervised
and unsupervised baselines.
"""
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    _TORCH = True
except Exception:  # pragma: no cover
    _TORCH = False


# ---------------------------------------------------------------------------
# Feature extraction (self-contained copy; does not import other modules)
# ---------------------------------------------------------------------------
def extract_features(X, smooth_size=5):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 2:
        X = X[None, ...]
    if X.ndim != 3 or X.shape[1:] != (250, 90):
        raise ValueError(f"Expected (N, 250, 90), got {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("Input contains NaN or infinite values")

    S = uniform_filter1d(X, size=smooth_size, axis=1, mode="nearest")
    D = np.diff(S, axis=1)

    f_std = np.std(D, axis=1)
    f_mad = np.median(np.abs(D - np.median(D, axis=1, keepdims=True)), axis=1)
    f_q90 = np.quantile(np.abs(D), 0.90, axis=1)
    f_amp_mean = S.mean(axis=1)
    f_amp_std = S.std(axis=1)
    half = D.shape[1] // 2
    early = np.std(D[:, :half, :], axis=1)
    late = np.std(D[:, half:, :], axis=1)
    f_decay = early - late

    return np.concatenate([f_std, f_mad, f_q90, f_amp_mean,
                           f_amp_std, f_decay], axis=1).astype(np.float32)


def _resolve_device(device):
    if device is not None:
        return device
    if _TORCH and torch.cuda.is_available():
        return "cuda"
    return "cpu"


# ===========================================================================
# 1. PyTorch Deep SAD
# ===========================================================================
if _TORCH:
    class _SADNet(nn.Module):
        def __init__(self, n_channels=90, latent_dim=32):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv1d(n_channels, 64, 7, 2, 3), nn.BatchNorm1d(64), nn.LeakyReLU(0.1),
                nn.Conv1d(64, 64, 5, 2, 2), nn.BatchNorm1d(64), nn.LeakyReLU(0.1),
                nn.Conv1d(64, 32, 3, 2, 1), nn.BatchNorm1d(32), nn.LeakyReLU(0.1),
            )
            self.fc = nn.Linear(32, latent_dim)

        def forward(self, x):
            h = self.encoder(x.transpose(1, 2))
            h = h.mean(dim=2)
            return self.fc(h)
else:  # pragma: no cover
    _SADNet = None


class DeepSADDetector:
    """Deep SAD: Deep one-class with a small labeled anomaly set.

    Training loss (Deep SAD):
        L = mean_normal ||phi(x)-c||^2  +  (eta/n_anom) * sum_anom 1/(||phi(x)-c||^2 + eps)

    Normal windows are pulled toward the centre c; the few labeled anomalies
    are pushed away (inverse-distance term). Score = squared distance to c.
    """

    def __init__(self, latent_dim=32, eta=1.0, contamination=0.05,
                 random_state=42, device=None, epochs=60, batch_size=64,
                 lr=1e-3, verbose=False):
        if not _TORCH:
            raise RuntimeError("PyTorch is required for DeepSADDetector. "
                               "Use SemiSupervisedPUDetector instead.")
        self.latent_dim = int(latent_dim)
        self.eta = float(eta)
        self.contamination = float(contamination)
        self.random_state = int(random_state)
        self.device = _resolve_device(device)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.verbose = verbose
        self.model = None
        self.center = None
        self.threshold = None
        self._mu = None
        self._sd = None
        self.is_fitted = False
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

    def _prep(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 3 or X.shape[1:] != (250, 90):
            raise ValueError(f"Expected (N, 250, 90), got {X.shape}")
        return X

    def _normalize(self, X):
        return (X - self._mu) / self._sd

    def fit(self, X_normal, X_anom=None):
        Xn_raw = self._prep(X_normal)
        if len(Xn_raw) < 20:
            raise ValueError("Need at least 20 normal training windows")
        self._mu = Xn_raw.mean(axis=(0, 1), keepdims=True)
        self._sd = Xn_raw.std(axis=(0, 1), keepdims=True) + 1e-6
        Xn = self._normalize(Xn_raw)

        has_anom = X_anom is not None and len(np.asarray(X_anom)) > 0
        if has_anom:
            Xa = self._normalize(self._prep(X_anom))

        self.model = _SADNet(n_channels=90, latent_dim=self.latent_dim).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)

        t_norm = torch.from_numpy(Xn).float()
        loader = DataLoader(TensorDataset(t_norm), batch_size=self.batch_size,
                            shuffle=True, drop_last=False)

        # centre c from mean of initial normal embeddings
        with torch.no_grad():
            init = torch.cat([self.model(b.to(self.device)) for (b,) in loader], 0)
            c = init.mean(dim=0)
            c[(c.abs() < 0.01)] = 0.01
        self.center = c.detach().to(self.device)

        t_anom = torch.from_numpy(Xa).float().to(self.device) if has_anom else None
        eps = 1e-6

        self.model.train()
        for epoch in range(self.epochs):
            total = 0.0
            for (b,) in loader:
                b = b.to(self.device)
                opt.zero_grad()
                z = self.model(b)
                dist = torch.sum((z - self.center) ** 2, dim=1)
                loss = dist.mean()
                if t_anom is not None:
                    za = self.model(t_anom)
                    da = torch.sum((za - self.center) ** 2, dim=1)
                    loss = loss + self.eta * torch.mean(1.0 / (da + eps))
                loss.backward()
                opt.step()
                total += loss.item() * b.size(0)
            if self.verbose and (epoch + 1) % 10 == 0:
                print(f"[DeepSAD] epoch {epoch+1}/{self.epochs} loss={total/len(t_norm):.4f}")
        self.model.eval()

        train_scores = self.score_batch(Xn_raw)
        self.threshold = float(np.quantile(train_scores, 1.0 - self.contamination))
        self.is_fitted = True
        return self

    def score_batch(self, X):
        if not self.is_fitted:
            raise RuntimeError("Call fit() before scoring")
        Xn = self._normalize(self._prep(X))
        self.model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(Xn), 256):
                b = torch.from_numpy(Xn[i:i+256]).float().to(self.device)
                z = self.model(b)
                out.append(torch.sum((z - self.center) ** 2, dim=1).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def score_window(self, window):
        window = np.asarray(window)
        if window.shape != (250, 90):
            raise ValueError(f"Expected one window (250,90), got {window.shape}")
        return float(self.score_batch(window[None, ...])[0])

    def flag(self, window):
        if self.threshold is None:
            raise RuntimeError("Call fit() before flagging")
        return self.score_window(window) >= self.threshold

    def predict_batch(self, X):
        return (self.score_batch(X) >= self.threshold).astype(np.int64)

    def save(self, path):
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted detector")
        torch.save({
            "state_dict": self.model.state_dict(),
            "threshold": self.threshold,
            "center": self.center,
            "mu": self._mu, "sd": self._sd,
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model = _SADNet(n_channels=90, latent_dim=self.latent_dim).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.threshold = ckpt["threshold"]
        self.center = ckpt["center"]
        self._mu = ckpt["mu"]; self._sd = ckpt["sd"]
        self.is_fitted = True
        return self


# ===========================================================================
# 2. scikit-learn fallback (PU-style semi-supervised)
# ===========================================================================
class SemiSupervisedPUDetector:
    """PU-style semi-supervised detector (torch-free).

    Uses all normal windows as negatives and a SMALL labeled anomaly set as
    positives, fitting a class-balanced classifier on robust features.
    Anomaly score = P(anomaly). Honest semi-supervised: it needs only a few
    labeled anomalies.
    """

    def __init__(self, contamination=0.05, random_state=42, max_iter=300):
        self.contamination = float(contamination)
        self.random_state = int(random_state)
        self.max_iter = int(max_iter)
        self.model = None
        self.threshold = None
        self.is_fitted = False

    def fit(self, X_normal, X_anom=None):
        from sklearn.ensemble import HistGradientBoostingClassifier
        Fn = extract_features(X_normal)
        y = np.zeros(len(Fn), dtype=int)
        F = Fn
        if X_anom is not None and len(np.asarray(X_anom)) > 0:
            Fa = extract_features(X_anom)
            F = np.vstack([Fn, Fa])
            y = np.concatenate([y, np.ones(len(Fa), dtype=int)])
            self.model = HistGradientBoostingClassifier(
                max_iter=self.max_iter, learning_rate=0.1,
                class_weight="balanced", random_state=self.random_state)
        else:
            # no labeled anomalies -> fall back to one-class SVM
            from sklearn.svm import OneClassSVM
            from sklearn.preprocessing import StandardScaler
            self._scaler = StandardScaler().fit(Fn)
            self.model = OneClassSVM(kernel="rbf", nu=min(max(self.contamination, 0.001), 0.5),
                                     gamma="scale").fit(self._scaler.transform(Fn))
            s = -self.model.decision_function(self._scaler.transform(Fn))
            self.threshold = float(np.quantile(s, 1.0 - self.contamination))
            self._oneclass = True
            self.is_fitted = True
            return self

        self._oneclass = False
        self.model.fit(F, y)
        self.is_fitted = True
        s = self.score_batch(X_normal)
        self.threshold = float(np.quantile(s, 1.0 - self.contamination))
        return self

    def score_batch(self, X):
        if not self.is_fitted:
            raise RuntimeError("Call fit() before scoring")
        F = extract_features(X)
        if getattr(self, "_oneclass", False):
            return (-self.model.decision_function(self._scaler.transform(F))).astype(np.float64)
        proba = self.model.predict_proba(F)
        idx = list(self.model.classes_).index(1)
        return proba[:, idx].astype(np.float64)

    def score_window(self, window):
        window = np.asarray(window)
        if window.shape != (250, 90):
            raise ValueError(f"Expected one window (250,90), got {window.shape}")
        return float(self.score_batch(window[None, ...])[0])

    def flag(self, window):
        return self.score_window(window) >= self.threshold

    def predict_batch(self, X):
        return (self.score_batch(X) >= self.threshold).astype(np.int64)

    def save(self, path):
        import joblib
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        import joblib
        return joblib.load(path)


# ===========================================================================
# 3. Semi-supervised grouped CV
# ===========================================================================
def evaluate_semisupervised_cv(X, y, groups, detector_factory, n_splits=5,
                               anomaly_fraction=0.2, far=0.0074):
    """Grouped K-fold where ONLY `anomaly_fraction` of training anomalies are
    revealed as labels; the rest stay hidden. The test fold is fully labeled
    for evaluation only."""
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import (roc_auc_score, average_precision_score,
                                 precision_recall_fscore_support)

    X = np.asarray(X); y = np.asarray(y); groups = np.asarray(groups)
    gkf = GroupKFold(n_splits=n_splits)
    rng = np.random.default_rng(0)

    aucs, praucs, precs, recs, f1s = [], [], [], [], []
    for tr, te in gkf.split(X, y, groups):
        y_tr = y[tr]
        normal_idx = tr[y_tr == 0]
        anom_idx = tr[y_tr == 1]

        # reveal only a fraction of the training anomalies
        if len(anom_idx) > 0:
            n_rel = max(1, int(round(anomaly_fraction * len(anom_idx))))
            rel = rng.choice(anom_idx, size=n_rel, replace=False)
        else:
            rel = np.array([], dtype=int)

        det = detector_factory()
        det.fit(X[normal_idx],
                X[rel] if len(rel) > 0 else None)

        scores = det.score_batch(X[te])
        y_te = y[te]

        norm_scores = scores[y_te == 0]
        thr = float(np.quantile(norm_scores, 1.0 - far)) if norm_scores.size else det.threshold
        preds = (scores >= thr).astype(int)

        if len(np.unique(y_te)) > 1:
            aucs.append(roc_auc_score(y_te, scores))
            praucs.append(average_precision_score(y_te, scores))
        p, r, f, _ = precision_recall_fscore_support(
            y_te, preds, average="binary", zero_division=0)
        precs.append(p); recs.append(r); f1s.append(f)

    def _m(a):
        a = np.asarray(a)
        return (float(a.mean()), float(a.std())) if a.size else (float("nan"), float("nan"))

    return {
        "ROC-AUC": _m(aucs),
        "PR-AUC": _m(praucs),
        "Precision": _m(precs),
        "Recall": _m(recs),
        "F1": _m(f1s),
    }


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N = 300
    X = rng.normal(size=(N, 250, 90)).astype(np.float32)
    y = (rng.random(N) > 0.85).astype(int)
    X[y == 1] *= 1.3
    groups = rng.integers(0, 20, size=N)

    factories = [("PU-Fallback", lambda: SemiSupervisedPUDetector())]
    if _TORCH:
        factories = [("DeepSAD", lambda: DeepSADDetector(epochs=5))] + factories

    for name, factory in factories:
        res = evaluate_semisupervised_cv(X, y, groups, factory,
                                         n_splits=3, anomaly_fraction=0.2)
        print(name, res)