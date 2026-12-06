"""Classical models (T6). All use balanced class weighting (sample_weight for HGB)."""
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

MODEL_NAMES = ["RF", "KNN", "SVM", "HGB"]          # + optional "LR"
DEFAULTS = {
    "RF": dict(n_estimators=300, min_samples_leaf=1),
    "KNN": dict(n_neighbors=5),
    "SVM": dict(C=10.0, gamma="scale"),
    "HGB": dict(max_iter=250, learning_rate=0.1, max_leaf_nodes=31),
    "LR": dict(C=1.0),
}
# small grids, searched on VALIDATION only
GRIDS = {
    "RF": [dict(n_estimators=300, min_samples_leaf=l, max_features=m) for l in (1, 3) for m in ("sqrt", 0.3)],
    "KNN": [dict(n_neighbors=k) for k in (3, 5, 11, 21)],
    "SVM": [dict(C=c, gamma=g) for c in (1.0, 10.0, 100.0) for g in ("scale", 0.0008)],
    "HGB": [dict(max_iter=250, learning_rate=lr, max_leaf_nodes=n) for lr in (0.05, 0.1) for n in (15, 31)],
    "LR": [dict(C=c) for c in (0.1, 1.0, 10.0)],
}


def make_model(name, seed=0, params=None):
    p = {**DEFAULTS[name], **(params or {})}
    if name == "RF":
        return RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=seed, **p)
    if name == "KNN":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(weights="distance", n_jobs=-1, **p))
    if name == "SVM":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced", random_state=seed, **p))
    if name == "HGB":
        return HistGradientBoostingClassifier(random_state=seed, **p)
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", **p))
    raise ValueError(name)


def fit_model(name, model, X, y):
    if name == "HGB":
        model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    else:
        model.fit(X, y)
    return model
