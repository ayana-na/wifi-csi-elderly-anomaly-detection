"""Cached experiment runner shared by T6, T7, T11."""
import zlib, time
from .perturb import fit_scales, condition_features, augmented_training_set
from .models import make_model, fit_model


def _cond_seed(cond, seed):
    return (zlib.crc32(str(cond).encode()) % 100000) + 100000 * seed


class Runner:
    def __init__(self, data, params=None):
        self.d = data
        self.scales = fit_scales(data["X_train"])
        self.params = params or {}
        self._c = {}

    def train_feats(self, spec, mode, seed):
        key = ("tr", spec, mode, seed if mode == "aug" else None)
        if key not in self._c:
            X, y = self.d["X_train"], self.d["y_train"]
            if mode == "plain":
                self._c[key] = (condition_features(X, spec, (0, 0), self.scales, 0), y)
            else:
                self._c[key] = augmented_training_set(X, y, spec, self.scales, seed)
        return self._c[key]

    def eval_feats(self, split, spec, cond, seed):
        key = ("ev", split, spec, cond, seed)
        if key not in self._c:
            self._c[key] = condition_features(self.d[f"X_{split}"], spec, cond, self.scales, _cond_seed(cond, seed))
        return self._c[key]

    def drop_cache(self):
        self._c.clear()

    def fit(self, spec, mode, model_name, seed, params=None):
        F, y = self.train_feats(spec, mode, seed)
        m = make_model(model_name, seed, params or self.params.get(model_name))
        t = time.time()
        fit_model(model_name, m, F, y)
        return m, time.time() - t

    def predict_conds(self, model, spec, seed, conds, split="val"):
        return {c: model.predict(self.eval_feats(split, spec, c, seed)) for c in conds}
