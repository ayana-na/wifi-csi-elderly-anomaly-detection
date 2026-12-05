"""Deployable pipeline: raw CSI clips (N,250,90) -> features -> classifier. Clean input, no perturbation."""
import numpy as np
from .features import make_features


class FeaturePipeline:
    def __init__(self, spec, mode, model_name, model, info=None):
        self.spec, self.mode, self.model_name, self.model, self.info = spec, mode, model_name, model, info or {}

    def _feats(self, X):
        return make_features(np.asarray(X, dtype=np.float32).reshape(-1, 250, 90), self.spec)

    def predict(self, X):
        return self.model.predict(self._feats(X))

    def predict_proba(self, X):
        return self.model.predict_proba(self._feats(X))
