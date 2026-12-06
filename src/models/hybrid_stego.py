import numpy as np


class HybridStegoEnsemble:
    """Combines L2-regularized linear SRM discriminant with LightGBM."""

    def __init__(self, linear_pipe, lgbm_model, lgbm_weight: float = 0.5):
        self.linear_pipe = linear_pipe
        self.lgbm_model = lgbm_model
        self.lgbm_weight = float(lgbm_weight)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p_lin = self.linear_pipe.predict_proba(X)
        p_lgb = self.lgbm_model.predict_proba(X)
        w = self.lgbm_weight
        return w * p_lgb + (1.0 - w) * p_lin

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)
