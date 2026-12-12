"""MLPClassifier that always trains in float64.

Our spectra are stored as float32. Newer scikit-learn versions (1.9 on the Mac) keep float32 inside the MLP, and
there training diverged ("Solver produced non-finite parameter weights"), even on standardised inputs; with 1.7 the
same fits are fine. Casting to float64 avoids it. If a fit still diverges, it is retried once with a 10x smaller
learning rate, and that is recorded in `lr_reduced_`.
"""
import numpy as np
from sklearn.neural_network import MLPClassifier


class MLP64(MLPClassifier):
    def fit(self, X, y, **kw):
        X = np.asarray(X, dtype=np.float64)
        try:
            out = super().fit(X, y, **kw)
            self.lr_reduced_ = False
            return out
        except ValueError as e:
            if "non-finite" not in str(e):
                raise
            self.set_params(learning_rate_init=self.learning_rate_init / 10)
            out = super().fit(X, y, **kw)
            self.lr_reduced_ = True
            return out

    def partial_fit(self, X, y, **kw):
        return super().partial_fit(np.asarray(X, dtype=np.float64), y, **kw)

    def predict_proba(self, X):
        return super().predict_proba(np.asarray(X, dtype=np.float64))

    def predict(self, X):
        return super().predict(np.asarray(X, dtype=np.float64))
