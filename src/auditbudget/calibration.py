"""Score-only calibration maps fitted on dedicated calibration sources.

Calibrators receive raw probability arrays only, never the base model, so the base classifier cannot be refitted.
Sigmoid follows Platt (1999) with the target smoothing used by scikit-learn's `_sigmoid_calibration`.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression

from .metrics import logit


class SigmoidCalibrator:
    method = "sigmoid"

    def fit(self, raw_p, y) -> "SigmoidCalibrator":
        s = logit(raw_p)
        y = np.asarray(y, dtype=np.int64)
        self.n, self.n_pos = int(len(y)), int(y.sum())
        if np.ptp(s) == 0:
            # slope unidentifiable: intercept-only fallback = Beta(1,1)-smoothed calibration prevalence
            self.constant = (self.n_pos + 1.0) / (self.n + 2.0)
            self.a, self.b, self.fallback = 0.0, float(np.log(self.constant / (1 - self.constant))), True
            return self
        n_neg = self.n - self.n_pos
        t = np.where(y > 0, (self.n_pos + 1.0) / (self.n_pos + 2.0), 1.0 / (n_neg + 2.0))

        def nll(theta):
            z = theta[0] * s + theta[1]
            return np.sum(np.logaddexp(0, z) - t * z)

        def grad(theta):
            r = expit(theta[0] * s + theta[1]) - t
            return np.array([(r * s).sum(), r.sum()])

        x0 = np.array([0.0, np.log((self.n_pos + 1.0) / (n_neg + 1.0))])  # scikit-learn's starting point
        res = minimize(nll, x0, jac=grad, method="L-BFGS-B", options={"gtol": 1e-10, "maxiter": 2000})
        self.a, self.b = float(res.x[0]), float(res.x[1])
        self.converged, self.fallback = bool(res.success), False
        return self

    def predict(self, raw_p) -> np.ndarray:
        return expit(self.a * logit(raw_p) + self.b)

    def params(self) -> dict:
        return {"method": self.method, "a_slope": self.a, "b_intercept": self.b, "constant_fallback": self.fallback, "n": self.n, "n_pos": self.n_pos}


class IsotonicCalibrator:
    method = "isotonic"

    def fit(self, raw_p, y) -> "IsotonicCalibrator":
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(np.asarray(raw_p, dtype=np.float64), np.asarray(y, dtype=np.float64))
        self.n = int(len(y))
        return self

    def predict(self, raw_p) -> np.ndarray:
        return self.iso.predict(np.asarray(raw_p, dtype=np.float64))

    def params(self) -> dict:
        return {"method": self.method, "n_thresholds": int(len(self.iso.X_thresholds_)), "n": self.n}


class IdentityCalibrator:
    method = "raw"

    def fit(self, raw_p, y):
        return self

    def predict(self, raw_p):
        return np.asarray(raw_p, dtype=np.float64)

    def params(self):
        return {"method": "raw"}


def isotonic_supported(n_sources: int, n_pos: int, n_neg: int) -> bool:
    return n_sources >= 200 and n_pos >= 250 and n_neg >= 250


def grouped_oof(raw_p, y, folds, make) -> np.ndarray:
    """Out-of-fold calibrated predictions using source-group folds (fold labels per response)."""
    raw_p, y, folds = np.asarray(raw_p), np.asarray(y), np.asarray(folds)
    out = np.empty(len(y), dtype=np.float64)
    for f in np.unique(folds):
        m = folds == f
        out[m] = make().fit(raw_p[~m], y[~m]).predict(raw_p[m])
    return out
