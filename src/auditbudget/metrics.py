"""Probability metrics: log loss (eps 1e-8), Brier, average precision, reliability bins, calibration intercept/slope."""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score

EPS = 1e-8


def clip(p):
    return np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)


def logit(p):
    p = clip(p)
    return np.log(p) - np.log1p(-p)


def log_loss(y, p) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = clip(p)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, dtype=np.float64) - np.asarray(y, dtype=np.float64)) ** 2))


def average_precision(y, p) -> float:
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")  # single-class subgroup: NA, never invented
    return float(average_precision_score(y, p))


def reliability_bins(y, p, n_bins: int = 10) -> list[dict]:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append({"bin": b, "lower": b / n_bins, "upper": (b + 1) / n_bins, "count": int(m.sum()),
                     "mean_predicted": float(p[m].mean()) if m.any() else float("nan"),
                     "observed_rate": float(y[m].mean()) if m.any() else float("nan")})
    return rows


def ece(y, p, n_bins: int = 10) -> float:
    rows = reliability_bins(y, p, n_bins)
    n = len(np.asarray(y))
    return float(sum(r["count"] / n * abs(r["observed_rate"] - r["mean_predicted"]) for r in rows if r["count"]))


def _logistic_fit(x, y, offset=None, slope_free=True, max_iter=100, tol=1e-10):
    """Unpenalised logistic MLE of y on (1, x) [or intercept only] with optional offset, by Newton-Raphson (IRLS).

    Returns (params, converged). Non-convergence or diverging coefficients (|b| > 50, i.e. quasi-separation) -> False.
    """
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    off = np.zeros_like(y) if offset is None else np.asarray(offset, dtype=np.float64)
    X = np.column_stack([np.ones_like(y), x]) if slope_free else np.ones((len(y), 1))
    theta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        mu = expit(X @ theta + off)
        w = mu * (1 - mu)
        H = X.T @ (X * w[:, None])
        g = X.T @ (y - mu)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return theta, False
        theta = theta + step
        if not np.all(np.isfinite(theta)) or np.any(np.abs(theta) > 50):
            return theta, False
        if np.max(np.abs(step)) < tol:
            return theta, True
    return theta, False


def calibration_intercept_slope(y, p) -> dict:
    """Slope: logistic regression of y on logit(p). Intercept: calibration-in-the-large with slope fixed at 1.
    Separated or single-class data -> NA flags, not invented numbers."""
    y = np.asarray(y, dtype=np.float64)
    if y.min() == y.max():
        return {"cal_intercept": float("nan"), "cal_slope": float("nan"), "cal_regression_flag": "single_class"}
    z = logit(p)
    if np.ptp(z) == 0:
        (a,), ok = _logistic_fit(z, y, offset=z, slope_free=False)
        return {"cal_intercept": float(a) if ok else float("nan"), "cal_slope": float("nan"), "cal_regression_flag": "constant_score"}
    (b0, b1), ok_s = _logistic_fit(z, y)
    (a,), ok_i = _logistic_fit(z, y, offset=z, slope_free=False)
    flag = "ok" if (ok_s and ok_i) else "separation_or_nonconvergence"
    return {"cal_intercept": float(a) if ok_i else float("nan"), "cal_slope": float(b1) if ok_s else float("nan"), "cal_regression_flag": flag}


def summary(y, p) -> dict:
    y = np.asarray(y)
    return {"n": int(len(y)), "prevalence": float(np.mean(y)), "mean_predicted": float(np.mean(p)), "log_loss": log_loss(y, p),
            "brier": brier(y, p), "average_precision": average_precision(y, p), "ece": ece(y, p), **calibration_intercept_slope(y, p)}
