"""Mathematical validation helpers: exhaustive enumeration over tiny finite populations, synthetic Monte Carlo
populations and clearly labelled INVALID negative-control estimators (synthetic only)."""
from __future__ import annotations

import itertools

import numpy as np
from scipy import stats

from .estimators import serfling_radius, srs_difference, stratified_difference

# ------------------------------------------------------------------ exhaustive enumeration

def enumerate_srs(y_u: np.ndarray, f_u: np.ndarray, n: int, lam: float, domain=(0.0, 1.0)) -> dict:
    N = len(y_u)
    fbar = float(np.mean(f_u))
    ests, vhats = [], []
    for S in itertools.combinations(range(N), n):
        S = list(S)
        e = srs_difference(y_u[S], f_u[S], fbar, N, lam, domain)
        ests.append(e.estimate)
        vhats.append(e.variance)
    ests, vhats = np.array(ests), np.array(vhats)
    theta = float(np.mean(y_u))
    exact = 0.0 if n == N else (1 - n / N) * float(np.var(y_u - lam * f_u, ddof=1)) / n
    return {"N": N, "n": n, "lambda": lam, "samples": len(ests), "theta": theta, "design_bias": float(ests.mean() - theta),
            "enumerated_variance": float(np.mean((ests - ests.mean()) ** 2)), "formula_variance": exact,
            "mean_estimated_variance": float(vhats.mean())}


def enumerate_stratified(y_u, f_u, strata, n_h, lam) -> dict:
    codes = np.unique(strata)
    idx = [np.flatnonzero(strata == h) for h in codes]
    N_h = [len(i) for i in idx]
    fbar = [float(np.mean(f_u[i])) for i in idx]
    ests, vhats = [], []
    for combo in itertools.product(*[itertools.combinations(i, nh) for i, nh in zip(idx, n_h)]):
        e = stratified_difference([y_u[list(c)] for c in combo], [f_u[list(c)] for c in combo], fbar, N_h, lam)
        ests.append(e.estimate)
        vhats.append(e.variance)
    ests, vhats = np.array(ests), np.array(vhats)
    N = len(y_u)
    exact = sum((Nh / N) ** 2 * (1 - nh / Nh) * float(np.var(y_u[i] - lam * f_u[i], ddof=1)) / nh for i, Nh, nh in zip(idx, N_h, n_h) if nh < Nh)
    return {"N_h": N_h, "n_h": list(n_h), "lambda": lam, "samples": len(ests), "theta": float(np.mean(y_u)),
            "design_bias": float(ests.mean() - np.mean(y_u)), "enumerated_variance": float(np.mean((ests - ests.mean()) ** 2)),
            "formula_variance": float(exact), "mean_estimated_variance": float(vhats.mean())}


# ------------------------------------------------------------------ synthetic populations

def synthetic_population(scenario: str, rng: np.random.Generator, N_per_task: int = 150) -> dict:
    """Six responses per source, three task strata. Returns labels (N,6), scores (N,6), strata (N,)."""
    N = 3 * N_per_task
    strata = np.repeat(np.arange(3), N_per_task)
    base = {"heterogeneous_tasks": np.array([0.65, 0.12, 0.25]), "rare_skewed": np.array([0.04, 0.02, 0.05])}.get(scenario, np.array([0.45, 0.2, 0.3]))
    risk = np.clip(base[strata][:, None] + rng.normal(0, 0.18, (N, 1)) + rng.normal(0, 0.12, (N, 6)), 0.005, 0.995)
    if scenario == "rare_skewed":
        risk = np.clip(base[strata][:, None] * rng.lognormal(0, 1.2, (N, 1)) * np.ones((1, 6)), 0.001, 0.95)
    labels = (rng.random((N, 6)) < risk).astype(np.int8)
    if scenario == "clustered_identical":
        labels = np.repeat((rng.random((N, 1)) < risk[:, :1]).astype(np.int8), 6, axis=1)
    if scenario in ("good_score", "clustered_identical", "heterogeneous_tasks", "rare_skewed"):
        scores = np.clip(risk + rng.normal(0, 0.05, risk.shape), 0.001, 0.999)
    elif scenario == "weak_noisy":
        scores = np.clip(0.3 + 0.15 * (risk - 0.3) + rng.normal(0, 0.25, risk.shape), 0.001, 0.999)
    elif scenario == "inverted":
        scores = 1 - np.clip(risk + rng.normal(0, 0.05, risk.shape), 0.001, 0.999)
    elif scenario == "constant":
        scores = np.full(risk.shape, 0.3)
    else:
        raise ValueError(scenario)
    return {"labels": labels, "scores": scores, "strata": strata}


def wilson(k: int, R: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / R
    den = 1 + z**2 / R
    centre = (p + z**2 / (2 * R)) / den
    half = z * np.sqrt(p * (1 - p) / R + z**2 / (4 * R**2)) / den
    return float(centre - half), float(centre + half)


# ------------------------------------------------------------------ INVALID negative controls (synthetic only)

def invalid_response_iid_variance(labels_s: np.ndarray, N: int) -> tuple[float, float]:
    """INVALID: treats the 6n sampled response labels as independent draws (ignores source clustering)."""
    flat = labels_s.astype(np.float64).ravel()
    m, M = len(flat), N * labels_s.shape[1]
    return float(flat.mean()), (1 - m / M) * float(np.var(flat, ddof=1)) / m


def invalid_convenience_top_risk(labels_u: np.ndarray, scores_u: np.ndarray, n: int) -> float:
    """INVALID: reviews only the n highest-predicted-risk sources and reports their unweighted mean.
    Every other source has inclusion probability zero, so no unbiased whole-population estimate exists."""
    top = np.argsort(-scores_u.mean(axis=1), kind="stable")[:n]
    return float(labels_u[top].mean())


def t_interval(est: float, var: float, df: float) -> tuple[float, float]:
    h = stats.t.ppf(0.975, df) * np.sqrt(var)
    return est - h, est + h


__all__ = ["enumerate_srs", "enumerate_stratified", "synthetic_population", "wilson", "invalid_response_iid_variance",
           "invalid_convenience_top_risk", "serfling_radius", "t_interval"]
