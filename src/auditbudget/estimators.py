"""Finite-population difference estimators with fixed coefficients (blueprint document 03).

Core functions operate on sampled arrays; target wrappers accept only RevealedSample objects plus fixed predictions,
so no estimator can receive full gold. Point estimates are never clipped.

SRS:   theta_hat = lam * mean_U(F) + mean_S(R),  R = Y - lam F
       V_hat = (1 - n/N) s_R^2 / n,  s_R^2 with divisor n-1;  CI: t_{n-1}
STRAT: theta_hat = sum_h W_h [lam mean_Uh(F) + mean_Sh(R)],  V_hat = sum_h W_h^2 (1 - n_h/N_h) s_Rh^2 / n_h;  Satterthwaite df
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import stats

from .review import RevealedSample

ALPHA = 0.05


class EstimatorInputError(TypeError):
    pass


@dataclass(frozen=True)
class Estimate:
    estimate: float
    variance: float
    df: float
    lo_raw: float
    hi_raw: float
    lo_dom: float
    hi_dom: float
    empty_domain: bool
    zero_sample_variance: bool
    census: bool
    out_of_domain_estimate: bool
    raw_endpoint_outside: bool
    n: int

    @property
    def raw_width(self) -> float:
        return self.hi_raw - self.lo_raw

    @property
    def domain_width(self) -> float:
        return 0.0 if self.empty_domain else self.hi_dom - self.lo_dom

    def covers(self, theta: float) -> bool:
        return bool(self.lo_raw <= theta <= self.hi_raw)


@lru_cache(maxsize=4096)
def _t_quantile(q: float, df: float) -> float:
    return float(stats.t.ppf(q, df))


def _finish(est: float, var: float, df: float, n: int, census: bool, zero_var: bool, domain, alpha: float) -> Estimate:
    if census or zero_var:
        lo = hi = est
    else:
        half = _t_quantile(1 - alpha / 2, float(df)) * np.sqrt(var)
        lo, hi = est - half, est + half
    dmin, dmax = domain
    lo_d, hi_d = max(lo, dmin), min(hi, dmax)
    empty = lo_d > hi_d
    return Estimate(estimate=float(est), variance=float(var), df=float(df), lo_raw=float(lo), hi_raw=float(hi),
                    lo_dom=float("nan") if empty else float(lo_d), hi_dom=float("nan") if empty else float(hi_d), empty_domain=bool(empty),
                    zero_sample_variance=bool(zero_var), census=bool(census), out_of_domain_estimate=bool(est < dmin or est > dmax),
                    raw_endpoint_outside=bool(lo < dmin or hi > dmax), n=int(n))


def srs_difference(y_s: np.ndarray, f_s: np.ndarray, f_pop_mean: float, N: int, lam: float, domain=(0.0, 1.0), alpha: float = ALPHA) -> Estimate:
    y_s = np.asarray(y_s, dtype=np.float64)
    f_s = np.asarray(f_s, dtype=np.float64)
    n = len(y_s)
    if len(f_s) != n:
        raise EstimatorInputError("sampled labels and scores must align")
    if n > N:
        raise EstimatorInputError("sample larger than the frame")
    if n < 2 and n != N:
        raise EstimatorInputError("noncensus SRS needs n >= 2")
    r = y_s - lam * f_s
    est = lam * f_pop_mean + r.mean()
    if n == N:
        return _finish(est, 0.0, float("nan"), n, True, False, domain, alpha)
    s2 = float(np.var(r, ddof=1))
    var = (1 - n / N) * s2 / n
    return _finish(est, var, n - 1, n, False, s2 == 0.0, domain, alpha)


def stratified_difference(y_by_h, f_by_h, f_pop_mean_by_h, N_h, lam: float, domain=(0.0, 1.0), alpha: float = ALPHA) -> Estimate:
    N = float(sum(N_h))
    est, var, comps = 0.0, 0.0, []
    n_total = 0
    all_census = True
    for y_s, f_s, fbar, Nh in zip(y_by_h, f_by_h, f_pop_mean_by_h, N_h):
        y_s, f_s = np.asarray(y_s, dtype=np.float64), np.asarray(f_s, dtype=np.float64)
        nh = len(y_s)
        if nh > Nh or (nh < 2 and nh != Nh):
            raise EstimatorInputError("invalid stratum sample size")
        n_total += nh
        W = Nh / N
        r = y_s - lam * f_s
        est += W * (lam * fbar + r.mean())
        if nh < Nh:
            all_census = False
            v = W**2 * (1 - nh / Nh) * float(np.var(r, ddof=1)) / nh
            var += v
            if v > 0:
                comps.append((v, nh))
    if all_census:
        return _finish(est, 0.0, float("nan"), n_total, True, False, domain, alpha)
    if not comps:
        return _finish(est, 0.0, float("nan"), n_total, False, True, domain, alpha)
    df = sum(v for v, _ in comps) ** 2 / sum(v**2 / (nh - 1) for v, nh in comps)
    return _finish(est, var, df, n_total, False, False, domain, alpha)


def serfling_radius(n: int, N: int, a: float, b: float, alpha: float = ALPHA) -> float:
    """Two-sided fixed-n Serfling bound for a without-replacement mean of values in [a, b]; 0 at census.

    P(|mean_S - mean_U| >= eps) <= 2 exp(-2 n eps^2 / ((1 - (n-1)/N)(b-a)^2))  (Serfling 1974; Bardenet & Maillard 2015, Cor. 1.1)."""
    if n == N:
        return 0.0
    return (b - a) * np.sqrt((1 - (n - 1) / N) * np.log(2 / alpha) / (2 * n))


# ------------------------------------------------------------------------------------------------------------------
# Target wrappers: only RevealedSample + fixed full-population predictions.
# ------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FixedScores:
    """Frozen full-population predictions, shape (N, 6) in the fixed generator order. Contains no labels."""
    f: np.ndarray
    name: str = "sigmoid"

    def __post_init__(self):
        if self.f.ndim != 2 or np.any(~np.isfinite(self.f)):
            raise EstimatorInputError("scores must be a finite (N, 6) array")


def _require_revealed(sample) -> RevealedSample:
    if not isinstance(sample, RevealedSample) or not sample._issued_by_gateway:
        raise EstimatorInputError("estimators accept only RevealedSample objects issued by the review gateway")
    if sample.labels_primary.shape[0] != sample.n:
        raise EstimatorInputError("revealed labels do not match the sample size")
    return sample


def _labels(sample: RevealedSample, label: str) -> np.ndarray:
    return {"primary": sample.labels_primary, "nonimplicit": sample.labels_nonimplicit}[label].astype(np.float64)


def target_arrays(sample: RevealedSample, scores: FixedScores, target: str, label: str = "primary", pair=(0, 3), eligibility=None):
    """Sampled (y_s, f_s) and the full-population auxiliary mean for a target.

    target: 'global' (source mean of six), 'pair' (column A minus column B), 'gen:<k>' (one generator column), or
    'weighted_good' (Q-form with known full-frame eligibility weights)."""
    sample = _require_revealed(sample)
    idx = sample.indices
    lab = _labels(sample, label)
    F = scores.f
    if target == "global":
        return lab.mean(axis=1), F[idx].mean(axis=1), F.mean(axis=1)
    if target == "pair":
        a, b = pair
        return lab[:, a] - lab[:, b], F[idx, a] - F[idx, b], F[:, a] - F[:, b]
    if target.startswith("gen:"):
        k = int(target.split(":")[1])
        return lab[:, k], F[idx, k], F[:, k]
    if target == "weighted_good":
        if eligibility is None:
            raise EstimatorInputError("weighted target requires the known full-frame eligibility weights")
        E = np.asarray(eligibility, dtype=np.float64)
        N, M = E.shape[0], E.sum()
        if not np.array_equal(E[idx], sample.eligible_good.astype(np.float64)):
            raise EstimatorInputError("eligibility frame inconsistent with the revealed sample")
        y_s = N * (E[idx] * lab).sum(axis=1) / M
        f_s = N * (E[idx] * F[idx]).sum(axis=1) / M
        f_u = N * (E * F).sum(axis=1) / M
        return y_s, f_s, f_u
    raise EstimatorInputError(f"unknown target {target}")


def estimate_srs(sample, scores: FixedScores, lam: float, target: str = "global", label: str = "primary", eligibility=None) -> Estimate:
    y_s, f_s, f_u = target_arrays(sample, scores, target, label, eligibility=eligibility)
    domain = (-1.0, 1.0) if target == "pair" else (0.0, 1.0)
    return srs_difference(y_s, f_s, float(f_u.mean()), sample.N, lam, domain)


def estimate_stratified(sample, scores: FixedScores, lam: float, frame_strata: np.ndarray, target: str = "global", label: str = "primary",
                        eligibility=None) -> Estimate:
    """frame_strata: stratum code for every frame source (known design metadata, no labels)."""
    sample = _require_revealed(sample)
    if sample.strata is None:
        raise EstimatorInputError("stratified estimation needs sampled stratum codes")
    y_s, f_s, f_u = target_arrays(sample, scores, target, label, eligibility=eligibility)
    codes = np.unique(frame_strata)
    y_by, f_by, fbar, N_h = [], [], [], []
    for h in codes:
        m = sample.strata == h
        y_by.append(y_s[m])
        f_by.append(f_s[m])
        fbar.append(float(f_u[frame_strata == h].mean()))
        N_h.append(int((frame_strata == h).sum()))
    domain = (-1.0, 1.0) if target == "pair" else (0.0, 1.0)
    return stratified_difference(y_by, f_by, fbar, N_h, lam, domain)


# ------------------------------------------------------------------------------------------------------------------
# Exact design quantities (evaluator/validation only; never used to select scores or coefficients)
# ------------------------------------------------------------------------------------------------------------------
def exact_srs_variance(y_u: np.ndarray, f_u: np.ndarray, lam: float, n: int) -> float:
    N = len(y_u)
    return 0.0 if n == N else (1 - n / N) * float(np.var(y_u - lam * f_u, ddof=1)) / n


def exact_stratified_variance(y_u, f_u, lam, frame_strata, n_h) -> float:
    N = len(y_u)
    v = 0.0
    for h, nh in zip(np.unique(frame_strata), n_h):
        m = frame_strata == h
        Nh = int(m.sum())
        if nh < Nh:
            v += (Nh / N) ** 2 * (1 - nh / Nh) * float(np.var(y_u[m] - lam * f_u[m], ddof=1)) / nh
    return v
