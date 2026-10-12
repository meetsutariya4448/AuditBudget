"""Evaluator-side summaries (owns full truth; never feeds anything back into scores or coefficients)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .metrics import average_precision, brier, log_loss, summary
from .utils import MASTER_SEED

COVERAGE_FLOOR = 0.93
NOMINAL = 0.95


def wilson(k: int, R: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if R == 0:
        return float("nan"), float("nan")
    p = k / R
    den = 1 + z**2 / R
    centre = (p + z**2 / (2 * R)) / den
    half = z * np.sqrt(p * (1 - p) / R + z**2 / (4 * R**2)) / den
    return float(centre - half), float(centre + half)


def summarize_group(g: pd.DataFrame) -> dict:
    e = (g.estimate - g.theta).to_numpy()
    R = len(e)
    mse = float(np.mean(e**2))
    rmse = float(np.sqrt(mse))
    cov_k = int(g.covers.sum())
    cov = cov_k / R
    lo, hi = wilson(cov_k, R)
    sd = lambda x: float(np.std(x, ddof=1)) if R > 1 else float("nan")  # noqa: E731
    out = {
        "R": R, "theta": float(g.theta.iloc[0]), "bias": float(e.mean()), "bias_mcse": sd(e) / np.sqrt(R),
        "mse": mse, "mse_mcse": sd(e**2) / np.sqrt(R), "rmse": rmse,
        "rmse_mcse": (sd(e**2) / np.sqrt(R)) / (2 * rmse) if rmse > 0 else float("nan"), "mae": float(np.mean(np.abs(e))),
        "coverage": cov, "coverage_mcse": float(np.sqrt(cov * (1 - cov) / R)), "coverage_wilson_lo": lo, "coverage_wilson_hi": hi,
        "mean_raw_width": float(g.raw_width.mean()), "raw_width_mcse": sd(g.raw_width) / np.sqrt(R),
        "mean_domain_width": float(g.domain_width.mean()), "domain_width_mcse": sd(g.domain_width) / np.sqrt(R),
        "zero_sample_variance_rate": float(g.zero_sample_variance.mean()), "out_of_domain_estimate_rate": float(g.out_of_domain_estimate.mean()),
        "raw_endpoint_outside_rate": float(g.raw_endpoint_outside.mean()), "empty_domain_interval_rate": float(g.empty_domain.mean()),
        "unavailable_rate": float(g.unavailable.mean()) if "unavailable" in g else 0.0,
        "empirical_variance": sd(g.estimate) ** 2 if R > 1 else 0.0, "mean_variance_estimate": float(g.variance.mean()),
        "mean_labels_used": float(g.labels_used.mean()),
    }
    if "serfling_covers" in g and g.serfling_covers.notna().any():
        out["serfling_coverage"] = float(g.serfling_covers.mean())
        out["serfling_mean_width"] = float(g.serfling_width.mean())
    out["coverage_rule_pass"] = bool(R > 1 and cov >= COVERAGE_FLOOR and lo >= COVERAGE_FLOOR)
    out["undercoverage_evidence"] = bool(R > 1 and hi < NOMINAL)
    return out


def summarize_records(rec: pd.DataFrame, keys=("target", "design", "groups", "method")) -> pd.DataFrame:
    rows = []
    for k, g in rec.groupby(list(keys), sort=False):
        g = g[~g.unavailable] if "unavailable" in g else g
        base = dict(zip(keys, k))
        if len(g) == 0:
            rows.append({**base, "R": 0})
            continue
        rows.append({**base, **summarize_group(g)})
    return pd.DataFrame(rows)


def primary_comparison(e_h: np.ndarray, e_s: np.ndarray, level: float = 0.975) -> dict:
    d = e_h**2 - e_s**2
    R = len(d)
    sd = float(np.std(d, ddof=1))
    tq = float(stats.t.ppf(1 - (1 - level) / 2, R - 1))
    m = float(d.mean())
    return {"R": R, "mean_d": m, "sd_d": sd, "mcse_d": sd / np.sqrt(R), "t_crit": tq, "lo_975": m - tq * sd / np.sqrt(R), "hi_975": m + tq * sd / np.sqrt(R),
            "identical_estimators": bool(np.allclose(e_h, e_s, atol=0, rtol=0))}


def paired_ratio_bootstrap(e_ref: np.ndarray, e_alt: np.ndarray, spawn_key: tuple, B: int = 5000) -> dict:
    """Relative MSE (alt/ref) and RMSE ratio with paired repetition-bootstrap percentile intervals."""
    R = len(e_ref)
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=MASTER_SEED, spawn_key=spawn_key)))
    a2, r2 = e_alt**2, e_ref**2
    ratio = a2.mean() / r2.mean() if r2.mean() > 0 else float("nan")
    boots = np.empty(B)
    for b in range(B):
        idx = g.integers(0, R, R)
        den = r2[idx].mean()
        boots[b] = a2[idx].mean() / den if den > 0 else np.nan
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"mse_ratio": float(ratio), "mse_ratio_lo": float(lo), "mse_ratio_hi": float(hi), "rmse_ratio": float(np.sqrt(ratio)),
            "rmse_ratio_lo": float(np.sqrt(lo)), "rmse_ratio_hi": float(np.sqrt(hi)), "relative_mse_reduction": float(1 - ratio),
            "bootstrap_B": B, "bootstrap_spawn_key": list(spawn_key)}


# ------------------------------------------------------------------ classifier metrics on the frozen test population

def classifier_metrics(df: pd.DataFrame, variants: list[str], B: int = 2000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """df: response rows with source_id, task_type, model, y and one column per score variant.

    Whole-source bootstrap (all six responses kept together); identical bootstrap draws reused across variants so
    differences are paired. Returns (metrics table, reliability bins)."""
    sources = np.array(sorted(df.source_id.unique(), key=lambda s: s.zfill(12)))
    pos = {s: i for i, s in enumerate(sources)}
    df = df.assign(_src=df.source_id.map(pos))
    slices = [("overall", "all", np.ones(len(df), bool))]
    slices += [("task", t, (df.task_type == t).to_numpy()) for t in sorted(df.task_type.unique())]
    slices += [("generator", m, (df.model == m).to_numpy()) for m in df.model.unique()]
    rows, rel = [], []
    from .metrics import reliability_bins

    for si, (kind, name, mask) in enumerate(slices):
        sub = df[mask]
        src = np.array(sorted(sub._src.unique()))
        g = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=MASTER_SEED, spawn_key=(7, si, 0))))
        draws = g.choice(src, size=(B, len(src)), replace=True)
        by_src = {s: np.flatnonzero(sub._src.to_numpy() == s) for s in src}
        y = sub.y.to_numpy()
        boot_idx = [np.concatenate([by_src[s] for s in d]) for d in draws]
        for v in variants:
            p = sub[v].to_numpy()
            s = summary(y, p)
            ll = np.array([log_loss(y[i], p[i]) for i in boot_idx])
            br = np.array([brier(y[i], p[i]) for i in boot_idx])
            ap = np.array([average_precision(y[i], p[i]) for i in boot_idx])
            rows.append({"slice_kind": kind, "slice": name, "model_variant": v, "n_responses": len(sub), "n_sources": len(src), **s,
                         "log_loss_lo": float(np.percentile(ll, 2.5)), "log_loss_hi": float(np.percentile(ll, 97.5)),
                         "brier_lo": float(np.percentile(br, 2.5)), "brier_hi": float(np.percentile(br, 97.5)),
                         "ap_lo": float(np.nanpercentile(ap, 2.5)) if np.isfinite(ap).any() else float("nan"),
                         "ap_hi": float(np.nanpercentile(ap, 97.5)) if np.isfinite(ap).any() else float("nan"),
                         "ap_na_flag": bool(np.isnan(s["average_precision"])), "bootstrap_B": B})
            if kind == "overall":
                rel += [{"model_variant": v, **b} for b in reliability_bins(y, p)]
        # paired log-loss / Brier differences versus the cell prior (bootstrap on the same draws)
        if "p_cell_prior" in variants:
            for v in variants:
                if v == "p_cell_prior":
                    continue
                d_ll = np.array([log_loss(y[i], sub[v].to_numpy()[i]) - log_loss(y[i], sub.p_cell_prior.to_numpy()[i]) for i in boot_idx])
                rows.append({"slice_kind": kind, "slice": name, "model_variant": f"{v} minus p_cell_prior", "n_responses": len(sub), "n_sources": len(src),
                             "log_loss": log_loss(y, sub[v]) - log_loss(y, sub.p_cell_prior), "log_loss_lo": float(np.percentile(d_ll, 2.5)),
                             "log_loss_hi": float(np.percentile(d_ll, 97.5)), "bootstrap_B": B})
    return pd.DataFrame(rows), pd.DataFrame(rel)
