"""Development-only selection of the fixed difference-estimator coefficient lambda."""
from __future__ import annotations

import numpy as np
import pandas as pd

GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
TIE_TOL = 1e-12


def source_arrays(df: pd.DataFrame, score_col: str, label_col: str = "y_primary", pair=None) -> tuple[np.ndarray, np.ndarray]:
    """Source-level target/auxiliary arrays. Global: Y_g, F_g means over six responses. Pair: D_g, G_g (A minus B)."""
    if pair is None:
        g = df.groupby("source_id")
        if not (g.size() == 6).all():
            raise ValueError("every source must contribute exactly six responses")
        return g[label_col].mean().to_numpy(dtype=np.float64), g[score_col].mean().to_numpy(dtype=np.float64)
    a, b = pair
    wide_y = df.pivot(index="source_id", columns="model", values=label_col)
    wide_f = df.pivot(index="source_id", columns="model", values=score_col)
    return (wide_y[a] - wide_y[b]).to_numpy(dtype=np.float64), (wide_f[a] - wide_f[b]).to_numpy(dtype=np.float64)


def residual_variances(y: np.ndarray, f: np.ndarray, grid=GRID) -> list[dict]:
    rows = []
    for lam in grid:
        r = y - lam * f
        rows.append({"lambda": lam, "residual_variance": float(np.var(r, ddof=1))})
    return rows


def select_lambda(y: np.ndarray, f: np.ndarray, grid=GRID, tol: float = TIE_TOL) -> tuple[float, list[dict]]:
    rows = residual_variances(y, f, grid)
    best = min(r["residual_variance"] for r in rows)
    chosen = min(r["lambda"] for r in rows if r["residual_variance"] <= best + tol)
    for r in rows:
        r["selected"] = r["lambda"] == chosen
    return chosen, rows


def oracle_lambda(y: np.ndarray, f: np.ndarray) -> float:
    """Unconstrained variance-optimal coefficient S_YF / S_F^2 (explanatory only, never used for selection)."""
    vf = np.var(f, ddof=1)
    return float("nan") if vf == 0 else float(np.cov(y, f, ddof=1)[0, 1] / vf)
