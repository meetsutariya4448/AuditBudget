"""Binary reference targets at response grain.

Spans are pre-aggregated to one row per response before joining, so multiple spans can never multiply response rows.
Primary: any span (implicit_true included). Sensitivity: any span with implicit_true == False.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def aggregate_spans(spans: pd.DataFrame) -> pd.DataFrame:
    if len(spans) == 0:
        return pd.DataFrame(columns=["response_id", "n_spans", "n_nonimplicit_spans", "n_implicit_spans", "n_due_to_null_spans"])
    g = spans.groupby("response_id", sort=True)
    agg = pd.DataFrame({
        "n_spans": g.size(),
        "n_nonimplicit_spans": g.implicit_true.apply(lambda s: int((~s.astype(bool)).sum())),
        "n_implicit_spans": g.implicit_true.apply(lambda s: int(s.astype(bool).sum())),
        "n_due_to_null_spans": g.due_to_null.apply(lambda s: int(s.astype(bool).sum())),
    }).reset_index()
    return agg


def build_reference_targets(responses: pd.DataFrame, spans: pd.DataFrame) -> pd.DataFrame:
    """One row per response (LEFT JOIN of pre-aggregated spans); zero-span responses retained as negatives."""
    agg = aggregate_spans(spans)
    base = responses[["response_id", "source_id", "model", "split", "quality"]]
    out = base.merge(agg, on="response_id", how="left", validate="one_to_one")
    if len(out) != len(responses):
        raise AssertionError("response grain changed during label aggregation")
    for c in ["n_spans", "n_nonimplicit_spans", "n_implicit_spans", "n_due_to_null_spans"]:
        out[c] = out[c].fillna(0).astype(np.int64)
    out["y_primary"] = (out.n_spans > 0).astype(np.int8)
    out["y_nonimplicit"] = (out.n_nonimplicit_spans > 0).astype(np.int8)
    out["eligible_good"] = (out.quality == "good").astype(np.int8)
    if (out.y_nonimplicit > out.y_primary).any():
        raise AssertionError("non-implicit positive without primary positive")
    return out.sort_values("response_id", key=lambda s: s.str.zfill(12)).reset_index(drop=True)
