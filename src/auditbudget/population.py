"""Assemble the evaluator's Population (fixed generator order, sorted sources) from reference rows and frozen scores."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import GENERATORS, TASKS
from .replay import Population


def _matrix(df: pd.DataFrame, col: str, order: list[str]) -> np.ndarray:
    wide = df.pivot(index="source_id", columns="model", values=col)
    m = wide.loc[order, list(GENERATORS)].to_numpy(dtype=np.float64)
    if np.isnan(m).any():
        raise AssertionError(f"incomplete source x generator matrix for {col}")
    return m


def build_population(ref: pd.DataFrame, preds: pd.DataFrame, score_map: dict, constant_c: float, lambda_global: float) -> tuple[Population, list[str]]:
    """ref: response_id, source_id, model, task_type, y_primary, y_nonimplicit, eligible_good.
    preds: response_id plus score columns. score_map: population score name -> prediction column."""
    df = ref.merge(preds, on="response_id", how="inner", validate="one_to_one", suffixes=("", "_pred"))
    if len(df) != len(ref):
        raise AssertionError("predictions do not cover every reference response")
    order = sorted(df.source_id.unique(), key=lambda s: s.zfill(12))
    task = df.drop_duplicates("source_id").set_index("source_id").task_type.loc[order]
    strata = task.map({t: k for k, t in enumerate(TASKS)}).to_numpy()
    scores = {name: _matrix(df, col, order) for name, col in score_map.items()}
    scores["constant"] = np.full_like(scores["sigmoid"], constant_c)
    scores["inverted"] = 1.0 - scores["sigmoid"]
    pop = Population(labels_primary=_matrix(df, "y_primary", order).astype(np.int8), labels_nonimplicit=_matrix(df, "y_nonimplicit", order).astype(np.int8),
                     eligible_good=_matrix(df, "eligible_good", order).astype(np.int8), strata=strata, scores=scores, task_names=TASKS,
                     truth={"lambda_global": lambda_global})
    return pop, order
