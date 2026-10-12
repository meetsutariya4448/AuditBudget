"""Content-aware deterministic development partitions (fit / tune / calibration) and calibration folds.

Uses only source IDs, task types, official split and content components — never reference labels.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

PARTS = ("fit", "tune", "calibration")
FRACTIONS = (0.65, 0.20, 0.15)
SALT = "AuditBudget-dev-v1"


def largest_remainder(total: int, fractions=FRACTIONS) -> list[int]:
    raw = [total * f for f in fractions]
    base = [int(np.floor(x)) for x in raw]
    rem = total - sum(base)
    order = sorted(range(len(raw)), key=lambda k: (-(raw[k] - base[k]), k))  # ties: fit, tune, calibration
    for k in order[:rem]:
        base[k] += 1
    return base


def salted_order_key(component_id: str, salt: str = SALT) -> str:
    return hashlib.sha256((salt + component_id).encode("utf-8")).hexdigest()


def snap(cum: np.ndarray, target: int, lower: int = 0) -> int:
    """Nearest whole-component boundary (cumulative count) to target; earlier boundary on ties."""
    cands = np.concatenate([[0], cum])
    cands = cands[cands >= lower]
    dist = np.abs(cands - target)
    return int(cands[np.flatnonzero(dist == dist.min())[0]])


def assign_partitions(per_source: pd.DataFrame, component_col: str = "component_P90") -> tuple[pd.DataFrame, pd.DataFrame]:
    """per_source: source_id, task_type, official_split, <component_col>.

    Returns (assignment per source, stratum diagnostics). Official-test sources keep partition 'test'; development
    sources in components linked to any test source are 'purged'.
    """
    df = per_source[["source_id", "task_type", "official_split", component_col]].rename(columns={component_col: "component_id"}).copy()
    comp_has_test = df.groupby("component_id").official_split.apply(lambda s: (s == "test").any())
    df["linked_to_test"] = df.component_id.map(comp_has_test)
    df["partition"] = np.where(df.official_split == "test", "test", np.where(df.linked_to_test, "purged", ""))
    dev = df[df.partition == ""]
    comp = dev.groupby("component_id").agg(size=("source_id", "size"), signature=("task_type", lambda s: "+".join(sorted(set(s))))).reset_index()
    comp["order_key"] = comp.component_id.map(salted_order_key)
    diags = []
    comp_part = {}
    for sig, g in comp.groupby("signature", sort=True):
        g = g.sort_values("order_key")
        total = int(g["size"].sum())
        q = largest_remainder(total)
        cum = np.cumsum(g["size"].to_numpy())
        b1 = snap(cum, q[0])
        b2 = snap(cum, q[0] + q[1], lower=b1)
        start = np.concatenate([[0], cum[:-1]])
        part = np.where(start < b1, "fit", np.where(start < b2, "tune", "calibration"))
        comp_part.update(dict(zip(g.component_id, part)))
        actual = [b1, b2 - b1, total - b2]
        diags.append({"stratum": sig, "sources": total, "components": len(g), "quota_fit": q[0], "quota_tune": q[1], "quota_calibration": q[2],
                      "actual_fit": actual[0], "actual_tune": actual[1], "actual_calibration": actual[2],
                      "deviation_fit": actual[0] - q[0], "deviation_tune": actual[1] - q[1], "deviation_calibration": actual[2] - q[2]})
    mask = df.partition == ""
    df.loc[mask, "partition"] = df.loc[mask, "component_id"].map(comp_part)
    if (df.partition == "").any():
        raise AssertionError("unassigned development sources")
    return df, pd.DataFrame(diags)


def calibration_folds(assign: pd.DataFrame, k: int = 4) -> pd.Series:
    """Round-robin source-group folds over calibration components ordered by a separate salted hash."""
    cal = assign[assign.partition == "calibration"]
    comps = sorted(cal.component_id.unique(), key=lambda c: salted_order_key(c, SALT + "calfold"))
    fold_of = {c: i % k for i, c in enumerate(comps)}
    return cal.set_index("source_id").component_id.map(fold_of).rename("cal_fold")
