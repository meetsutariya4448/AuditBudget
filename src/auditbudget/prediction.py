"""Apply frozen models and calibration maps to feature-view rows. Writes no labels."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from .data import GENERATORS
from .features import engineered
from .utils import CONFIGS, MODELS_DIR, read_json, sha256_file

SCORE_COLUMNS = ("p_sigmoid", "p_raw", "p_isotonic", "p_ablation", "p_cell_prior", "p_overall_prior")


def frozen_artifact_paths() -> dict:
    sel = read_json(CONFIGS / "selected_method.json")
    paths = {"selected_base": MODELS_DIR / "selected_base.joblib", "calibration_sigmoid": MODELS_DIR / "calibration_sigmoid.joblib",
             "ablation_base": MODELS_DIR / "ablation_no_generator_base.joblib",
             "ablation_calibration": MODELS_DIR / "ablation_no_generator_calibration_sigmoid.joblib",
             "cell_prior": MODELS_DIR / "candidates" / "M02_cell_prior.joblib", "overall_prior": MODELS_DIR / "candidates" / "M01_overall_prior.joblib"}
    if sel["isotonic_supported"]:
        paths["calibration_isotonic"] = MODELS_DIR / "calibration_isotonic.joblib"
    return paths


def score_rows(fv: pd.DataFrame) -> pd.DataFrame:
    paths = frozen_artifact_paths()
    sel = read_json(CONFIGS / "selected_method.json")
    base = joblib.load(paths["selected_base"])
    if base.fingerprint() != sel["base_fingerprint"]:
        raise AssertionError("selected base model does not match the frozen fingerprint")
    eng = engineered(fv)
    raw = base.predict_proba(fv, eng)
    out = fv[["response_id", "source_id", "task_type", "model"]].copy()
    out["p_raw"] = raw
    out["p_sigmoid"] = joblib.load(paths["calibration_sigmoid"]).predict(raw)
    if "calibration_isotonic" in paths:
        out["p_isotonic"] = joblib.load(paths["calibration_isotonic"]).predict(raw)
    abl = joblib.load(paths["ablation_base"])
    out["p_ablation"] = joblib.load(paths["ablation_calibration"]).predict(abl.predict_proba(fv, eng))
    out["p_cell_prior"] = joblib.load(paths["cell_prior"]).predict_proba(fv, eng)
    out["p_overall_prior"] = joblib.load(paths["overall_prior"]).predict_proba(fv, eng)
    cols = [c for c in out.columns if c.startswith("p_")]
    vals = out[cols].to_numpy()
    if not (np.isfinite(vals).all() and (vals >= 0).all() and (vals <= 1).all()):
        raise AssertionError("frozen predictions outside [0, 1]")
    return out


def to_matrix(df: pd.DataFrame, col: str, source_order: list[str]) -> np.ndarray:
    """(N, 6) matrix in the fixed generator order for the given source order."""
    wide = df.pivot(index="source_id", columns="model", values=col)
    return wide.loc[source_order, list(GENERATORS)].to_numpy(dtype=np.float64)


def artifact_hashes() -> dict:
    return {k: sha256_file(p) for k, p in frozen_artifact_paths().items()}
