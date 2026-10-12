"""A7 frozen official-test evaluation: apply locked models/calibration, then classifier metrics.

Requires a committed, unchanged lock (reference.verify_lock). Nothing here updates any score, map or coefficient.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import datetime as dt  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from auditbudget import reference  # noqa: E402
from auditbudget.coefficients import GRID, oracle_lambda, source_arrays  # noqa: E402
from auditbudget.evaluation import classifier_metrics  # noqa: E402
from auditbudget.models import ResourceMonitor  # noqa: E402
from auditbudget.prediction import artifact_hashes, score_rows  # noqa: E402
from auditbudget.utils import (CONFIGS, DERIVED, EVIDENCE, FEATURES_DIR, MODELS_DIR, PREDICTIONS_DIR, TABLES, environment_record,  # noqa: E402
                               git_head, read_json, sha256_file, write_json)

PAIR = ("gpt-4-0613", "llama-2-7b-chat")


def main() -> int:
    t0 = time.time()
    lock = reference.verify_lock()
    parts = pd.read_parquet(DERIVED / "partitions.parquet")
    test_ids = set(parts.loc[parts.partition == "test", "source_id"])
    fv = pd.read_parquet(FEATURES_DIR / "input_view.parquet")
    fv = fv[fv.source_id.isin(test_ids)].reset_index(drop=True)
    assert fv.source_id.nunique() == 450 and len(fv) == 2700
    with ResourceMonitor() as mon:
        preds = score_rows(fv)
    challenger = read_json(CONFIGS / "challenger_method.json") if (CONFIGS / "challenger_method.json").exists() else None
    hhem_path = PREDICTIONS_DIR / "hhem_scores_test.parquet"
    if challenger and hhem_path.exists():
        h = pd.read_parquet(hhem_path)
        if len(h) != 2700 or h.violation_score.isna().any():
            raise SystemExit("incomplete HHEM test scores")
        cal = joblib.load(MODELS_DIR / "challenger_calibration_sigmoid.joblib")
        preds = preds.merge(h[["response_id", "violation_score"]], on="response_id", validate="one_to_one")
        preds["p_hhem"] = cal.predict(preds.pop("violation_score"))
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(PREDICTIONS_DIR / "test_probabilities.parquet", index=False)

    ref = reference.load_test_reference()
    df = preds.merge(ref.rename(columns={"y_primary": "y"}), on=["response_id", "source_id", "model"], validate="one_to_one")
    assert len(df) == 2700
    variants = [c for c in ["p_sigmoid", "p_raw", "p_isotonic", "p_ablation", "p_cell_prior", "p_overall_prior", "p_hhem"] if c in df]
    metrics, rel = classifier_metrics(df, variants, B=2000)
    metrics.insert(0, "primary", metrics.model_variant == "p_sigmoid")
    metrics.to_csv(TABLES / "test_classifier_metrics.csv", index=False)
    rel.to_csv(TABLES / "test_reliability.csv", index=False)

    # source residual variance / covariance on the fixed test population (evaluator diagnostics only)
    sel = read_json(CONFIGS / "selected_method.json")
    rv = []
    for v in variants:
        for target, pair in (("global", None), ("pair", PAIR)):
            y, f = source_arrays(df.rename(columns={"y": "y_primary"}), v, pair=pair)
            for lam in GRID:
                rv.append({"score": v, "target": target, "lambda": lam, "S_Y2": float(np.var(y, ddof=1)), "S_F2": float(np.var(f, ddof=1)),
                           "S_YF": float(np.cov(y, f, ddof=1)[0, 1]), "residual_variance": float(np.var(y - lam * f, ddof=1)),
                           "ratio_to_lambda0": float(np.var(y - lam * f, ddof=1) / np.var(y, ddof=1)),
                           "oracle_lambda_explanatory_not_used": oracle_lambda(y, f),
                           "frozen_lambda": sel["lambda_global"] if target == "global" else sel["lambda_pair"]})
    pd.DataFrame(rv).to_csv(TABLES / "test_residual_variance.csv", index=False)

    # duplicate-policy test-side diagnostic: test sources whose content component held purged development sources
    linked = parts[(parts.partition == "test") & parts.linked_to_test & parts.component_id.isin(parts.loc[parts.partition == "purged", "component_id"])]
    dup = {"test_sources_with_purged_development_neighbour": int(len(linked)),
           "metrics": "NA (no test source has a near-duplicate or exact-duplicate development neighbour under P90)" if len(linked) == 0 else "see table",
           "partitions_identical_under_P95_and_EXACT": read_json(Path(__file__).resolve().parents[1] / "manifests" / "split_manifest.json")["duplicate_policy_sensitivity"]}
    write_json(EVIDENCE / "evaluation_manifest.json", {
        "stage": "A7 classifier evaluation", "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "git_head": git_head(),
        "lock_manifest_sha256": sha256_file(reference.LOCK_PATH), "lock_created_utc": lock["created_utc"],
        "frozen_artifact_hashes": artifact_hashes(), "test_predictions_sha256": sha256_file(PREDICTIONS_DIR / "test_probabilities.parquet"),
        "hhem_test_scores_sha256": sha256_file(hhem_path) if hhem_path.exists() else None,
        "variants": variants, "bootstrap": "2,000 whole-source draws per slice, identical draws across variants (paired)",
        "scoring_seconds": round(mon.wall_seconds, 2), "scoring_peak_extra_rss_mib": round(mon.peak_extra_rss_mib, 1),
        "runtime_seconds": round(time.time() - t0, 1), "duplicate_policy_test_diagnostic": dup, "environment": environment_record()})
    o = metrics[metrics.slice == "all"]
    print(o[["model_variant", "log_loss", "log_loss_lo", "log_loss_hi", "brier", "average_precision", "prevalence", "ece", "cal_slope"]].to_string(index=False))
    print(f"evaluate done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
