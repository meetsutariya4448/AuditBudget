"""A2 content-aware partitions, feature-only view and leakage checks.

Uses only source IDs, tasks, official split and content components for assignment. Development labels are read only
for the calibration support gate and development prevalence; no official-test labels are read.
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd  # noqa: E402

from auditbudget import db, reference  # noqa: E402
from auditbudget.splits import PARTS, assign_partitions, calibration_folds, largest_remainder  # noqa: E402
from auditbudget.utils import (DERIVED, EVIDENCE, FEATURES_DIR, MANIFESTS, TABLES, load_config, sha256_file, sha256_ids,  # noqa: E402
                               write_json)

FEATURE_VIEW = FEATURES_DIR / "input_view.parquet"


def build_feature_view(sources: pd.DataFrame, responses: pd.DataFrame, allowed: list[str]) -> pd.DataFrame:
    fv = responses[["response_id", "source_id", "model", "response_text"]].merge(
        sources[["source_id", "task_type", "context_text", "question_text", "source_info_kind", "n_structured_fields", "n_null_structured_fields"]],
        on="source_id", how="left", validate="many_to_one")
    fv["source_info_is_dict"] = fv.pop("source_info_kind").eq("dict")
    fv = fv[["response_id", "source_id", "task_type", "model", "context_text", "question_text", "response_text",
             "source_info_is_dict", "n_structured_fields", "n_null_structured_fields"]]
    extra = set(fv.columns) - set(allowed)
    if extra:
        raise AssertionError(f"feature view has non-allowlisted columns {extra}")
    return fv.sort_values("response_id", key=lambda s: s.str.zfill(12)).reset_index(drop=True)


def main() -> int:
    contract = load_config("feature_contract.json")
    protocol = load_config("protocol.json")
    sources = pd.read_parquet(DERIVED / "sources.parquet")
    responses = pd.read_parquet(DERIVED / "responses.parquet")
    comps = pd.read_parquet(DERIVED / "content_components.parquet")

    assign, diag = assign_partitions(comps, "component_P90")
    folds = calibration_folds(assign)
    assign["cal_fold"] = assign.source_id.map(folds).astype("Int64")
    for pol in ("P95", "EXACT"):
        alt, _ = assign_partitions(comps, f"component_{pol}")
        assign[f"partition_{pol}"] = assign.source_id.map(alt.set_index("source_id").partition)
    assign = assign.sort_values("source_id", key=lambda s: s.str.zfill(12)).reset_index(drop=True)
    assign.to_parquet(DERIVED / "partitions.parquet", index=False)

    fv = build_feature_view(sources, responses, contract["feature_view_columns_allowed"])
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    fv.to_parquet(FEATURE_VIEW, index=False)

    # ---- SQL separation / allowlist / aggregation checks ----
    allow = pd.DataFrame({"name": contract["feature_view_columns_allowed"]})
    forbid = pd.DataFrame({"name": contract["forbidden_columns"]})
    con = db.connect({"partitions": assign, "responses": responses, "feature_view": fv, "allowlist": allow, "forbidden": forbid,
                      "reference_targets": pd.read_parquet(reference.REFERENCE_PATH, columns=["response_id", "source_id", "y_primary", "y_nonimplicit"])})
    sep = db.run_sql(con, "06_split_separation.sql")
    cols = db.run_sql(con, "07_feature_allowlist.sql")
    agg = db.run_sql(con, "08_label_aggregation.sql")
    checks = []
    for r in sep.itertuples():
        checks.append({"check": r.check_name, "observed": int(r.violations), "expected": 0, "pass": int(r.violations) == 0})
    checks.append({"check": "feature view columns all allowlisted", "observed": int((~cols.allowlisted).sum()), "expected": 0, "pass": bool(cols.allowlisted.all())})
    checks.append({"check": "feature view forbidden columns", "observed": int(cols.forbidden.sum()), "expected": 0, "pass": not bool(cols.forbidden.any())})
    checks.append({"check": "sources without six labels", "observed": int(agg.sources_without_six_labels.sum()), "expected": 0, "pass": int(agg.sources_without_six_labels.sum()) == 0})
    checks.append({"check": "source means not multiples of 1/6", "observed": int(agg.non_sixth_means.sum()), "expected": 0, "pass": int(agg.non_sixth_means.sum()) == 0})
    test_n = int((assign.partition == "test").sum())
    checks.append({"check": "official test preserved (sources)", "observed": test_n, "expected": 450, "pass": test_n == 450})
    checks.append({"check": "feature view rows", "observed": len(fv), "expected": 17790, "pass": len(fv) == 17790})

    # ---- development-only labels: calibration support gate and partition prevalence ----
    dev_ids = assign.loc[assign.partition.isin(PARTS), "source_id"]
    dev = reference.load_development_labels(dev_ids).merge(assign[["source_id", "partition", "task_type"]], on="source_id")
    cal = dev[dev.partition == "calibration"]
    n_cal_sources = cal.source_id.nunique()
    gate = {"calibration_sources": int(n_cal_sources), "calibration_positive_responses": int(cal.y_primary.sum()),
            "calibration_negative_responses": int((1 - cal.y_primary).sum()),
            "min_sources": 150, "pass": bool(n_cal_sources >= 150 and cal.y_primary.nunique() == 2)}
    checks.append({"check": "calibration support gate (>=150 sources, both classes)", "observed": gate["calibration_sources"], "expected": ">=150", "pass": gate["pass"]})
    iso = {"min_sources": 200, "min_pos": 250, "min_neg": 250}
    iso["pass"] = bool(n_cal_sources >= 200 and gate["calibration_positive_responses"] >= 250 and gate["calibration_negative_responses"] >= 250)

    counts = (assign.groupby(["partition", "task_type"]).size().unstack(fill_value=0).reindex(["fit", "tune", "calibration", "purged", "test"], fill_value=0))
    counts["total_sources"] = counts.sum(axis=1)
    counts["total_responses"] = counts["total_sources"] * 6
    counts = counts.reset_index()
    prev = dev.groupby("partition").y_primary.agg(["size", "sum", "mean"]).reindex(list(PARTS)).reset_index().rename(
        columns={"size": "responses", "sum": "primary_positive", "mean": "primary_prevalence"})
    TABLES.mkdir(parents=True, exist_ok=True)
    counts.to_csv(TABLES / "split_counts.csv", index=False)
    diag.to_csv(TABLES / "split_quota_diagnostics.csv", index=False)
    prev.to_csv(TABLES / "development_prevalence.csv", index=False)

    policy_identical = {pol: bool((assign.partition == assign[f"partition_{pol}"]).all()) for pol in ("P95", "EXACT")}
    nominal = protocol["development"]["nominal_quotas_pre_purge"]
    fold_sizes = assign.dropna(subset=["cal_fold"]).groupby("cal_fold").size().to_dict()
    failed = [c for c in checks if not c["pass"]]
    manifest = {
        "stage": "A2", "status": "PASS" if not failed else "FAIL",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "policy": "P90 content components (exact canonical OR 5-shingle Jaccard >= 0.90), salt AuditBudget-dev-v1, snapped whole-component boundaries",
        "purged_development_sources": int((assign.partition == "purged").sum()),
        "multi_source_components_in_development": int((assign[assign.partition.isin(PARTS)].groupby("component_id").size() > 1).sum()),
        "counts_sources": {p: int((assign.partition == p).sum()) for p in ["fit", "tune", "calibration", "purged", "test"]},
        "counts_by_task": counts.to_dict(orient="records"),
        "nominal_quotas_pre_purge": nominal,
        "post_purge_quotas": {r.stratum: [r.quota_fit, r.quota_tune, r.quota_calibration] for r in diag.itertuples()},
        "actual_vs_quota": diag.to_dict(orient="records"),
        "largest_remainder_check": {t: largest_remainder(n) for t, n in {"Data2txt": 883, "QA": 839, "Summary": 793}.items()},
        "calibration_folds_sources": {str(k): int(v) for k, v in fold_sizes.items()},
        "calibration_support_gate": gate, "isotonic_support_gate": iso,
        "duplicate_policy_sensitivity": {"partitions_identical_to_P90": policy_identical,
                                         "consequence": "no sensitivity refit required when identical (protocol D11)"},
        "membership_hashes": {p: sha256_ids(assign.loc[assign.partition == p, "source_id"]) for p in ["fit", "tune", "calibration", "purged", "test"]},
        "partitions_file_sha256": sha256_file(DERIVED / "partitions.parquet"),
        "feature_view_sha256": sha256_file(FEATURE_VIEW),
        "feature_view_columns": list(fv.columns),
        "checks": checks, "failed": failed,
        "note": "Row-level membership (source IDs) is private in data/derived/partitions.parquet; this manifest holds counts and hashes only.",
    }
    write_json(MANIFESTS / "split_manifest.json", manifest)
    write_json(EVIDENCE / "a2_split_checks.json", {"checks": checks, "sql_06": sep.to_dict(orient="records"), "sql_07": cols.to_dict(orient="records"),
                                                  "sql_08": agg.drop(columns=["primary_positive", "nonimplicit_positive"]).assign(
                                                      note="label sums omitted for test rows").to_dict(orient="records")})
    print(counts.to_string(index=False))
    print(diag.to_string(index=False))
    print("cal gate", gate, "isotonic", iso, "policy identical", policy_identical)
    print(f"A2 {manifest['status']}: {len(checks) - len(failed)}/{len(checks)} checks")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
