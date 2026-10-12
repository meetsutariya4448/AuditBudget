"""A7-A8 registered review-budget replay on the frozen official-test population.

Requires the committed lock and the A7 frozen predictions. R = 2,000 per noncensus budget/design; census once.
"""
from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from auditbudget import reference  # noqa: E402
from auditbudget.models import ResourceMonitor  # noqa: E402
from auditbudget.population import build_population  # noqa: E402
from auditbudget.replay import registered_methods, run_replay  # noqa: E402
from auditbudget.replay_analysis import analyze  # noqa: E402
from auditbudget.sampling import BUDGETS, REGISTERED_ALLOCATIONS, proportional_allocation  # noqa: E402
from auditbudget.utils import (CONFIGS, EVIDENCE, PREDICTIONS_DIR, REPLAY_DIR, TABLES, environment_record, git_head, read_json,  # noqa: E402
                               sha256_file, write_json)

R = 2000


def main() -> int:
    t0 = time.time()
    lock = reference.verify_lock()
    ev = read_json(EVIDENCE / "evaluation_manifest.json")
    pred_path = PREDICTIONS_DIR / "test_probabilities.parquet"
    if sha256_file(pred_path) != ev["test_predictions_sha256"]:
        raise SystemExit("test predictions differ from the A7 evaluation manifest")
    preds = pd.read_parquet(pred_path)
    ref = reference.load_test_reference()
    ref = ref.merge(preds[["response_id", "task_type"]], on="response_id")
    sel = read_json(CONFIGS / "selected_method.json")
    ch = read_json(CONFIGS / "challenger_method.json") if (CONFIGS / "challenger_method.json").exists() else None
    have_hhem = ch is not None and "p_hhem" in preds
    score_map = {"sigmoid": "p_sigmoid", "raw": "p_raw", "ablation": "p_ablation"}
    if sel["isotonic_supported"]:
        score_map["isotonic"] = "p_isotonic"
    if have_hhem:
        score_map["hhem"] = "p_hhem"
    pop, order = build_population(ref, preds.drop(columns=["source_id", "task_type", "model"]), score_map, sel["constant_score_c"], sel["lambda_global"])
    assert pop.N == 450 and tuple(int((pop.strata == h).sum()) for h in range(3)) == (150, 150, 150)
    assert all(proportional_allocation(n, (150, 150, 150)) == REGISTERED_ALLOCATIONS[n] for n in BUDGETS)
    methods = registered_methods(sel["lambda_global"], sel["lambda_pair"], sel["sensitivity_lambdas"], sel["isotonic_supported"], have_hhem,
                                 {"global": ch["lambda_global"], "pair": ch["lambda_pair"]} if have_hhem else None)
    with ResourceMonitor() as mon:
        rec, meta = run_replay(pop, methods, R=R, progress=print)
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    rec.to_parquet(REPLAY_DIR / "replay_records.parquet", index=False)
    with ResourceMonitor() as amon:
        out = analyze(rec, pop, methods, bootstrap_B=5000)
    s = out["summary"]
    cols_first = ["target", "design", "groups", "labels_revealed_per_review", "method", "family", "score", "lambda", "label", "R", "theta", "bias", "bias_mcse",
                  "mse", "mse_mcse", "rmse", "rmse_mcse", "mae", "coverage", "coverage_mcse", "coverage_wilson_lo", "coverage_wilson_hi", "coverage_rule_pass",
                  "undercoverage_evidence", "mean_raw_width", "raw_width_mcse", "mean_domain_width", "domain_width_mcse", "zero_sample_variance_rate",
                  "out_of_domain_estimate_rate", "raw_endpoint_outside_rate", "empty_domain_interval_rate", "unavailable_rate", "empirical_variance",
                  "mean_variance_estimate", "exact_design_variance", "empirical_to_exact_variance_ratio", "mean_vhat_to_exact_ratio", "serfling_coverage",
                  "serfling_mean_width", "mean_labels_used", "census_row"]
    s = s[[c for c in cols_first if c in s.columns]]
    s.to_csv(TABLES / "replay_summary.csv", index=False)
    out["primary"].to_csv(TABLES / "primary_comparisons.csv", index=False)
    out["relative"].to_csv(TABLES / "relative_reductions.csv", index=False)
    out["practical"].to_csv(TABLES / "practical_target.csv", index=False)
    s[s.target == "pair"].to_csv(TABLES / "paired_generator_summary.csv", index=False)
    write_json(TABLES.parent / "tables" / "paired_generator_covariance.json", out["pair_covariance"])
    s[s.family.isin(["sensitivity", "challenger"]) | s.method.isin(["human_only", "basic_assisted", "fixed_shrinkage"])].to_csv(TABLES / "sensitivity_summary.csv", index=False)
    s[s.family == "slice"].to_csv(TABLES / "slice_summary.csv", index=False)
    s[s.census_row].to_csv(TABLES / "census_identity.csv", index=False)
    s[["target", "design", "groups", "method", "R", "empirical_variance", "mean_variance_estimate", "exact_design_variance", "empirical_to_exact_variance_ratio",
       "mean_vhat_to_exact_ratio", "bias", "bias_mcse"]].to_csv(TABLES / "design_diagnostics.csv", index=False)

    prim = out["primary"]
    claims = {"primary_comparisons": prim[["groups", "mean_d", "lo_975", "hi_975", "coverage_shrinkage", "coverage_shrinkage_wilson_lo", "coverage_rule_pass_shrinkage",
                                           "claim_eligible", "claim_text"]].to_dict(orient="records"),
              "any_precision_claim": bool(prim.claim_eligible.any()),
              "rule": read_json(CONFIGS / "protocol.json")["claim_rules"]}
    write_json(EVIDENCE / "claim_eligibility.json", claims)
    write_json(EVIDENCE / "replay_run_manifest.json", {
        "stage": "A7-A8 replay", "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "git_head": git_head(),
        "lock_manifest_sha256": sha256_file(reference.LOCK_PATH), "lock_created_utc": lock["created_utc"],
        "test_predictions_sha256": sha256_file(pred_path), "R": R, "budgets": list(BUDGETS), "census_runs_per_design": 1,
        "rng": "PCG64 / SeedSequence(entropy=20261012, spawn_key=(design_code, budget, repetition)); design codes SRS=1, STRAT=2",
        "numpy_version": np.__version__, "methods": [m.__dict__ for m in methods], "records": len(rec),
        "records_sha256": sha256_file(REPLAY_DIR / "replay_records.parquet"), **meta,
        "replay_wall_seconds": round(mon.wall_seconds, 1), "replay_peak_extra_rss_mib": round(mon.peak_extra_rss_mib, 1),
        "analysis_wall_seconds": round(amon.wall_seconds, 1), "total_seconds": round(time.time() - t0, 1),
        "challenger_included": have_hhem, "environment": environment_record()})
    write_json(EVIDENCE / "sensitivity_manifest.json", {
        "registered_sensitivities": read_json(CONFIGS / "protocol.json")["sensitivities"],
        "executed_methods": [m.name for m in methods if m.family in ("sensitivity", "challenger")],
        "duplicate_policy": read_json(EVIDENCE / "evaluation_manifest.json")["duplicate_policy_test_diagnostic"],
        "multiplicity": "all sensitivities secondary/exploratory; only the two primary comparisons form the 97.5% family",
        "primary_outputs_untouched": "sensitivities are computed on the same samples and written to separate tables"})
    print(prim[["groups", "mean_d", "lo_975", "hi_975", "exact_design_mse_difference", "simulation_minus_exact_in_mcse", "rmse_human", "rmse_shrinkage",
                "coverage_human", "coverage_shrinkage", "coverage_shrinkage_wilson_lo", "claim_eligible"]].to_string(index=False))
    print(f"replay done: {len(rec)} records in {mon.wall_seconds:.1f}s; total {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
