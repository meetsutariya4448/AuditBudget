"""Evidence-linked claim registry: every headline number is read from a registered table row/column (or JSON key)."""
from __future__ import annotations

import json

import pandas as pd

from .utils import ROOT, sha256_file

# measured runtimes vary between runs; they are reported for the run that produced them and excluded from cross-run equality
RUNTIME_CLAIMS = {"dev_runtime", "replay_seconds"}

# id: (path, row filter, column, format)
REGISTRY = {
    "test_sources": ("reports/tables/split_counts.csv", {"partition": "test"}, "total_sources", "int"),
    "test_responses": ("reports/tables/split_counts.csv", {"partition": "test"}, "total_responses", "int"),
    "fit_sources": ("reports/tables/split_counts.csv", {"partition": "fit"}, "total_sources", "int"),
    "tune_sources": ("reports/tables/split_counts.csv", {"partition": "tune"}, "total_sources", "int"),
    "cal_sources": ("reports/tables/split_counts.csv", {"partition": "calibration"}, "total_sources", "int"),
    "purged_sources": ("reports/tables/split_counts.csv", {"partition": "purged"}, "total_sources", "int"),
    "theta": ("reports/tables/replay_summary.csv", {"target": "global", "design": "SRS", "groups": 64, "method": "human_only"}, "theta", "f4"),
    "theta_pct": ("reports/tables/replay_summary.csv", {"target": "global", "design": "SRS", "groups": 64, "method": "human_only"}, "theta", "pct1"),
    "delta_pair": ("reports/tables/replay_summary.csv", {"target": "pair", "design": "SRS", "groups": 64, "method": "pair_human_only"}, "theta", "f4"),
    "ll_sel": ("reports/tables/test_classifier_metrics.csv", {"slice": "all", "model_variant": "p_sigmoid"}, "log_loss", "f3"),
    "ll_sel_lo": ("reports/tables/test_classifier_metrics.csv", {"slice": "all", "model_variant": "p_sigmoid"}, "log_loss_lo", "f3"),
    "ll_sel_hi": ("reports/tables/test_classifier_metrics.csv", {"slice": "all", "model_variant": "p_sigmoid"}, "log_loss_hi", "f3"),
    "brier_sel": ("reports/tables/test_classifier_metrics.csv", {"slice": "all", "model_variant": "p_sigmoid"}, "brier", "f3"),
    "ap_sel": ("reports/tables/test_classifier_metrics.csv", {"slice": "all", "model_variant": "p_sigmoid"}, "average_precision", "f3"),
    "prev_test": ("reports/tables/test_classifier_metrics.csv", {"slice": "all", "model_variant": "p_sigmoid"}, "prevalence", "f3"),
    "ece_sel": ("reports/tables/test_classifier_metrics.csv", {"slice": "all", "model_variant": "p_sigmoid"}, "ece", "f3"),
    "ll_raw": ("reports/tables/test_classifier_metrics.csv", {"slice": "all", "model_variant": "p_raw"}, "log_loss", "f3"),
    "ll_cell": ("reports/tables/test_classifier_metrics.csv", {"slice": "all", "model_variant": "p_cell_prior"}, "log_loss", "f3"),
    "ap_cell": ("reports/tables/test_classifier_metrics.csv", {"slice": "all", "model_variant": "p_cell_prior"}, "average_precision", "f3"),
    "ll_overall": ("reports/tables/test_classifier_metrics.csv", {"slice": "all", "model_variant": "p_overall_prior"}, "log_loss", "f3"),
    "ll_hhem": ("reports/tables/test_classifier_metrics.csv", {"slice": "all", "model_variant": "p_hhem"}, "log_loss", "f3"),
    "ap_hhem": ("reports/tables/test_classifier_metrics.csv", {"slice": "all", "model_variant": "p_hhem"}, "average_precision", "f3"),
    "ll_abl": ("reports/tables/test_classifier_metrics.csv", {"slice": "all", "model_variant": "p_ablation"}, "log_loss", "f3"),
    "ll_diff_cell": ("reports/tables/test_classifier_metrics.csv", {"slice": "all", "model_variant": "p_sigmoid minus p_cell_prior"}, "log_loss", "f3s"),
    "ll_diff_cell_lo": ("reports/tables/test_classifier_metrics.csv", {"slice": "all", "model_variant": "p_sigmoid minus p_cell_prior"}, "log_loss_lo", "f3s"),
    "ll_diff_cell_hi": ("reports/tables/test_classifier_metrics.csv", {"slice": "all", "model_variant": "p_sigmoid minus p_cell_prior"}, "log_loss_hi", "f3s"),
    "tune_ll_sel": ("reports/tables/model_selection.csv", {"config_id": "M07_logB_C1"}, "tune_log_loss", "f4"),
    "tune_ll_hgb": ("reports/tables/model_selection.csv", {"config_id": "M09_hgb_L7_l2_0"}, "tune_log_loss", "f4"),
    "tune_ll_cell": ("reports/tables/model_selection.csv", {"config_id": "M02_cell_prior"}, "tune_log_loss", "f4"),
    "lambda_global": ("configs/selected_method.json", None, "lambda_global", "g"),
    "lambda_pair": ("configs/selected_method.json", None, "lambda_pair", "g"),
    "R": ("evidence/replay_run_manifest.json", None, "R", "int"),
    "replay_seconds": ("evidence/replay_run_manifest.json", None, "replay_wall_seconds", "f1"),
    "replay_records": ("evidence/replay_run_manifest.json", None, "records", "int"),
    "exact_ratio_srs": ("reports/tables/primary_comparisons.csv", {"groups": 64}, "exact_variance_ratio", "f3"),
    "pt_formula": ("evidence/formula_checks.json", None, "status", "str"),
    "dev_runtime": ("evidence/development_runs.json", None, "total_runtime_seconds", "f1"),
    "hhem_rss": ("evidence/challenger_preflight.json", None, "additional_rss_gib", "f2"),
    "hhem_hours": ("evidence/challenger_preflight.json", None, "projected_all_17790_hours", "f2"),
}
for n in (64, 128):
    p = "reports/tables/primary_comparisons.csv"
    for k, col, fmt in (("rmse_h", "rmse_human", "f4"), ("rmse_s", "rmse_shrinkage", "f4"), ("d", "mean_d", "e2"), ("d_lo", "lo_975", "e2"),
                        ("d_hi", "hi_975", "e2"), ("d_exact", "exact_design_mse_difference", "e2"), ("cov_h", "coverage_human", "pct1"),
                        ("cov_s", "coverage_shrinkage", "pct1"), ("cov_s_lo", "coverage_shrinkage_wilson_lo", "pct1"), ("cov_s_hi", "coverage_shrinkage_wilson_hi", "pct1"),
                        ("cov_h_lo", "coverage_human_wilson_lo", "pct1"), ("claim", "claim_eligible", "bool")):
        REGISTRY[f"{k}_{n}"] = (p, {"groups": n}, col, fmt)
S = "reports/tables/replay_summary.csv"
for design in ("SRS", "STRAT"):
    for n in (16, 32, 64, 128, 256):
        for m, short in (("human_only", "h"), ("fixed_shrinkage", "s")):
            f = {"target": "global", "design": design, "groups": n, "method": m}
            REGISTRY[f"rmse_{short}_{design}_{n}"] = (S, f, "rmse", "f4")
            REGISTRY[f"cov_{short}_{design}_{n}"] = (S, f, "coverage", "pct1")
            REGISTRY[f"width_{short}_{design}_{n}"] = (S, f, "mean_raw_width", "f3")
        for m, short in (("pair_human_only", "ph"), ("pair_fixed_shrinkage", "ps")):
            f = {"target": "pair", "design": design, "groups": n, "method": m}
            REGISTRY[f"rmse_{short}_{design}_{n}"] = (S, f, "rmse", "f4")
            REGISTRY[f"cov_{short}_{design}_{n}"] = (S, f, "coverage", "pct1")
for k, f in (("serf_w_s_64", {"target": "global", "design": "SRS", "groups": 64, "method": "fixed_shrinkage"}),
             ("serf_w_h_64", {"target": "global", "design": "SRS", "groups": 64, "method": "human_only"})):
    REGISTRY[k] = (S, f, "serfling_mean_width", "f3")
    REGISTRY[k.replace("_w_", "_c_")] = (S, f, "serfling_coverage", "pct1")
R_ = "reports/tables/relative_reductions.csv"
for key, (target, design, alt) in {"rr_srs": ("global", "SRS", "fixed_shrinkage"), "rr_strat": ("global", "STRAT", "fixed_shrinkage"),
                                   "rr_inv": ("global", "SRS", "inverted_score_lambda1"), "rr_const": ("global", "SRS", "constant_score_lambda1"),
                                   "rr_pair": ("pair", "SRS", "pair_fixed_shrinkage"), "rr_abl_strat": ("global", "STRAT", "ablation_no_generator_selected_lambda"),
                                   "rr_hhem": ("global", "SRS", "hhem_challenger_selected_lambda"), "rr_raw": ("global", "SRS", "raw_score_selected_lambda"),
                                   "rr_iso": ("global", "SRS", "isotonic_selected_lambda"), "rr_ni": ("global_nonimplicit", "SRS", "nonimplicit_fixed_shrinkage"),
                                   "rr_wg": ("weighted_good", "SRS", "weighted_good_fixed_shrinkage"), "rr_inv_strat": ("global", "STRAT", "inverted_score_lambda1"),
                                   "rr_hhem_strat": ("global", "STRAT", "hhem_challenger_selected_lambda")}.items():
    for col, suf in (("mse_ratio", ""), ("mse_ratio_lo", "_lo"), ("mse_ratio_hi", "_hi")):
        REGISTRY[key + suf] = (R_, {"target": target, "design": design, "groups": 64, "alternative": alt}, col, "f3")
PT = "reports/tables/practical_target.csv"
for key, (design, method) in {"pt_srs_h": ("SRS", "human_only"), "pt_srs_s": ("SRS", "fixed_shrinkage"), "pt_strat_h": ("STRAT", "human_only"),
                              "pt_strat_s": ("STRAT", "fixed_shrinkage"), "pt_pair_h": ("SRS", "pair_human_only"), "pt_pair_s": ("SRS", "pair_fixed_shrinkage")}.items():
    REGISTRY[key] = (PT, {"design": design, "method": method}, "first_passing_groups", "int")
INV = "reports/tables/invalid_control_demo.csv"
REGISTRY["iid_ratio_64"] = (INV, {"demo": "response_iid_variance", "n_groups": 64}, "variance_ratio_estimated_to_exact", "f2")
REGISTRY["iid_cov_64"] = (INV, {"demo": "response_iid_variance", "n_groups": 64}, "coverage", "pct1")
REGISTRY["conv_bias_64"] = (INV, {"demo": "convenience_top_risk_sample", "n_groups": 64}, "bias", "f3s")


def _fmt(v, fmt):
    if fmt == "int":
        return f"{int(round(float(v))):,}"
    if fmt == "f1":
        return f"{float(v):.1f}"
    if fmt == "f2":
        return f"{float(v):.2f}"
    if fmt == "f3":
        return f"{float(v):.3f}"
    if fmt == "f3s":
        return f"{float(v):+.3f}".replace("-", "−")
    if fmt == "f4":
        return f"{float(v):.4f}".replace("-", "−")
    if fmt == "e2":
        return f"{float(v) * 1e4:.2f}×10⁻⁴"
    if fmt == "pct1":
        return f"{100 * float(v):.1f}%"
    if fmt == "bool":
        return "yes" if bool(v) else "no"
    if fmt == "g":
        return f"{float(v):g}"
    return str(v)


def resolve(key: str) -> dict:
    path, filt, col, fmt = REGISTRY[key]
    p = ROOT / path
    if path.endswith(".json"):
        v = json.loads(p.read_text())[col]
        row = None
    else:
        df = pd.read_csv(p)
        m = pd.Series(True, index=df.index)
        for k, val in filt.items():
            m &= df[k] == val
        rows = df[m]
        if len(rows) != 1:
            raise KeyError(f"claim {key}: {len(rows)} matching rows in {path} for {filt}")
        v = rows.iloc[0][col]
        row = filt
    v = v.item() if hasattr(v, "item") else v
    return {"id": key, "source": path, "row": row, "column": col, "value": v, "display": _fmt(v, fmt), "source_sha256": sha256_file(p)}


def all_claims() -> dict:
    return {k: resolve(k) for k in REGISTRY}
