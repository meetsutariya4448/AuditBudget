"""A6 challenger development (core environment): calibration-source sigmoid map and tune-only coefficients for HHEM.

The challenger stays secondary: it cannot replace the primary surrogate, and its map/coefficients are frozen in the
lock before any official-test evaluation.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from auditbudget import reference  # noqa: E402
from auditbudget.calibration import SigmoidCalibrator, grouped_oof  # noqa: E402
from auditbudget.coefficients import oracle_lambda, select_lambda, source_arrays  # noqa: E402
from auditbudget.metrics import summary  # noqa: E402
from auditbudget.utils import (CONFIGS, DERIVED, EVIDENCE, MANIFESTS, MODELS_DIR, PREDICTIONS_DIR, ROOT, TABLES, read_json,  # noqa: E402
                               sha256_file, write_json)

PAIR = ("gpt-4-0613", "llama-2-7b-chat")


def main() -> int:
    pre = read_json(EVIDENCE / "challenger_preflight.json")
    if not pre["gate_pass"]:
        raise SystemExit("preflight gate failed; challenger is skipped")
    sc = pd.read_parquet(PREDICTIONS_DIR / "hhem_scores_tune_calibration.parquet")
    parts = pd.read_parquet(DERIVED / "partitions.parquet")
    expected = parts[parts.partition.isin(["tune", "calibration"])].shape[0] * 6
    if len(sc) != expected or sc.violation_score.isna().any():
        raise SystemExit(f"incomplete challenger scores: {len(sc)} of {expected}")
    lab = reference.load_development_labels(sc.source_id.unique())
    df = sc.merge(lab, on=["response_id", "source_id"], validate="one_to_one").merge(parts[["source_id", "cal_fold", "task_type"]], on="source_id")
    dev = pd.read_parquet(PREDICTIONS_DIR / "development_predictions.parquet")[["response_id", "p_sigmoid"]]
    df = df.merge(dev, on="response_id", validate="one_to_one")
    cal, tune = df[df.partition == "calibration"], df[df.partition == "tune"].copy()
    calib = SigmoidCalibrator().fit(cal.violation_score, cal.y_primary)
    oof = grouped_oof(cal.violation_score.to_numpy(), cal.y_primary.to_numpy(), cal.cal_fold.to_numpy(dtype=int), SigmoidCalibrator)
    tune["p_hhem"] = calib.predict(tune.violation_score)
    rows = [{"score": "hhem_raw_violation", "evaluated_on": "calibration", **summary(cal.y_primary, cal.violation_score)},
            {"score": "hhem_sigmoid", "evaluated_on": "calibration_oof", **summary(cal.y_primary, oof)},
            {"score": "hhem_raw_violation", "evaluated_on": "tune", **summary(tune.y_primary, tune.violation_score)},
            {"score": "hhem_sigmoid", "evaluated_on": "tune", **summary(tune.y_primary, tune.p_hhem)},
            {"score": "primary_sigmoid", "evaluated_on": "tune", **summary(tune.y_primary, tune.p_sigmoid)}]
    for task in ("Data2txt", "QA", "Summary"):
        t = tune[tune.task_type == task]
        rows.append({"score": "hhem_sigmoid", "evaluated_on": f"tune_task={task}", **summary(t.y_primary, t.p_hhem)})
        rows.append({"score": "primary_sigmoid", "evaluated_on": f"tune_task={task}", **summary(t.y_primary, t.p_sigmoid)})
    lam_rows, lams = [], {}
    for target, pair in (("global", None), ("pair", PAIR)):
        y, f = source_arrays(tune, "p_hhem", pair=pair)
        lam, grid = select_lambda(y, f)
        lams[target] = lam
        lam_rows += [{"score": "hhem_sigmoid", "target": target, **g, "oracle_lambda_explanatory": oracle_lambda(y, f)} for g in grid]
    res = pd.DataFrame(rows)
    res.to_csv(TABLES / "challenger_development.csv", index=False)
    pd.DataFrame(lam_rows).to_csv(TABLES / "challenger_lambda_selection.csv", index=False)
    joblib.dump(calib, MODELS_DIR / "challenger_calibration_sigmoid.joblib")
    method = {"challenger": "HHEM-2.1-Open (vectara/hallucination_evaluation_model @ de9a5e6)", "status": "secondary challenger; cannot replace the primary",
              "score_transform": "violation_score = 1 - P(consistent); sigmoid on logit(violation_score) fitted on calibration sources",
              "calibration": calib.params(), "lambda_global": lams["global"], "lambda_pair": lams["pair"],
              "calibration_artifact": "artifacts/models/challenger_calibration_sigmoid.joblib",
              "development_scores_sha256": sha256_file(PREDICTIONS_DIR / "hhem_scores_tune_calibration.parquet")}
    write_json(CONFIGS / "challenger_method.json", method)
    scoring = read_json(EVIDENCE / "challenger_scoring_tune_calibration.json")
    write_json(MANIFESTS / "challenger_manifest.json", {
        "pins": pre["pins"], "pin_verification": pre["pin_verification"], "implementation": pre["implementation"], "environment": pre["environment"],
        "environment_lock": "requirements/hhem.lock.txt", "requirements_lock_sha256": sha256_file(ROOT / "requirements" / "hhem.lock.txt"),
        "preflight": {k: pre[k] for k in ("cold_start_seconds", "warm_seconds", "projected_all_17790_hours", "additional_rss_gib", "peak_rss_gib",
                                          "repeatability_max_abs_diff", "synthetic_direction_ok", "preflight_truncated", "all_corpus_token_counts", "gate_pass")},
        "development_scoring": scoring, "method": method})
    print(res[["score", "evaluated_on", "log_loss", "brier", "average_precision", "ece"]].to_string(index=False))
    print("lambdas", lams)
    write_gate_doc(pre, scoring, res, method)
    return 0


def write_gate_doc(pre, scoring, res, method) -> None:
    t = res.set_index(["score", "evaluated_on"])
    L = ["# A6 optional challenger gate — HHEM-2.1-Open", "",
         "**Decision: attempted; preflight gate PASSED; challenger retained as a secondary comparison only.**", "",
         "## Provenance (resolved before loading)", "",
         f"* Model: `{pre['pins']['hhem_repo']}` revision `{pre['pins']['hhem_revision']}`; weights SHA-256 `{pre['pins']['hhem_weights_sha256']}` (equals the LFS object ID).",
         f"* Custom code `modeling_hhem_v2.py` (SHA-256 `{pre['pins']['hhem_modeling_code_sha256']}`) and `configuration_hhem_v2.py` inspected; it builds",
         "  `T5ForTokenClassification` from `google/flan-t5-base`, loads that foundation's config/tokenizer from a mutable reference, formats a fixed",
         "  premise/hypothesis prompt and returns softmax(first-position logits)[1] = P(consistent). It was **reimplemented locally** against the pinned",
         f"  foundation revision `{pre['pins']['foundation_revision']}` (config and tokenizer hashed); `trust_remote_code` was not used.",
         f"* Licences: {pre['pins']['license']}. Weights are cached locally (Git-ignored) and never bundled.",
         "* Benchmark overlap: the HHEM card reports RAGTruth Summary/QA evaluation results; its training data provenance is not established here,",
         "  so no unseen-benchmark or independent-generalization claim is made.", "",
         "## Interface, direction and context handling", "",
         "* Premise = the serialized supplied context (QA: question + passages JSON; Data2txt: business JSON; Summary: passage); hypothesis = response.",
         "* Support direction verified on synthetic pairs: " + "; ".join(f"'{r['hypothesis']}' given '{r['premise']}' -> {r['support']:.3f} ({r['expected']})" for r in pre["synthetic_direction_checks"]) + ".",
         f"* Violation score = 1 − support. Token cap {4096} (combined prompt), head/tail premise truncation keeping the whole response; observed max "
         f"{pre['all_corpus_token_counts']['max_after_cap']} tokens over all 17,790 pairs, {pre['all_corpus_token_counts']['at_cap_count']} at the cap, so no truncation occurred.", "",
         "## Preflight (50 development responses, CPU, float32, batch 1, 8 threads)", "",
         f"* Task allocation {pre['task_allocation']}, balanced generator rotation, including the four longest contexts per task.",
         f"* Cold start {pre['cold_start_seconds']} s; warm per-response mean {pre['warm_seconds']['mean']:.3f} s (p90 {pre['warm_seconds']['p90']:.3f} s, max {pre['warm_seconds']['max']:.3f} s).",
         f"* Additional resident memory {pre['additional_rss_gib']} GiB (limit 8); projected all-17,790 scoring {pre['projected_all_17790_hours']} h (limit 6), "
         f"from a quadratic token-time model with a p90 residual multiplier of {pre['timing_model']['p90_residual_ratio_multiplier']:.2f}.",
         f"* Repeatability max |Δ| = {pre['repeatability_max_abs_diff']}; support range {pre['support_bounds']}.", "",
         "## Development use (no official-test labels)", "",
         f"* Scored tune + calibration responses ({scoring['rows']} rows). Sigmoid map fitted on calibration sources only "
         f"(a = {method['calibration']['a_slope']:.4f}, b = {method['calibration']['b_intercept']:.4f}); λ_global = {method['lambda_global']}, λ_pair = {method['lambda_pair']} chosen on tune.",
         f"* Tune log loss: HHEM sigmoid {t.loc[('hhem_sigmoid', 'tune'), 'log_loss']:.4f} vs primary surrogate {t.loc[('primary_sigmoid', 'tune'), 'log_loss']:.4f}; "
         f"AP {t.loc[('hhem_sigmoid', 'tune'), 'average_precision']:.4f} vs {t.loc[('primary_sigmoid', 'tune'), 'average_precision']:.4f}.",
         "* Official-test HHEM scores are computed only after the committed lock and reported as a secondary comparison.", "",
         "Transformers, PyTorch and safetensors were executed for this optional challenger only, in the separate `.venv-hhem` environment."]
    (ROOT / "docs" / "challenger_gate.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
