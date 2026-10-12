"""Pre-lock software dry run of the replay + analysis path on the TUNE partition (development labels only).

Purpose: exercise the exact code that will be locked, before any official-test label is read. Results are not
evidence about the test population (tune was used for selection) and are written only to evidence/dry_run_replay.json.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd  # noqa: E402

from auditbudget import reference  # noqa: E402
from auditbudget.population import build_population  # noqa: E402
from auditbudget.replay import registered_methods, run_replay  # noqa: E402
from auditbudget.replay_analysis import analyze  # noqa: E402
from auditbudget.utils import CONFIGS, DERIVED, EVIDENCE, PREDICTIONS_DIR, read_json, write_json  # noqa: E402


def main(R: int = 200) -> int:
    t0 = time.time()
    sel = read_json(CONFIGS / "selected_method.json")
    parts = pd.read_parquet(DERIVED / "partitions.parquet")
    tune_ids = parts.loc[parts.partition == "tune", "source_id"]
    ref = reference.load_development_labels(tune_ids, columns=("response_id", "source_id", "model", "y_primary", "y_nonimplicit", "eligible_good"))
    ref = ref.merge(parts[["source_id", "task_type"]], on="source_id")
    preds = pd.read_parquet(PREDICTIONS_DIR / "development_predictions.parquet")
    preds = preds[preds.partition == "tune"][["response_id", "p_sigmoid", "p_raw", "p_isotonic", "p_ablation"]]
    pop, _ = build_population(ref, preds, {"sigmoid": "p_sigmoid", "raw": "p_raw", "isotonic": "p_isotonic", "ablation": "p_ablation"},
                              sel["constant_score_c"], sel["lambda_global"])
    methods = registered_methods(sel["lambda_global"], sel["lambda_pair"], sel["sensitivity_lambdas"], sel["isotonic_supported"], False)
    rec, meta = run_replay(pop, methods, R=R, progress=print)
    out = analyze(rec, pop, methods, bootstrap_B=200)
    s = out["summary"]
    checks = {
        "every_method_design_budget_present": int(s[s.groups < pop.N].groupby(["design", "groups"]).method.nunique().min()) == len(methods) + 6,
        "census_rows_exact": bool((s[s.census_row & s.target.isin(["global", "pair"])].bias.abs() < 1e-12).all()),
        "constant_score_equals_human_only": bool(((rec[rec.method == "constant_score_lambda1"].estimate.to_numpy()
                                                   - rec[rec.method == "human_only"].estimate.to_numpy())).__abs__().max() < 1e-12),
        "labels_revealed_equals_6n": bool((rec[rec.target == "global"].labels_used == rec[rec.target == "global"].groups * 6).all()),
        "primary_rows": len(out["primary"]) == 2,
    }
    write_json(EVIDENCE / "dry_run_replay.json", {"purpose": "pre-lock software dry run on tune partition (development labels); not evidence about test",
                                                  "R": R, "N": pop.N, "methods": len(methods), "records": len(rec), "checks": checks,
                                                  "seconds": round(time.time() - t0, 1), "replay_seconds": meta["seconds"],
                                                  "primary_preview_not_evidence": out["primary"][["groups", "mean_d", "lo_975", "exact_design_mse_difference",
                                                                                                     "simulation_minus_exact_in_mcse", "coverage_shrinkage"]].to_dict(orient="records")})
    print(checks, f"{time.time() - t0:.1f}s", len(rec), "records")
    print(out["primary"][["groups", "mean_d", "lo_975", "exact_design_mse_difference", "simulation_minus_exact_in_mcse", "coverage_human", "coverage_shrinkage", "claim_eligible"]])
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 200))
