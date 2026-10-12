# Implementation status

| Date | Milestone | State | Evidence |
|---|---|---|---|
| 2026-10-12 | A0 protocol freeze | PASS — committed `742427e` before any data processing or fitting | configs/protocol.json, docs/analysis_plan.md |
| 2026-10-12 | A1 dataset verification | PASS — SHA-256 pins, Git blob IDs at upstream data commit `1d52a81c` and current main; 30/30 contract checks; content audit (1 exact pair, 0 additional near-duplicates at J>=0.90) | manifests/data_manifest.json, evidence/a1_validation.json, reports/data_quality.md |
| 2026-10-12 | A2 splits and leakage protection | PASS — fit 1,634 / tune 504 / calibration 377 / purged 0 / test 450 sources; 14/14 separation/allowlist checks; P95/EXACT policies give identical partitions | manifests/split_manifest.json, reports/tables/split_counts.csv, evidence/a2_split_checks.json |
| 2026-10-12 | Phase 1 tests | PASS — 28 tests (data, labels, splits, features/access) | tests/ |
| 2026-10-12 | A3 baseline prediction | PASS — 12/12 registered configurations fitted (all converged; max peak extra RSS 142 MiB; total development run 53 s); selected M07_logB_C1 (tune log loss 0.4354 vs cell prior 0.4797, overall prior 0.6856) | reports/tables/model_selection.csv, evidence/development_runs.json |
| 2026-10-12 | A4 calibration and coefficients | PASS — sigmoid fitted on 377 calibration sources (base fingerprint unchanged); grouped 4-fold OOF diagnostics; isotonic sensitivity supported; λ_global = 1.0, λ_pair = 1.0; generator-ID ablation λ 1.0/0.75 | configs/selected_method.json, reports/tables/lambda_selection.csv |
| 2026-10-12 | Phase 2 tests | PASS — vocabulary provenance, forbidden-column rejection, sklearn FrozenEstimator equivalence, no-refit, OOF isolation, selection reproducibility, probability bounds | tests/test_models.py |
