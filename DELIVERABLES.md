# AuditBudget deliverables and gate status

Status legend: **PASS** (executed and verified) · **SKIP** (justified optional skip) · **BLOCKED** (genuinely blocked).
Benchmark replay using previously released reference annotations; no live human review or production monitoring.

| Milestone | Deliverable | Status | Evidence |
|---|---|---|---|
| A0 | Protocol, model grid, feature contract, analysis plan (decisions D01–D12), rights register, deviations log — committed before any data processing or fitting | PASS (commit `742427e`) | configs/protocol.json, docs/analysis_plan.md |
| A1 | SHA-256-pinned data (Git blobs match upstream commit `1d52a81c` and `main`), schema/grain/membership/offset/quality/label validation, DuckDB SQL 01–05/09, content audit | PASS (30/30 checks) | manifests/data_manifest.json, evidence/a1_validation.json, reports/data_quality.md |
| A2 | Content-aware partitions (fit 1,634 / tune 504 / calibration 377 / purged 0 / test 450 sources), feature-only and reference views, SQL 06–08 | PASS (14/14 checks) | manifests/split_manifest.json, reports/tables/split_counts.csv |
| A3 | Priors, 6 sparse logistic, 4 HGB (12/12 succeeded, all converged), tune-log-loss selection | PASS | reports/tables/model_selection.csv, evidence/development_runs.json, reports/model_card.md |
| A4 | Score-only sigmoid calibration on calibration sources, grouped OOF diagnostics, isotonic sensitivity, λ_global = λ_pair = 1, generator-ID ablation | PASS | configs/selected_method.json, reports/tables/lambda_selection.csv, reports/figures/development_reliability.svg |
| A5 | Sampling designs, review gateway, SRS/stratified/paired/weighted estimators, t and Serfling intervals; exhaustive and Monte Carlo validation; invalid controls | PASS | evidence/formula_checks.json, reports/sampling_card.md |
| A6 | Optional HHEM-2.1-Open challenger: pinned revisions, local reimplementation, preflight, development calibration/λ | PASS (attempted; secondary only) | docs/challenger_gate.md, manifests/challenger_manifest.json |
| Lock | Lock manifest (69 artifacts) committed before any official-test label was read | PASS (commit `5f63cdb`) | manifests/lock_manifest.json, evidence/test_results_prelock.json |
| A7 | Frozen test evaluation; 2,000-repetition replay for every budget/design; census once; primary comparisons; exact-design diagnostics | PASS | reports/tables/test_classifier_metrics.csv, replay_summary.csv, primary_comparisons.csv, evidence/replay_run_manifest.json |
| A8 | Sensitivities (constant/inverted, non-implicit, stratification, weighted good-only, calibration, generator ablation, duplicate policy, Serfling, challenger) and failure analysis | PASS | reports/failure_analysis.md, reports/tables/sensitivity_summary.csv, relative_reductions.csv, evidence/sensitivity_manifest.json |
| A9 | Six figures + source tables, technical report, decision memo, model/sampling cards, limitations, claim ledger, two executed notebooks | PASS | reports/, decision_memo.md, evidence/claim_ledger.json, notebooks/, evidence/notebook_execution_ledger.json |
| A10 | Fresh-copy/fresh-environment reproduction, final tests, privacy audit, local release archive and checksums, interview guide, resume-bullet candidates | PASS | evidence/reproduction.json, evidence/test_results.json, evidence/public_asset_audit.json, dist/AuditBudget_v1.0.1.zip + SHA256SUMS.txt (local, Git-ignored; tag v1.0.1 supersedes v1.0 for a figure-font rendering fix, DV05), docs/interview_guide.md, docs/resume_bullet_candidates.md |
| Presentation | AuditBudget case study, review-budget viewer (20 states), 2 executed notebooks, 9 evidence pages in the local Portfolio | PASS (Portfolio commits `01f7824`, `71047bc`; site release checks 115/115; browser 44 loads, 47/47 interactions; interaction verifier 545/0; Lighthouse case study 96/100/100/100) | Portfolio `docs/auditbudget_presentation.md`, `evidence/auditbudget_*` |

## Not done by design (separate decisions)

Nothing was pushed or published; no licence chosen for this project's code; the master resume was not edited; no paid
service or cloud resource was used.
