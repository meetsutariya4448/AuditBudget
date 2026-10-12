# AuditBudget deliverables

Status legend: PASS (executed and verified), SKIP (justified optional skip), BLOCKED (genuinely blocked), PENDING.

| Milestone | Deliverable | Status | Evidence |
|---|---|---|---|
| A0 | Protocol, model grid, feature contract, analysis plan, rights register, deviations log | PASS (commit 742427e) | configs/, docs/analysis_plan.md |
| A1 | Pinned data, manifests, schema/label/content audits, SQL 01–05/09, data/label tests | PASS | manifests/data_manifest.json, evidence/a1_validation.json, reports/data_quality.md |
| A2 | Content-aware splits, feature/reference views, SQL 06–08, split/feature tests | PASS | manifests/split_manifest.json, reports/tables/split_counts.csv |
| A3 | Baselines, logistic grid, HGB, selection logs, model card | PASS — 12/12 configurations succeeded; selected M07 logistic-B C=1 | reports/tables/model_selection.csv, evidence/development_runs.json, reports/model_card.md |
| A4 | Sigmoid calibration, diagnostics, lambda selection, ablation | PASS — sigmoid on calibration sources; isotonic sensitivity (gate passed); λ_global=1, λ_pair=1 | configs/selected_method.json, reports/tables/development_calibration.csv, lambda_selection.csv, reports/figures/development_reliability.svg |
| A5 | Sampling, review gateway, estimators, formula validation | PASS | evidence/formula_checks.json, reports/tables/synthetic_mc_checks.csv, reports/tables/invalid_control_demo.csv |
| A6 | Optional HHEM challenger decision | PASS (attempted; preflight passed; secondary challenger) | docs/challenger_gate.md, evidence/challenger_preflight.json, manifests/challenger_manifest.json |
| A7 | Lock, frozen test evaluation, replay | PENDING | |
| A8 | Sensitivities and failure analysis | PENDING | |
| A9 | Figures, report, memo, cards, notebooks, presentation | PENDING | |
| A10 | Reproduction, release archive, interview guide | PENDING | |
