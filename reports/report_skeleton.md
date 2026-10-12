# Pre-registered report skeleton (frozen with the lock, before official-test evaluation)

Every number in the final report must come from a registered table below and be linked in `evidence/claim_ledger.json`.
Unfavourable budgets, undercoverage, weak-surrogate failures and NA metrics are reported, never omitted.

## Registered output tables

| Table | Content |
|---|---|
| reports/tables/test_classifier_metrics.csv | Log loss, Brier, AP with prevalence, ECE, calibration intercept/slope; overall, 3 tasks, 6 generators; 2,000 whole-source bootstrap intervals; selected surrogate and baselines |
| reports/tables/test_reliability.csv | Ten fixed equal-width bins with counts |
| reports/tables/test_residual_variance.csv | Source residual variance/covariance by score and λ (evaluator diagnostic) |
| reports/tables/replay_summary.csv | Every target/design/budget/method: bias, MSE/RMSE, MAE, coverage with Wilson bounds, widths, MCSEs, flags, exact-design comparison |
| reports/tables/primary_comparisons.csv | The two registered SRS contrasts (n = 64, 128) with 97.5% Monte Carlo intervals, exact-design agreement and claim eligibility |
| reports/tables/paired_generator_summary.csv | gpt-4-0613 minus llama-2-7b-chat, covariance preserved |
| reports/tables/sensitivity_summary.csv | Constant/inverted scores, non-implicit labels, weighted good-only target, raw/isotonic calibration, generator ablation, challenger |
| reports/tables/relative_reductions.csv | Secondary relative MSE/RMSE ratios with 5,000 paired repetition-bootstrap resamples |
| reports/tables/practical_target.csv | First evaluated budget meeting RMSE ≤ 0.03 and the coverage rule |
| reports/tables/slice_summary.csv | Task and generator slices (task slices exact under stratification, descriptive under SRS) |
| reports/tables/census_identity.csv | Census arithmetic endpoint (R = 1) |
| reports/tables/invalid_control_demo.csv | Synthetic invalid negative controls |

## Report sections (doc 10)

Business motivation; benchmark and rights; grounding semantics; research questions; population and estimands; grouped
prediction; calibration; estimator derivation; sampling and replay; classifier results; precision and coverage;
sensitivities; failures; annotation and transport limitations; practical implications; reproduction.

## Decision memo order

1. Is assistance useful at the two primary budgets under the coverage rule? (from primary_comparisons.csv)
2. Why (residual variance, calibration, coverage) and what would change the decision.
3. Disclosures: labels previously released and inspected in aggregate, no human review hired, historical benchmark.

## Six figures (doc 10)

1 benchmark/splits · 2 prediction/calibration · 3 error versus budget · 4 interval coverage · 5 width/precision/design ·
6 pair and failures. Each from a tidy CSV in reports/tables/figure_*.csv.
