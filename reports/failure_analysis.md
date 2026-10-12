# Failure analysis and sensitivities (A8)

**Benchmark replay using previously released reference annotations; no live human review or production monitoring.** All rows are secondary/exploratory except the two registered primary comparisons.

## 1 · Interval approximation failure (primary design)

Assisted SRS intervals at 64 groups covered 93.8% (Wilson 92.7%–94.8%), failing the
pre-registered adequacy rule; the same method passed at 32 (94.8%) and 128 (94.8%). The
precision gain at 64 is real (comparison interval 5.41×10⁻⁴ to 6.72×10⁻⁴) but is **not claimed**. The
conservative Serfling diagnostic always covered (100.0%) but at 0.630 width it is too wide to be useful,
and its residual bound (b − a = 2 for λ = 1) makes it *wider* for the assisted estimator than for human-only (0.315).

## 2 · Weak and adversarial scores

| Control (64 groups, SRS) | MSE ÷ human-only (95% paired bootstrap) | Interpretation |
|---|---|---|
| Constant score, λ = 1 | 1.000 (1.000–1.000) | Correction cancels exactly (identity verified per repetition) |
| Inverted score 1 − F, λ = 1 | 2.805 (2.733–2.879) | Still unbiased; variance inflated — fixed λ = 1 with a bad score is harmful |
| Inverted score, stratified | 1.586 (1.535–1.640) | Stratification limits but does not remove the damage |

## 3 · Where the gain comes from

* Stratified human-only RMSE at 64 groups: 0.0195 vs SRS assisted 0.0194.
* Assistance within strata: MSE ratio 0.902 (0.865–0.941).
* Without generator-ID features the within-stratum gain disappears: ratio 0.985 (0.933–1.038).
  Much of the surrogate's useful signal is historical generator prevalence, not passage-level grounding judgement.

## 4 · Semantic, quality and calibration sensitivities (64 groups, SRS)

| Sensitivity | MSE ÷ human-only of the same target |
|---|---|
| Non-implicit labels (fixed scores) | 0.383 (0.357–0.411) |
| Good-quality weighted target (known weights assumed) | 0.383 (0.357–0.410) |
| Raw (uncalibrated) scores | 0.383 (0.358–0.411) |
| Isotonic calibration | 0.387 (0.361–0.415) |
| HHEM challenger (secondary) | 0.420 (0.394–0.447); stratified 0.936 |
| Paired target (A − B) | 0.887 (0.863–0.911) |

Calibration choice barely changes precision even though sigmoid calibration slightly *worsened* test log loss
(0.421 vs raw 0.418): probability calibration and residual variance are different objectives.

## 5 · Predictive failures

* The surrogate beats the task × generator prior on test log loss by −0.042 (−0.053 to
  −0.031), a real but modest margin; the HHEM challenger (0.491) was worse than that prior (0.463).
* Per-task and per-generator metrics, including NA flags, are in `reports/tables/test_classifier_metrics.csv`.

## 6 · Duplicate policy and invalid controls

* Exact-only, J ≥ 0.95 and J ≥ 0.90 content policies produce identical partitions; no development source was linked to
  test (0 purged), so the duplicate-policy sensitivity is a documented no-op.
* SYNTHETIC invalid controls: treating six labels as independent gives variance 0.16× the true value and
  53.4% coverage; a convenience top-risk sample is biased by +0.301.
