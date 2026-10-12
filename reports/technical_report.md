# AuditBudget technical report

**Human-Anchored AI Evaluation Under Limited Review Budgets.** **Benchmark replay using previously released reference annotations; no live human review or production monitoring.**

Results commit `007fd61`; lock created 2026-10-12T19:35:36+00:00 (committed before any official-test label was read).
Every number is linked in `evidence/claim_ledger.json`.

## 1 · Motivation

An evaluation team often has an automatic score for every model output but can afford reference review for only a
sample. Prediction-powered and survey difference estimators promise more precise estimates by correcting the score
average with sampled residuals. Whether that holds — and whether the intervals stay honest at small budgets — is an
empirical question for a given score and population. This study answers it on a public benchmark with existing labels.

## 2 · Benchmark and rights

RAGTruth (Niu et al., ACL 2024; MIT licence; Copyright 2023 Particle Media), two files pinned by SHA-256 and matching
the Git blob IDs at upstream data commit `1d52a81c` and at current `main`. Passages are third-party content and are never
redistributed; only aggregates appear in outputs.

## 3 · Grounding semantics

Primary label: the response has **any annotated span**, including `implicit_true` content (true in the world but
unsupported by the supplied context). Non-implicit spans are a sensitivity. Quality categories (truncated, incorrect
refusal) stay in the population and are never labels or features.

## 4 · Research questions and estimands

θ = 0.3493 — the share of the 2,700 official-test responses with any annotated span (equal six-response groups make
the source average equal the response average). Δ = −0.4089 — gpt-4-0613 minus llama-2-7b-chat on the same sources.

## 5 · Grouped prediction

Official train only, split by content-aware source components into fit 1,634 / tune 504 / calibration
377 sources (one exact duplicate pair kept atomic; no near-duplicates at Jaccard ≥ 0.90; none linked to test).
Twelve registered configurations (overall prior, task × generator prior, six sparse L2 logistic, four HGB) were fitted on
fit only and selected by tune log loss: logistic on response + source TF-IDF and engineered overlap features, C = 1
(tune log loss 0.4354 vs HGB 0.4407 and cell prior 0.4797). Full development run: 52.7 s on CPU.

## 6 · Calibration

Sigmoid (Platt) map on the 377 calibration sources only, base model fingerprint unchanged. On test it slightly worsened
log loss relative to raw scores (0.421 vs 0.418); reported, not repaired.

## 7 · Estimator derivation (summary)

With fixed F and λ, each source is sampled with probability n/N, so E[mean_S(R)] = mean_U(R) and θ̂ = λ·mean_U(F) +
mean_S(R) is unbiased. Its variance is (1 − n/N)S²_R/n with S²_R = S²_Y + λ²S²_F − 2λS_YF; only a reduction of that residual
variance helps. Full derivation and stratified, paired and weighted forms: `docs/analysis_plan.md`, `reports/sampling_card.md`,
and the executed walkthrough `notebooks/02_difference_estimator_walkthrough.ipynb`.

## 8 · Sampling and replay

R = 2,000 independent draws per noncensus budget (16/32/64/128/256 groups = 96–1,536 labels) and design (SRS,
task-stratified), PCG64/SeedSequence(20261012, (design, budget, repetition)); all estimators share each draw's sources;
census once. 800,080 estimator records in 46.6 s. Estimators received only gateway-issued samples.

## 9 · Classifier results (official test, after the lock)

| Model | Log loss | Brier | AP |
|---|---|---:|---:|
| Selected logistic, sigmoid (primary) | 0.421 (0.401–0.443) | 0.136 | 0.815 |
| Selected logistic, raw | 0.418 | | |
| No generator ID, sigmoid | 0.449 | | |
| Task × generator prior | 0.463 | | 0.759 |
| HHEM-2.1-Open, sigmoid (secondary challenger) | 0.491 | | 0.693 |
| Overall prior | 0.667 | | |

Prevalence 0.349; primary ECE 0.069. Selected minus cell prior: −0.042 (−0.053 to −0.031, 2,000 whole-source bootstrap draws).

## 10 · Precision and coverage

| Groups (labels) | SRS human RMSE | SRS assisted RMSE | Stratified human RMSE | Stratified assisted RMSE |
|---|---:|---:|---:|---:|
| 16 (96) | 0.0661 | 0.0398 | 0.0418 | 0.0403 |
| 32 (192) | 0.0467 | 0.0282 | 0.0286 | 0.0271 |
| 64 (384) | 0.0314 | 0.0194 | 0.0195 | 0.0185 |
| 128 (768) | 0.0209 | 0.0125 | 0.0130 | 0.0122 |
| 256 (1,536) | 0.0111 | 0.0066 | 0.0070 | 0.0067 |

Primary comparisons (SRS, 97.5% Monte Carlo intervals for mean e²_human − e²_assisted): 64 groups 6.06×10⁻⁴
(5.41×10⁻⁴ to 6.72×10⁻⁴; exact design 6.16×10⁻⁴), claim **no** because assisted coverage 93.8% has Wilson
lower bound 92.7% < 0.93; 128 groups 2.82×10⁻⁴ (2.54×10⁻⁴ to 3.09×10⁻⁴; exact 2.57×10⁻⁴), claim **yes**
(coverage 94.8%). Exact SRS variance ratio 0.366 at every budget. Practical target (RMSE ≤ 0.03 with
adequate coverage) first met at 128 groups human-only SRS, 32 groups assisted SRS (which then fails the coverage rule
at 64), 32 groups for stratified human-only.

## 11 · Sensitivities and failures

See `reports/failure_analysis.md` and figure 6: constant scores cancel (1.000), inverted scores inflate MSE 2.805×,
calibration variants are indistinguishable, the generator-ID ablation removes the within-stratum gain (0.985), and the
paired contrast gains little (0.887). HHEM (secondary; λ_global 1) gave MSE ratio 0.420.

## 12 · Annotation and transport limitations

`reports/limitations.md`. Intervals treat annotations as truth; historical generators; one benchmark; no cost model.

## 13 · Practical implications

If review can be stratified by task, do that first — it captures most of the precision. A classifier score adds a
smaller, real within-stratum gain, but its value must be judged on residual variance and *measured* interval coverage
for the population at hand, and a poorly aligned score with λ fixed at 1 can make estimates much worse.

## 14 · Reproduction

`README.md` gives the commands. A fresh-copy, fresh-environment rebuild is recorded in `evidence/reproduction.json`.
Figures: `reports/figures/01_benchmark.svg` … `06_pair_and_failures.svg` with source tables `reports/tables/figure_*.csv`.
