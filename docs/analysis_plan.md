# AuditBudget analysis plan (A0 research and target freeze)

Protocol ID `AuditBudget-protocol-v1`, frozen 2026-10-12 before any data processing, vocabulary fitting or model
fitting. Machine-readable contract: [`configs/protocol.json`](../configs/protocol.json),
[`configs/model_grid.json`](../configs/model_grid.json), [`configs/feature_contract.json`](../configs/feature_contract.json).
Controlling blueprint documents: 03 (estimands/sampling), 05 (experiment/claims), 15 (acceptance). Scope: polished core;
the HHEM challenger is optional and gated (A6).

AuditBudget is **Human-Anchored AI Evaluation Under Limited Review Budgets**: a reproducible statistical study in a
benchmark replay that uses existing RAGTruth human annotations. It is not a chatbot, RAG application, annotation
service or production governance tool. No favourable result is required.

## Disclosure of prior label access

Aggregate RAGTruth label counts — including official-test task × generator span-positive counts (943 primary, 894
non-implicit test positives) — were inspected during earlier research and blueprint planning. No pristine blindness is
claimed. The protocol and the later lock prevent new outcome-driven choices; they do not erase that earlier access.

## Research questions

| RQ | Evidence | Boundary |
|---|---|---|
| RQ1 predictive reliability | Source-held-out log loss, Brier, AP with prevalence, reliability, slices | Post-generation grounding prediction, not truth certification |
| RQ2 efficient measurement | Fixed-coefficient difference estimator vs human-only on identical samples | Fixed-benchmark precision, not saved review time |
| RQ3 budget sensitivity | Bias, RMSE, coverage, width at 16/32/64/128/256 groups | Repeated probability sampling, not real deployments |
| RQ4 failure/robustness | Constant/inverted scores, semantic/quality/calibration/metadata/duplicate sensitivities | Negative results stay visible |
| RQ5 paired generator comparison | gpt-4-0613 minus llama-2-7b-chat, source-level paired residuals | Historical generators, not current rankings |

## Population, labels and targets

* Population: all 450 official-test sources × 6 generators = 2,700 responses; every quality category included.
* Primary label: any annotated span (including `implicit_true`). Sensitivity: any non-implicit span.
* θ = mean over sources of Y_g (mean of six binary labels) — the response-average rate because groups are equal.
* Δ = mean over sources of (Y_gA − Y_gB), A = `gpt-4-0613`, B = `llama-2-7b-chat`. Direction and identifiers fixed now.
* Good-only weighted target (polished sensitivity) with a_g = K_g / M.
* Annotated grounding violation ≠ factual falsehood; refusal and truncation are distinct reference-side quality
  categories, never automatic labels and never predictors.

## Development and prediction (A2–A4)

Official train only, content-aware 65/20/15 fit/tune/calibration (rules in protocol). Registered grid: overall prior,
task × generator prior, six sparse L2 logistic configurations (C ∈ {0.1, 1, 10} × feature A/B), four HGB configurations
(leaves ∈ {7, 15} × l2 ∈ {0, 1}). Selection by tune log loss with tie tolerance 1e-4 and the simplicity order. Sigmoid
calibration on calibration sources only; λ_global and λ_pair from {0, .25, .5, .75, 1} by tune residual variance.

## Inference (A5) and replay (A7)

SRS without replacement and task-stratified SRS of sources; difference estimators with fixed λ; FPC variances; approximate
t intervals (SRS df n−1, stratified Satterthwaite); domain intersections with empty-set flags; census identity; Serfling
conservative diagnostic. 2,000 repetitions per noncensus budget/design, shared samples across all estimators, targets and
sensitivities within a repetition. Primary comparisons: SRS, n = 64 and 128, d_r = e²_human − e²_shrinkage, 97.5% Monte
Carlo t intervals.

## Claim rules

* Coverage adequacy: fixed-shrinkage SRS empirical coverage ≥ 0.93 **and** Wilson 95% lower bound ≥ 0.93 at that budget.
* Precision-improvement claim: comparison lower bound > 0 **and** coverage adequacy at that budget **and** no
  leakage/arithmetic failure. λ_global = 0 → identical estimators, no claim.
* Undercoverage evidence reported whenever the Wilson upper bound < 0.95.
* Practical target (secondary): RMSE ≤ 0.03 plus coverage adequacy; first passing budget on the grid, no interpolation.
* Prohibited claims: actual annotation savings, new human judgments, universal factuality, current-model superiority,
  production impact.

## Resolved ambiguities and material decisions (recorded before dependent work)

| ID | Issue in blueprint | Decision |
|---|---|---|
| D01 | Doc 05 coverage rule does not name which interval must pass | The rule applies to the estimator being recommended (fixed-shrinkage SRS interval); human-only coverage is always shown beside it |
| D02 | Doc 07 "nominal 65/20/15 boundaries" after purge | Largest-remainder quotas recomputed on post-purge stratum counts; the pre-purge doc-04 quotas are kept as reference and deviations reported |
| D03 | Canonical component ID unspecified | Lexicographically smallest source_id in the component |
| D04 | Sigmoid input/convention | Logit of the raw probability (equals the decision function for logistic/HGB); Platt target smoothing as in scikit-learn; implemented as an explicit score-only calibrator verified against `CalibratedClassifierCV(FrozenEstimator(...))` |
| D05 | Constant-score fallback value | Beta(1,1)-smoothed calibration prevalence, matching the prior models' smoothing |
| D06 | Weighted good-only target needs K_g for every source (reference-side quality metadata), which conflicts with "estimators see only sampled labels" | Eligibility counts are passed as explicit full-frame design weights (no grounding labels); the sensitivity is labelled as requiring an operationally unavailable known-weights assumption, exactly as doc 03 warns |
| D07 | Sensitivity variants (raw, isotonic, generator ablation, duplicate policy) need coefficients | Each variant's λ is chosen on tune by the same rule before the lock; λ = 1 also reported; not a new model search |
| D08 | Doc 05 task/generator replay slices under SRS can have empty or single-source task domains | Generator slices are full-population targets estimated on the shared SRS sample; task slices are reported exactly under the stratified design and descriptively under SRS (conditional-on-n_h variance, flagged unavailable when n_h < 2) |
| D09 | Serfling diagnostic constants given for global and pair targets only | Conservative diagnostic computed for SRS global and pair targets; not extended to stratified or weighted targets |
| D10 | `prompt` and `source` fields | Excluded from features (not in the doc-04 allowlist); `temperature` excluded per doc 04 |
| D11 | Duplicate-policy sensitivity content | Compare component structure and partitions under P95/EXACT; refit once only if a policy changes development membership; test metrics by purged-neighbour status are descriptive |
| D12 | Predictive bootstrap and relative-reduction bootstrap seeds | Spawn keys (7,0,0) and (8, budget, design) under master seed 20261012 |

Any later change to these choices before the lock is logged in [`evidence/deviations.md`](../evidence/deviations.md);
after the lock only genuine bug fixes are allowed, documented, with every affected output regenerated.
