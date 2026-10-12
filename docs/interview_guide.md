# Interview guide — AuditBudget

**Benchmark replay using previously released reference annotations; no live human review or production monitoring.**

## One-minute introduction

AuditBudget asks whether a fixed classifier score can make a limited human review budget measure AI grounding failures more precisely. On RAGTruth's 2,700 official-test responses I trained a leakage-safe logistic surrogate, froze it, then replayed 2,000 random review samples per budget. At 128 reviewed sources assistance cut RMSE from 0.0209 to 0.0125 with adequate coverage; at 64 the gain was real but the intervals under-covered, so I did not claim it. And simply stratifying by task captured most of the gain.

## Five-minute walkthrough

1. Stakeholder, target and label semantics (implicit_true included; refusal separate).
2. Content-aware splits, fit-only features, 12-configuration selection, calibration on separate sources, λ frozen on tune.
3. Derive θ̂ = λ·mean_U(F) + mean_S(R), its FPC variance, and the budget-invariant ratio.
4. Results: primary table (64 fails coverage, 128 passes), stratification result, inverted-score failure (2.805×).
5. Recommendation and limits: stratify first; judge scores by residual variance and measured coverage; benchmark replay only.

## Detailed technical walkthrough

Open `configs/protocol.json` → `reports/data_quality.md` (30 contract checks) → `manifests/split_manifest.json` → `reports/model_card.md` → `configs/selected_method.json` → `src/auditbudget/estimators.py` and `review.py` → `evidence/formula_checks.json` → `manifests/lock_manifest.json` → `reports/tables/primary_comparisons.csv` → figures 3–6 → `reports/failure_analysis.md` → `evidence/reproduction.json`.

## Forty questions

**1. [Deep] What exactly is a grounding violation here?**  
Any annotated span in the response, including implicit_true content that is true in the world but unsupported by the supplied context. It is not factual falsehood, task failure or refusal. θ = 0.3493 on the test population.

**2. What do the quality flags mean and how did you use them?**  
Truncated and incorrect_refusal are reference-side quality categories. They stay in the primary population, are never features, and define only the good-only weighted sensitivity.

**3. Why aggregate multiple spans to one response label?**  
The estimand is the share of responses with any violation, not span counts. Spans are pre-aggregated before the LEFT JOIN so responses are never multiplied; SQL 03 shows a naive join would add rows.

**4. What is the target population?**  
Exactly 450 official-test sources × 6 historical generators = 2,700 responses, all quality categories. No universal or current-model rate.

**5. [Deep] Why can you average source means?**  
Every source has six responses, so the mean of source means equals the response mean. With unequal eligible counts (good-only target) I used weights a_g = K_g/M, and the enumeration tests show the unweighted average of group means is a different target.

**6. Sampling unit versus observation unit?**  
Sources are sampled; six labels are observed per source. 64 groups = 384 labels. Variance uses n sources, never 6n labels.

**7. Why not split individual responses into train/test?**  
Six responses share one context; splitting responses leaks the context. Splits are by content components of sources.

**8. What if two IDs share the same context?**  
I hashed canonical text and ran exact all-pair 5-shingle Jaccard; one exact duplicate pair (both train) is kept atomic; nothing linked to test, so 0 sources were purged.

**9. Does design inference need independent sources?**  
No. Labels are fixed; randomness comes only from the probability sample. Dependence matters for prediction splits, not the design-based variance.

**10. Which features are allowed?**  
Context, question, response, task and generator ID. Labels, spans, quality, temperature, dataset tag and prompt are excluded by contract and tested (SQL 07 plus code-level rejection).

**11. How did you prevent vocabulary leakage?**  
TF-IDF, cosine vocabulary and scalers are fit on fit sources only; transform never extends the vocabulary; each builder records the hash of its fit-source IDs.

**12. Why logistic regression rather than a transformer?**  
A strong, bounded, explainable baseline that runs on CPU in seconds (development run 52.7 s). The optional HHEM transformer was evaluated as a secondary challenger and was worse (0.491 vs 0.421 log loss).

**13. Why does a task × generator prior matter?**  
Prevalence varies enormously by cell (1% to 92%). The prior is a strong baseline (0.463 log loss); the selected model beat it by −0.042.

**14. Why select on log loss?**  
It is a proper scoring rule and penalises confident errors; accuracy depends on a threshold and prevalence. Brier and AP are reported alongside.

**15. What does average precision measure?**  
Ranking quality across thresholds, compared with prevalence (0.349); not calibration and not an unbiased rate.

**16. Why a dedicated calibration partition?**  
The calibration map needs labels the base model never saw; 377 calibration sources, grouped 4-fold OOF diagnostics, then one final map.

**17. How does sigmoid calibration work?**  
A two-parameter logistic map of the raw logit fitted on calibration sources (Platt targets, matching scikit-learn's FrozenEstimator path, verified in tests); constant scores fall back to an intercept-only map.

**18. When can isotonic calibration fail?**  
Small support, step overfitting and shift. A support gate was frozen in advance (≥200 sources, ≥250 of each class); it passed and isotonic was a sensitivity only.

**19. [Deep] Does calibration guarantee variance reduction?**  
No. Precision depends on residual variance. Sigmoid calibration slightly worsened test log loss (0.421 vs raw 0.418) yet raw and sigmoid give the same precision (MSE ratios 0.383 vs 0.384).

**20. [Deep] Derive the difference estimator's unbiasedness.**  
With fixed F and λ, E[I_g] = n/N, so E[(1/n)Σ I_g R_g] = mean_U(R); adding the fixed λ·mean_U(F) recovers θ. No assumption about score quality is needed.

**21. [Deep] Derive its variance and FPC.**  
Inclusion indicators sampled without replacement have covariance −(n/N)(1−n/N)/(N−1); summing gives (1−n/N)S²_R/n with N−1 and n−1 divisors. Tested by exhaustive enumeration and an independent inclusion-indicator derivation.

**22. What happens at λ = 0 and λ = 1?**  
λ = 0 is the human-only sample mean; λ = 1 is the basic difference estimator; a constant F cancels at any λ (verified exactly per repetition in the replay).

**23. [Deep] Why freeze λ outside the test?**  
A sample-chosen λ is a different estimator with extra dependence. λ_global = 1 was chosen on tune residual variance and locked before any test label was read.

**24. What is the variance-optimal coefficient?**  
S_YF / S²_F; on tune it was ≈1.0, so the grid choice λ = 1 was near optimal. The test oracle is reported as a diagnostic only.

**25. Why are exact SRS relative gains budget-invariant?**  
Both variances share (1−n/N)/n, so the ratio S²_R/S²_Y = 0.366 at every budget; 64 and 128 are not independent confirmations.

**26. [Deep] Why is the t interval approximate?**  
Bounded, skewed source residuals give no exact t pivot. Measured coverage ranged around nominal, and the assisted SRS interval at 64 groups covered only 93.8% (Wilson low 92.7%), failing the rule.

**27. What does census zero variance mean?**  
Reviewing all 450 sources gives the exact benchmark mean; design uncertainty vanishes but annotation uncertainty does not. Run once, not as coverage evidence.

**28. How do strata change the estimator?**  
Weighted within-task means, independent draws, stratum FPCs and Satterthwaite degrees of freedom. Here stratification alone captured most of the precision gain.

**29. Proportional versus Neyman allocation?**  
Proportional uses known N_h (registered). Neyman would use residual variability and must be chosen on development data; not used.

**30. [Deep] Why preserve pairing between generators?**  
Same sources for both generators keeps Cov(Y_A, Y_B) in the variance; on test Var(D) was smaller than the independent sum. Subtracting separate intervals would be too wide.

**31. Can confidence-based review be treated as random sampling?**  
No. A synthetic top-risk convenience sample was biased by +0.301; zero inclusion probabilities make unbiased estimation impossible.

**32. [Deep] How do estimators avoid unrevealed gold?**  
A review gateway copies labels only for registered sampled sources; estimators accept only gateway-issued objects; tests prove unrevealed requests and full-gold arrays are rejected.

**33. Are repeated review samples independent if sources overlap?**  
Yes in the RNG sense: each repetition is an independent draw from a registered stream; overlap across repetitions is allowed. Within a repetition all methods share sources.

**34. [Deep] What uncertainty do Monte Carlo intervals describe?**  
Replay randomness for this fixed benchmark and these frozen scores — not sampling intervals an analyst would report, not annotation error, not transfer.

**35. Why 97.5% intervals for two primary comparisons?**  
Bonferroni over two registered contrasts for approximate 95% family coverage; sensitivities are exploratory.

**36. How did you evaluate weak or miscalibrated scores?**  
Constant (ratio 1.000), inverted (ratio 2.805), raw/isotonic variants and a generator-ID ablation, all frozen before test.

**37. Why not pool FaithBench?**  
Different population and rubric; it would not be more random draws from RAGTruth.

**38. What limits the pretrained evaluator comparison?**  
Possible benchmark exposure (its card reports RAGTruth), rubric mismatch and context length. It ran locally from pinned revisions (3.14 GiB extra RSS) and stayed secondary.

**39. What makes this different from an AI-eval demo?**  
Design-based inference, FPC variances, paired covariance, an access boundary and measured coverage failures — not judge scores.

**40. How would you take this to production?**  
New sampling frame and target, real review costs and nonresponse, adjudication, fresh calibration and coverage checks. This replay does not establish production validity.

## Ten deeper explanations

**1. What exactly is a grounding violation here?** Start with an outside-context true fact: it is span-positive here because grounding is judged against the supplied context. A refusal is a separate quality failure. One binary target cannot stand for all reliability.

**5. Why can you average source means?** Two sources with six and one eligible responses must not get equal weight in a response average. Write Σ e·y / Σ e, factor into a_g = K_g/M, and check the census identity.

**19. Does calibration guarantee variance reduction?** A constant score can be perfectly calibrated on average yet gives zero precision benefit (it cancels). Conversely a miscalibrated but correlated score lowers residual variance. Different objectives.

**20. Derive the difference estimator's unbiasedness.** Write θ̂ − θ = mean_S(R) − mean_U(R) and take expectations with inclusion indicators; E[I_g] = n/N gives zero. The score can be biased; the estimator is not.

**21. Derive its variance and FPC.** Var(Σ I_g R_g / n) uses π_i = n/N and π_ij = n(n−1)/(N(N−1)); the negative covariance yields the (1 − n/N) factor with an N−1 population variance. With-replacement variance would not vanish at the census.

**23. Why freeze λ outside the test?** Choosing λ from the same sample couples the coefficient to sampling noise; the fixed-λ derivation no longer applies. Fixing λ on tune keeps the registered estimator; λ = 0 would have been an acceptable outcome.

**26. Why is the t interval approximate?** Unbiased estimates can still have poorly approximated tails. Measured coverage, Wilson bounds and the registered 0.93 floor make the failure at 64 visible rather than hidden behind a narrower width.

**30. Why preserve pairing between generators?** When hard contexts trip both generators, Cov(Y_A, Y_B) > 0 and Var(D) < Var(Y_A) + Var(Y_B). Using the same sampled sources and source-level differences keeps that term automatically.

**32. How do estimators avoid unrevealed gold?** The evaluator needs full truth to score the replay; the estimator must not. Objects holding full gold defeat the boundary, so estimators accept only gateway-issued samples and tests prove denial.

**34. What uncertainty do Monte Carlo intervals describe?** Layers: design sampling uncertainty (the 95% intervals), Monte Carlo error of the replay (MCSE, 97.5% comparison intervals), model-training variability, annotation error and transfer. Only the first two are quantified.

## If the result is questioned

Separate predictive (log loss), inferential (residual variance), interval (coverage) and implementation (access/formula) failure. The 64-group coverage failure is an interval-approximation result reported under a rule fixed in advance, not a software defect.
