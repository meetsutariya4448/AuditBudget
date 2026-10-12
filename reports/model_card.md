# Model card — AuditBudget grounding-violation surrogate

Benchmark replay using previously released RAGTruth reference annotations. The surrogate is an auxiliary
prediction for finite-population difference estimation; it is never treated as truth.

## Intended use and target

* Predicts the probability that a historical RAGTruth response carries **any annotated grounding-violation span**
  (implicit_true included) given the supplied context, the response, the task and the historical generator ID.
* Not a factuality detector, not a refusal/truncation detector, not validated for current models or other domains.

## Data and partitions (official train only)

* Fit 1634 / tune 504 / calibration 377 sources (six responses each); 0 development sources purged for content links to official test.
* Content components (exact canonical text or 5-shingle Jaccard ≥ 0.90) are atomic; official test (450 sources) is untouched.

## Features (contract AuditBudget-features-v1)

* A: response word TF-IDF (1–2-grams, min_df 3, ≤32,000), task and generator indicators, log response length.
* B: A + source TF-IDF (≤16,000), fit-only shared-vocabulary context/response cosine, token overlap, context length, length
  ratio, absent-number fraction, absent-capitalized-token fraction, structured-field counts, question overlap.
* HGB: the numeric features of B plus task/generator categorical codes.
* Excluded: labels, spans, quality, temperature, dataset-of-origin tag, prompt text, IDs. All vocabularies/scalers fitted on fit sources only.

## Registered selection (tune log loss; 12 configurations attempted, 0 failed)

| Config | Family | Tune log loss | Tune Brier | Tune AP | Fit s | Peak extra RSS MiB | Converged |
|---|---|---:|---:|---:|---:|---:|---|
| M01_overall_prior | overall_prior | 0.6856 | 0.2462 | 0.4378 | 0.00 | 0.0 | nan |
| M02_cell_prior | cell_prior | 0.4797 | 0.1576 | 0.8043 | 0.00 | 0.3 | nan |
| M03_logA_C0.1 | logistic_A | 0.4748 | 0.1549 | 0.8338 | 2.16 | 120.0 | True |
| M04_logA_C1 | logistic_A | 0.4665 | 0.1521 | 0.8407 | 2.25 | 26.7 | True |
| M05_logA_C10 | logistic_A | 0.5119 | 0.1642 | 0.8245 | 2.40 | 20.9 | True |
| M06_logB_C0.1 | logistic_B | 0.4482 | 0.1440 | 0.8516 | 5.63 | 141.4 | True |
| M07_logB_C1 **(selected)** | logistic_B | 0.4354 | 0.1396 | 0.8621 | 6.95 | 31.2 | True |
| M08_logB_C10 | logistic_B | 0.4792 | 0.1503 | 0.8512 | 8.77 | 40.6 | True |
| M09_hgb_L7_l2_0 | hgb | 0.4407 | 0.1424 | 0.8526 | 1.78 | 0.7 | True |
| M10_hgb_L7_l2_1 | hgb | 0.4407 | 0.1424 | 0.8525 | 1.81 | 0.4 | True |
| M11_hgb_L15_l2_0 | hgb | 0.4421 | 0.1427 | 0.8505 | 1.90 | 0.8 | True |
| M12_hgb_L15_l2_1 | hgb | 0.4428 | 0.1431 | 0.8501 | 1.87 | 2.5 | True |

Tune prevalence 0.4378. Selection: lowest tune log loss with 1e-4 tie tolerance and the registered
simplicity order. Tune losses are reused development evidence and optimistic, not held-out results.

## Calibration (dedicated calibration sources)

* Primary: sigmoid (Platt) on logit(raw p): slope a = 0.9649, intercept b = 0.0410 (n = 2262 responses). Base model fingerprint unchanged by calibration.
* Isotonic sensitivity attempted: True (support gate ≥200 sources, ≥250 positives, ≥250 negatives).

| Score | Evaluated on | Log loss | Brier | AP | ECE | Cal. intercept | Cal. slope |
|---|---|---:|---:|---:|---:|---:|---:|
| sigmoid | calibration_oof | 0.4376 | 0.1408 | 0.8601 | 0.0170 | -0.0006 | 1.0039 |
| sigmoid | tune | 0.4358 | 0.1400 | 0.8621 | 0.0284 | -0.0887 | 1.0173 |
| raw | calibration_oof | 0.4375 | 0.1405 | 0.8603 | 0.0222 | 0.0480 | 0.9696 |
| raw | tune | 0.4354 | 0.1396 | 0.8621 | 0.0285 | -0.0428 | 0.9817 |
| isotonic | calibration_oof | 0.4529 | 0.1414 | 0.8500 | 0.0106 | -0.0021 | 0.8885 |
| isotonic | tune | 0.4387 | 0.1401 | 0.8500 | 0.0175 | -0.0913 | 0.9508 |
| baseline_M01_overall_prior | tune | 0.6856 | 0.2462 | 0.4378 | 0.0090 | -0.0366 | NA |
| baseline_M02_cell_prior | tune | 0.4797 | 0.1576 | 0.8043 | 0.0132 | -0.0585 | 0.9923 |
| ablation_no_generator_sigmoid | tune | 0.4651 | 0.1519 | 0.8394 | 0.0247 | -0.0831 | 1.0389 |

Sigmoid calibration did not improve tune log loss relative to the raw scores; this is reported, not repaired.

## Fixed coefficients (tune residual variance, frozen before test)

* λ_global = 1.0, λ_pair = 1.0 (grid 0–1 by 0.25, ties → smaller).

| Target | λ | Tune residual variance | Selected |
|---|---:|---:|---|
| global | 0.0 | 0.074435 | False |
| global | 0.25 | 0.056397 | False |
| global | 0.5 | 0.043534 | False |
| global | 0.75 | 0.035847 | False |
| global | 1.0 | 0.033335 | True |
| pair | 0.0 | 0.314100 | False |
| pair | 0.25 | 0.297483 | False |
| pair | 0.5 | 0.284536 | False |
| pair | 0.75 | 0.275259 | False |
| pair | 1.0 | 0.269652 | True |

Generator-ID ablation (same hyperparameters, no generator features): tune log loss 0.4651; λ_global 1.0, λ_pair 0.75.

## Official-test evaluation (after the committed lock)

| Model | Log loss [95% source bootstrap] | Brier | AP | Prevalence | ECE | Cal. slope |
|---|---|---:|---:|---:|---:|---:|

Task and generator slices: `reports/tables/test_classifier_metrics.csv`.

## Limitations

* Historical generators and a single benchmark; annotations define the reference and annotation uncertainty is not modelled.
* Public benchmark text may appear in pretrained resources; no claim of an unseen benchmark.
* Fitted vocabularies can expose passage text and are not published.
