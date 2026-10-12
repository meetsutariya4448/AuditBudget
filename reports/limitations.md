# Limitations and interpretation boundaries

AuditBudget is a **benchmark replay using previously released RAGTruth reference annotations; no live human review or
production monitoring** took place. Every limitation below applies to every number in the reports, figures, notebooks
and the portfolio presentation.

## What the reference labels are

* The primary label is *any annotated grounding-violation span*, including `implicit_true` content (true in the world but
  absent from the supplied context). It is **not** a factual-falsehood label, not a task-success label and not a refusal
  or truncation detector; those quality categories are kept separate.
* An absent span is a benchmark negative, not proof of truth. Annotator disagreement and rubric error are **not**
  covered by any interval here: the sampling intervals treat the published annotations as the fixed truth.

## What the sampling intervals cover

* Uncertainty from drawing a probability sample of sources from this fixed population of 450 sources (2,700
  responses), conditional on frozen predictions and coefficients. Not model-training variability, not annotation error,
  not transfer to other corpora, tasks, generators or time periods.
* The primary intervals are approximate Student-t intervals. Their coverage was **measured** in replay, not proved.
  The Serfling interval is a conservative distribution-free diagnostic for SRS designs only, and is much wider.
* Monte Carlo comparison intervals (97.5%) describe replay randomness for this benchmark; 2,000 repetitions are not
  2,000 independent deployments.

## What the predictions are

* Fixed auxiliary scores from a TF-IDF logistic model trained on official-train sources only, calibrated on separate
  calibration sources. Scores are never treated as labels; the estimator remains design-unbiased for any fixed score.
* The six generators are historical (2023-era) models; nothing here ranks current models.
* The optional HHEM challenger's own card reports RAGTruth evaluation, so it is not an independent unseen-benchmark
  comparison; it is a secondary auxiliary score only.

## What cannot be claimed

* No annotation hours, dollars, productivity or "savings": label counts in a replay are not labour measurements.
* No production impact, no new human judgments, no universal factuality rate, no current-model superiority.
* Prior aggregate inspection of the public labels (including official-test counts) during planning is disclosed;
  the lock prevents new outcome-driven choices but does not create blindness.

## Operational assumptions that would need checking in a real workflow

* Known inclusion probabilities and complete review of every sampled source (no nonresponse).
* The good-only weighted sensitivity assumes full-frame eligibility weights are known, which a real review queue would
  usually not know in advance.
* A real deployment would need its own sampling frame, adjudication protocol, cost model and fresh calibration/coverage
  checks; this study does not establish production validity.
