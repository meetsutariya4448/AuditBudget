# AuditBudget

Source repository: [AuditBudget](https://github.com/meetsutariya4448/AuditBudget). See [GitHub publication scope](docs/github_publication.md) for included assets and reproduction boundaries.

**Human-Anchored AI Evaluation Under Limited Review Budgets** — a reproducible finite-population statistics study.

> Benchmark replay using previously released reference annotations; no live human review or production monitoring.

AuditBudget asks whether imperfect, *fixed* grounding-violation predictions combined with probability-sampled reference
labels measure an AI-evaluation rate more precisely than reviewing a random sample alone — and whether the reported
intervals stay trustworthy at small review budgets. It uses the public RAGTruth benchmark (ACL 2024) and its existing
human span annotations. It is not a chatbot, RAG application, annotation service or production governance tool.

## Result in one table (official test: 450 sources × 6 generators = 2,700 responses; θ = 0.3493)

| Simple random review of | Human-only RMSE | Prediction-assisted RMSE | Assisted 95%-interval coverage | Registered claim |
|---|---:|---:|---|---|
| 64 sources (384 labels) | 0.0314 | 0.0194 | 93.8% (Wilson low 92.7%) | **No** — fails the 0.93 coverage rule |
| 128 sources (768 labels) | 0.0209 | 0.0125 | 94.8% (Wilson low 93.8%) | **Yes** |

* Task-stratified human-only sampling already reaches RMSE 0.0195 at 64 sources; within strata, assistance adds a
  smaller gain (MSE ratio 0.902, 95% 0.865–0.941).
* Surrogate (TF-IDF + L2 logistic, sigmoid-calibrated on separate sources): test log loss 0.421 vs 0.463 for a
  task × generator prior. An inverted score inflates MSE 2.805×; a constant score cancels exactly.
* Optional HHEM-2.1-Open challenger ran locally from pinned revisions; it was weaker (0.491 log loss) and stays secondary.

Decision memo: [`decision_memo.md`](decision_memo.md) · Technical report: [`reports/technical_report.md`](reports/technical_report.md) ·
Failure analysis: [`reports/failure_analysis.md`](reports/failure_analysis.md) · Limitations: [`reports/limitations.md`](reports/limitations.md) ·
Claim ledger: [`evidence/claim_ledger.json`](evidence/claim_ledger.json) · Deliverables and gate status: [`DELIVERABLES.md`](DELIVERABLES.md).

## Reproduce

Requirements: macOS/Linux, Python 3.12, [uv](https://docs.astral.sh/uv/). CPU only; no paid services.

```bash
uv sync --frozen                                  # pinned environment from uv.lock
.venv/bin/python scripts/acquire.py               # download/verify the two SHA-256-pinned RAGTruth files
.venv/bin/python scripts/validate.py              # A1: schema, grain, labels, SQL reconciliation, content audit
.venv/bin/python scripts/split.py                 # A2: content-aware partitions and feature view
.venv/bin/python scripts/develop.py               # A3-A4: 12-configuration grid, calibration, lambda selection
.venv/bin/python scripts/validate_estimators.py   # A5: exhaustive + Monte Carlo estimator validation (synthetic)
.venv/bin/python scripts/dry_run_replay.py        # pre-lock software dry run (development labels only)
# optional A6 challenger (separate env): uv venv .venv-hhem && uv pip install -r requirements/hhem.lock.txt, then
#   scripts/hhem_challenger.py preflight | score tune,calibration ; scripts/challenger_develop.py
.venv/bin/python scripts/freeze.py && git add -A && git commit -m lock   # lock BEFORE any test label is read
.venv/bin/python scripts/evaluate.py              # A7: frozen classifier evaluation (requires the committed lock)
.venv/bin/python scripts/replay_test.py           # A7-A8: 2,000-repetition replay and registered tables
.venv/bin/python scripts/make_figures.py && .venv/bin/python scripts/write_reports.py
.venv/bin/python scripts/build_notebooks.py && .venv/bin/python scripts/run_notebooks.py
.venv/bin/python -m pytest
.venv/bin/python scripts/reproduce.py             # fresh-copy, fresh-environment rebuild and comparison
```

Raw passages, row-level references, fitted vocabularies and row-level predictions are Git-ignored and never published.

## Layout

`configs/` protocol, grid, feature contract, frozen choices · `sql/` DuckDB contract queries 01–09 · `src/auditbudget/`
data, labels, content, splits, features, models, calibration, sampling, review gateway, estimators, replay, evaluation ·
`scripts/` pipeline stages · `tests/` · `manifests/` data/split/challenger/lock · `reports/` tables, figures, report, cards ·
`notebooks/` two executed notebooks · `evidence/` run, test, reproduction and claim evidence · `docs/` plan, policies, guides.

## Data attribution and licence

RAGTruth: Niu et al., *RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models*,
ACL 2024; MIT licence, Copyright (c) 2023 Particle Media. Source passages are third-party content and are not redistributed.
A licence for this project's own code has not been chosen yet (publication is a separate decision).
