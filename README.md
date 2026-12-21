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

## Verify a public checkout

Requirements: macOS/Linux, Python 3.12, [uv](https://docs.astral.sh/uv/). CPU only.

```bash
uv sync --frozen
.venv/bin/python -m pytest -ra
```

This checks the synthetic examples and published report tables. Pytest lists the
cases that require local data as skips. The checks do not download benchmark
inputs or rerun the study's model selection and replay.

## Reproduce the full study

Use a separate checkout for a rebuild. The pipeline regenerates manifests,
models, and reports, and official-test evaluation requires a committed lock
for that run. The published [analysis plan](docs/analysis_plan.md) and
[label access policy](docs/label_access_policy.md) describe that boundary.

Start with `uv sync --frozen` and `scripts/acquire.py` to fetch the pinned RAGTruth
inputs. The study ran `validate.py`, `split.py`, `develop.py`, `validate_estimators.py`,
and `dry_run_replay.py` before freezing the evaluation. See the
[challenger gate](docs/challenger_gate.md) for the separate HHEM environment.
Run `scripts/freeze.py` and review the rebuilt lock and its tracked inputs before
committing them in the rebuild checkout. Then `scripts/evaluate.py` and
`scripts/replay_test.py` can use the official test labels. Rebuild the reports with
`scripts/make_figures.py` and `scripts/write_reports.py`, and the notebooks with
`scripts/build_notebooks.py` and `scripts/run_notebooks.py`.

The [full reproduction script](scripts/reproduce.py) compares a rebuild with
an already completed local run. It expects the pinned raw inputs, local HHEM
scores and model cache, and original outputs for comparison. If you pass a
destination, choose a fresh directory because the script replaces it if it
already exists. See the [publication scope](docs/github_publication.md) for
what is available from GitHub.

## Layout

`configs/` protocol, grid, feature contract, frozen choices · `sql/` DuckDB contract queries 01–09 · `src/auditbudget/`
data, labels, content, splits, features, models, calibration, sampling, review gateway, estimators, replay, evaluation ·
`scripts/` pipeline stages · `tests/` · `manifests/` data/split/challenger/lock · `reports/` tables, figures, report, cards ·
`notebooks/` two executed notebooks · `evidence/` run, test, reproduction and claim evidence · `docs/` plan, policies, guides.

## Data attribution and licence

RAGTruth: Niu et al., *RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models*,
ACL 2024; MIT licence, Copyright (c) 2023 Particle Media. Source passages are third-party content and are not redistributed.
The project code is covered by the repository's [MIT licence](LICENSE).
