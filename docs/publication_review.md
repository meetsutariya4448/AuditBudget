# Publication review (local release only)

| Item | State | Decision needed |
|---|---|---|
| Code licence for AuditBudget | Not chosen | Choose before any public repository |
| RAGTruth passages and row-level annotations | Excluded from Git, archive and site | Keep excluded; reacquire with scripts/acquire.py |
| Fitted models, vocabularies, predictions | Excluded (Git-ignored) | Keep private (vocabularies can expose passage text) |
| HHEM weights | Local cache only, never bundled | None |
| Aggregate tables, figures, reports, notebooks | Tracked; privacy audit PASS | Review wording before publishing |
| Public destination / GitHub remote | None created | User decision |
| Resume | Candidate bullets only (docs/resume_bullet_candidates.md) | User decision |

## Publication update — 2026-10-20

The owner authorized the AuditBudget GitHub repository. LICENSE now supplies the MIT code notice already declared in pyproject.toml. Raw passages and learned/row-level artifacts remain excluded. See github_publication.md for the current publication scope; the preceding table is the original local-handoff state.
