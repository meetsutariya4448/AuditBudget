# Rights and release register

| Asset | Rights basis | Local use | Public/release default |
|---|---|---|---|
| RAGTruth `response.jsonl`, `source_info.jsonl` | Repository MIT license (Copyright (c) 2023 Particle Media), notice kept in `data/raw/RAGTruth_LICENSE.txt` | Analysis inputs, Git-ignored | Not redistributed; reacquisition instructions and SHA-256 pins only |
| Source passages (news, websites, Yelp business details/reviews) | Third-party content; repository license does not settle all passage redistribution rights | Features only | Never in reports, site payloads, notebooks or archive |
| Row-level annotations, quality flags, response IDs/source IDs | Derived from the benchmark | Private reference store `data/reference/` (Git-ignored) | Aggregates only; no source IDs in public assets |
| Fitted TF-IDF vocabularies, models, calibration maps | Derived from passages (vocabularies can expose text) | `artifacts/` (Git-ignored); hashed in the lock manifest | Not published |
| Row-level predictions | Derived | `artifacts/predictions/` (Git-ignored) | Not published |
| Aggregate tables, figures, reports, synthetic examples | Original work | Committed | Eligible for local release archive after privacy scan |
| Optional HHEM-2.1-Open weights | Apache-2.0 (to be verified at the pinned revision) | Local cache only if A6 is attempted | Never bundled |

Attribution: Niu et al., *RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language
Models*, ACL 2024. Public licence choice for this project's code and any publication destination are separate decisions
that have not been made.
