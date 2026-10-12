# Deviations log

Every departure from the A0 protocol (`configs/protocol.json`) or the blueprint is recorded here with timing relative to
the lock (pre-lock design revision vs post-lock bug fix) and the outputs it affects.

| ID | Date | Stage | Timing | Description | Affected outputs |
|---|---|---|---|---|---|
| DV01 | 2026-10-12 | A3 | Pre-fit clarification | `feature_contract.json` said the QA question is appended to the source TF-IDF document; the serialized QA context already contains the question, so it is not appended twice. Changed before any vocabulary or model fitting. | none (no fitted artifact existed) |
| — | — | — | — | No other deviations at this point. Pre-registered interpretation decisions D01–D12 are in `docs/analysis_plan.md` and are part of the protocol, not deviations. | — |
