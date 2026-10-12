# Deviations log

Every departure from the A0 protocol (`configs/protocol.json`) or the blueprint is recorded here with timing relative to
the lock (pre-lock design revision vs post-lock bug fix) and the outputs it affects.

| ID | Date | Stage | Timing | Description | Affected outputs |
|---|---|---|---|---|---|
| DV01 | 2026-10-12 | A3 | Pre-fit clarification | `feature_contract.json` said the QA question is appended to the source TF-IDF document; the serialized QA context already contains the question, so it is not appended twice. Changed before any vocabulary or model fitting. | none (no fitted artifact existed) |
| DV02 | 2026-10-12 | A6 | Pre-lock, provenance only | `manifests/challenger_manifest.json` records the SHA-256 of `requirements/hhem.lock.txt` before a comment-only edit removed a local interpreter path from the file header. The pinned packages are unchanged; both files were then locked as they stood. The manifest's `requirements_lock_sha256` therefore refers to the pre-edit bytes. | none (no package or score changed) |
| DV03 | 2026-10-12 | A10 | Post-lock, outside locked files | Reporting/reproduction code and tests added or adjusted after the lock (figure layout, report generator, claim-ledger test relaxed from table-hash equality to value equality, runtime claims exempted from cross-run equality). No locked file changed (verified with `git diff` against the lock commit and `reference.verify_lock`); no estimate, coefficient, score or registered table changed. | figures/report wording only |
| DV04 | 2026-10-12 | A10 | Reproduction note | Fitted TF-IDF model pickles are not byte-identical across Python processes (scikit-learn stores `stop_words_` as a set whose pickle order follows string-hash randomisation). Reproduction therefore compares fitted parameters by fingerprint (coefficients, intercepts, sorted vocabulary); all matched, and every downstream table was byte-identical. | none |
| DV05 | 2026-10-12 | A10 | Post-release rendering fix (v1.0.1) | Figure SVGs referenced the font 'DejaVu Sans' as text, which browsers without that font render in a serif fallback. `make_figures.py` now embeds glyphs as paths. Figure source tables and every number are unchanged (byte-identical CSVs); released as local tag v1.0.1. | reports/figures/*.svg, *.png |

Pre-registered interpretation decisions D01–D12 are in `docs/analysis_plan.md` and are part of the protocol, not deviations.
