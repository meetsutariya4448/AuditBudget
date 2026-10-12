# Implementation status

| Date | Milestone | State | Evidence |
|---|---|---|---|
| 2026-10-12 | A0 protocol freeze | PASS — committed `742427e` before any data processing or fitting | configs/protocol.json, docs/analysis_plan.md |
| 2026-10-12 | A1 dataset verification | PASS — SHA-256 pins, Git blob IDs at upstream data commit `1d52a81c` and current main; 30/30 contract checks; content audit (1 exact pair, 0 additional near-duplicates at J>=0.90) | manifests/data_manifest.json, evidence/a1_validation.json, reports/data_quality.md |
| 2026-10-12 | A2 splits and leakage protection | PASS — fit 1,634 / tune 504 / calibration 377 / purged 0 / test 450 sources; 14/14 separation/allowlist checks; P95/EXACT policies give identical partitions | manifests/split_manifest.json, reports/tables/split_counts.csv, evidence/a2_split_checks.json |
| 2026-10-12 | Phase 1 tests | PASS — 28 tests (data, labels, splits, features/access) | tests/ |
