# Label access policy

1. **Feature view** (`data/derived/features/input_view.parquet`) contains only allowlisted columns from
   `configs/feature_contract.json`. It never contains labels, spans, quality, split membership or temperature.
2. **Reference store** (`data/reference/response_targets.parquet`) holds primary/non-implicit labels, span counts and
   quality for every response. It is Git-ignored and read only through `auditbudget.reference`.
3. **Development access**: `reference.load_development_labels(source_ids)` refuses any official-test source ID.
   Development stages (`scripts/develop.py`, calibration, coefficient selection) have no other path to labels.
4. **Test access**: `reference.load_test_reference()` succeeds only when `manifests/lock_manifest.json` exists, is
   committed in Git with a clean working tree for locked paths, and every locked artifact hash still matches.
5. **Replay**: the evaluator owns full test truth; estimators receive `RevealedSample` objects created by
   `review.ReviewGateway` for exactly the sampled source IDs plus fixed full-population predictions. Requests for
   unrevealed IDs raise `UnrevealedAccessError`; estimators reject raw arrays, DataFrames and gateway objects.

These are programmatic accident-prevention boundaries, not cryptographic secrecy: the public benchmark labels can be
opened manually, and earlier aggregate inspection is disclosed in `docs/analysis_plan.md`.
