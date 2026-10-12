# A6 optional challenger gate — HHEM-2.1-Open

**Decision: attempted; preflight gate PASSED; challenger retained as a secondary comparison only.**

## Provenance (resolved before loading)

* Model: `vectara/hallucination_evaluation_model` revision `de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8`; weights SHA-256 `634de18a38cf1e991c1acd0f7a9e0d30f7ea187fba42bb4798f862d3edd31e72` (equals the LFS object ID).
* Custom code `modeling_hhem_v2.py` (SHA-256 `f1fcfd46e85eef7b941efdcc854ad33e914d328126e28206ca965154e64da262`) and `configuration_hhem_v2.py` inspected; it builds
  `T5ForTokenClassification` from `google/flan-t5-base`, loads that foundation's config/tokenizer from a mutable reference, formats a fixed
  premise/hypothesis prompt and returns softmax(first-position logits)[1] = P(consistent). It was **reimplemented locally** against the pinned
  foundation revision `7bcac572ce56db69c1ea7c8af255c5d7c9672fc2` (config and tokenizer hashed); `trust_remote_code` was not used.
* Licences: Apache-2.0 (HHEM card and flan-t5-base card at the pinned revisions). Weights are cached locally (Git-ignored) and never bundled.
* Benchmark overlap: the HHEM card reports RAGTruth Summary/QA evaluation results; its training data provenance is not established here,
  so no unseen-benchmark or independent-generalization claim is made.

## Interface, direction and context handling

* Premise = the serialized supplied context (QA: question + passages JSON; Data2txt: business JSON; Summary: passage); hypothesis = response.
* Support direction verified on synthetic pairs: 'The capital of France is Paris.' given 'The capital of France is Berlin.' -> 0.011 (unsupported); 'I am in United States.' given 'I am in California' -> 0.647 (supported); 'I am in California.' given 'I am in United States' -> 0.129 (unsupported); 'The museum opened in 1998.' given 'The museum opened in 1998 and has three floors.' -> 0.813 (supported); 'The museum opened in 2004.' given 'The museum opened in 1998 and has three floors.' -> 0.006 (unsupported).
* Violation score = 1 − support. Token cap 4096 (combined prompt), head/tail premise truncation keeping the whole response; observed max 2880 tokens over all 17,790 pairs, 0 at the cap, so no truncation occurred.

## Preflight (50 development responses, CPU, float32, batch 1, 8 threads)

* Task allocation {'Data2txt': 17, 'QA': 17, 'Summary': 16}, balanced generator rotation, including the four longest contexts per task.
* Cold start 5.24 s; warm per-response mean 0.295 s (p90 0.640 s, max 1.165 s).
* Additional resident memory 3.139 GiB (limit 8); projected all-17,790 scoring 1.126 h (limit 6), from a quadratic token-time model with a p90 residual multiplier of 1.05.
* Repeatability max |Δ| = 0.0; support range [0.030775036662817, 0.9916597008705139].

## Development use (no official-test labels)

* Scored tune + calibration responses (5286 rows). Sigmoid map fitted on calibration sources only (a = 0.8441, b = 0.6766); λ_global = 1.0, λ_pair = 0.5 chosen on tune.
* Tune log loss: HHEM sigmoid 0.4964 vs primary surrogate 0.4358; AP 0.7792 vs 0.8621.
* Official-test HHEM scores are computed only after the committed lock and reported as a secondary comparison.

Transformers, PyTorch and safetensors were executed for this optional challenger only, in the separate `.venv-hhem` environment.
