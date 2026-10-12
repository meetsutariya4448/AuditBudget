# Decision memo — AuditBudget

**Benchmark replay using previously released reference annotations; no live human review or production monitoring.**

**Question.** An evaluation lead must estimate how often 2,700 historical generated answers (450 RAGTruth test sources ×
6 generators) contain an annotated grounding violation, but can review only some sources. Does adding a fixed,
calibrated classifier score to a random review sample estimate that rate more precisely than reviewing a random sample
alone — with intervals that still cover?

## Answer at the two registered budgets (simple random sampling of sources)

| Budget | Human-only RMSE | Assisted RMSE | 97.5% MC interval, MSE difference | Assisted 95%-interval coverage (Wilson) | Registered claim |
|---|---:|---:|---|---|---|
| 64 groups (384 labels) | 0.0314 | 0.0194 | 5.41×10⁻⁴ to 6.72×10⁻⁴ | 93.8% (92.7%–94.8%) | **No** — coverage rule fails |
| 128 groups (768 labels) | 0.0209 | 0.0125 | 2.54×10⁻⁴ to 3.09×10⁻⁴ | 94.8% (93.8%–95.7%) | **Yes** |

* At **128 groups** the claim rule passes: assistance lowered RMSE from 0.0209 to 0.0125 on the same
  sampled sources, the 97.5% comparison interval is above zero and coverage was 94.8%.
* At **64 groups** assistance also lowered error (RMSE 0.0314 → 0.0194; comparison interval above zero), but the
  assisted interval covered 93.8% of the time with a Wilson lower bound of 92.7% — below the
  pre-registered 0.93 floor — so **no precision-improvement claim is made at 64**. Narrower intervals with inadequate
  measured coverage are not a success. (Human-only coverage at 64 was 94.6%.)
* The two budgets are not independent confirmations: with fixed scores the exact SRS variance ratio is
  0.366 at every budget.

## Why, and what would change the decision

1. **Most of the gain reflects task-level prevalence differences.** Stratifying the human-only sample by task gives
   RMSE 0.0195 at 64 groups — about the same as SRS with assistance (0.0194). Within
   strata, assistance reduced MSE only to 0.902× human-only (95% bootstrap 0.865–0.941).
   A team that can stratify by task captures most of the benefit without a classifier.
2. **Score quality matters only through residual variance.** Raw, sigmoid and isotonic scores give nearly identical
   precision (MSE ratios 0.383, 0.384, 0.387 at 64, SRS). A constant score reproduces human-only
   exactly (1.000); an inverted score inflates MSE 2.805× — the estimate stays unbiased but becomes far noisier.
3. **The paired generator contrast gains little** (MSE ratio 0.887): the paired difference is dominated by
   response-level disagreement the scores do not predict.
4. **Decision would change** if coverage were remeasured on another corpus, if review costs differed by task, or if the
   score had to transfer to new generators — none of which this replay tests.

## Disclosures

Labels were previously released and their aggregate counts had been inspected during planning (disclosed; no blindness
claimed). No human review was hired; label counts are not annotation hours or dollars. The generators are historical.
Every number above is linked in `evidence/claim_ledger.json` (results commit `007fd61`).
