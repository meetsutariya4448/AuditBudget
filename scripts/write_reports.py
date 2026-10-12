"""Render the technical report, decision memo, sampling card, failure analysis, interview guide and resume-bullet
candidates from the claim ledger (every number comes from a registered table row) and write evidence/claim_ledger.json."""
from __future__ import annotations

import datetime as dt
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from auditbudget.claims import all_claims  # noqa: E402
from auditbudget.utils import EVIDENCE, REPORTS, ROOT, read_json, write_json  # noqa: E402

BANNER = "**Benchmark replay using previously released reference annotations; no live human review or production monitoring.**"


def results_commit() -> str:
    return subprocess.run(["git", "log", "-n", "1", "--format=%h", "--", "reports/tables/replay_summary.csv"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main() -> int:
    claims = all_claims()
    C = {k: v["display"] for k, v in claims.items()}
    commit = results_commit()
    lock = read_json(ROOT / "manifests" / "lock_manifest.json")
    sel = read_json(ROOT / "configs" / "selected_method.json")
    ch = read_json(ROOT / "configs" / "challenger_method.json")
    write_json(EVIDENCE / "claim_ledger.json", {"generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                               "results_commit": commit, "lock_commit_note": "lock manifest committed before any official-test label read",
                                               "lock_created_utc": lock["created_utc"], "claims": claims})

    # ------------------------------------------------------------------ decision memo
    memo = f"""# Decision memo — AuditBudget

{BANNER}

**Question.** An evaluation lead must estimate how often 2,700 historical generated answers (450 RAGTruth test sources ×
6 generators) contain an annotated grounding violation, but can review only some sources. Does adding a fixed,
calibrated classifier score to a random review sample estimate that rate more precisely than reviewing a random sample
alone — with intervals that still cover?

## Answer at the two registered budgets (simple random sampling of sources)

| Budget | Human-only RMSE | Assisted RMSE | 97.5% MC interval, MSE difference | Assisted 95%-interval coverage (Wilson) | Registered claim |
|---|---:|---:|---|---|---|
| 64 groups (384 labels) | {C['rmse_h_64']} | {C['rmse_s_64']} | {C['d_lo_64']} to {C['d_hi_64']} | {C['cov_s_64']} ({C['cov_s_lo_64']}–{C['cov_s_hi_64']}) | **No** — coverage rule fails |
| 128 groups (768 labels) | {C['rmse_h_128']} | {C['rmse_s_128']} | {C['d_lo_128']} to {C['d_hi_128']} | {C['cov_s_128']} ({C['cov_s_lo_128']}–{C['cov_s_hi_128']}) | **Yes** |

* At **128 groups** the claim rule passes: assistance lowered RMSE from {C['rmse_h_128']} to {C['rmse_s_128']} on the same
  sampled sources, the 97.5% comparison interval is above zero and coverage was {C['cov_s_128']}.
* At **64 groups** assistance also lowered error (RMSE {C['rmse_h_64']} → {C['rmse_s_64']}; comparison interval above zero), but the
  assisted interval covered {C['cov_s_64']} of the time with a Wilson lower bound of {C['cov_s_lo_64']} — below the
  pre-registered 0.93 floor — so **no precision-improvement claim is made at 64**. Narrower intervals with inadequate
  measured coverage are not a success. (Human-only coverage at 64 was {C['cov_h_64']}.)
* The two budgets are not independent confirmations: with fixed scores the exact SRS variance ratio is
  {C['exact_ratio_srs']} at every budget.

## Why, and what would change the decision

1. **Most of the gain reflects task-level prevalence differences.** Stratifying the human-only sample by task gives
   RMSE {C['rmse_h_STRAT_64']} at 64 groups — about the same as SRS with assistance ({C['rmse_s_SRS_64']}). Within
   strata, assistance reduced MSE only to {C['rr_strat']}× human-only (95% bootstrap {C['rr_strat_lo']}–{C['rr_strat_hi']}).
   A team that can stratify by task captures most of the benefit without a classifier.
2. **Score quality matters only through residual variance.** Raw, sigmoid and isotonic scores give nearly identical
   precision (MSE ratios {C['rr_raw']}, {C['rr_srs']}, {C['rr_iso']} at 64, SRS). A constant score reproduces human-only
   exactly ({C['rr_const']}); an inverted score inflates MSE {C['rr_inv']}× — the estimate stays unbiased but becomes far noisier.
3. **The paired generator contrast gains little** (MSE ratio {C['rr_pair']}): the paired difference is dominated by
   response-level disagreement the scores do not predict.
4. **Decision would change** if coverage were remeasured on another corpus, if review costs differed by task, or if the
   score had to transfer to new generators — none of which this replay tests.

## Disclosures

Labels were previously released and their aggregate counts had been inspected during planning (disclosed; no blindness
claimed). No human review was hired; label counts are not annotation hours or dollars. The generators are historical.
Every number above is linked in `evidence/claim_ledger.json` (results commit `{commit}`).
"""
    (ROOT / "decision_memo.md").write_text(memo)
    (REPORTS / "decision_memo.md").write_text(memo)

    # ------------------------------------------------------------------ sampling card
    card = f"""# Sampling card — AuditBudget review-budget estimators

{BANNER}

| Item | Specification |
|---|---|
| Frame | {C['test_sources']} official-test sources; every source has exactly 6 responses ({C['test_responses']} responses) |
| Sampling unit / observation unit | Source / annotated response (one review reveals 6 labels) |
| Designs | SRS without replacement (π = n/N); task-stratified SRS, N_h = 150, allocations 16→(6,5,5), 32→(11,11,10), 64→(22,21,21), 128→(43,43,42), 256→(86,85,85) |
| Targets | θ = {C['theta']} (share of responses with any annotated span); Δ = {C['delta_pair']} (gpt-4-0613 minus llama-2-7b-chat); non-implicit and good-only weighted sensitivities |
| Fixed auxiliary scores | Calibrated logistic surrogate frozen in the lock; λ_global = {C['lambda_global']}, λ_pair = {C['lambda_pair']} chosen on development tune data |
| Estimator | θ̂ = λ·mean_U(F) + mean_S(Y − λF); V̂ = (1 − n/N) s²_R / n (divisor n − 1); stratified: Σ W_h[…], Σ W_h²(1 − n_h/N_h)s²_h/n_h |
| Interval | Approximate t, nominal 95% (SRS df n − 1; stratified Satterthwaite); domain intersection recorded, point estimates never clipped |
| Conservative diagnostic | Serfling bound, SRS only: width {C['serf_w_s_64']} (assisted) vs {C['serf_w_h_64']} (human-only) at 64 groups; coverage {C['serf_c_s_64']} |
| Access boundary | Estimators receive only gateway-issued samples of the sampled sources; unrevealed requests raise errors |

## Validity evidence

* Exhaustive enumeration on small synthetic populations: unbiasedness, exact variance and unbiased variance estimation to
  1e-12 for SRS, stratified, paired and unequal-eligibility designs (`evidence/formula_checks.json`: {C['pt_formula']}).
* On the benchmark replay (R = {C['R']} per budget/design), empirical estimator variance agreed with the exact design
  variance and every bias was within 2.5 Monte Carlo SE (`reports/tables/design_diagnostics.csv`); census rows are exact.

## Measured interval behaviour (nominal 95%)

| Design | Method | 16 | 32 | 64 | 128 | 256 |
|---|---|---:|---:|---:|---:|---:|
| SRS | Human-only | {C['cov_h_SRS_16']} | {C['cov_h_SRS_32']} | {C['cov_h_SRS_64']} | {C['cov_h_SRS_128']} | {C['cov_h_SRS_256']} |
| SRS | Assisted | {C['cov_s_SRS_16']} | {C['cov_s_SRS_32']} | {C['cov_s_SRS_64']} | {C['cov_s_SRS_128']} | {C['cov_s_SRS_256']} |
| Stratified | Human-only | {C['cov_h_STRAT_16']} | {C['cov_h_STRAT_32']} | {C['cov_h_STRAT_64']} | {C['cov_h_STRAT_128']} | {C['cov_h_STRAT_256']} |
| Stratified | Assisted | {C['cov_s_STRAT_16']} | {C['cov_s_STRAT_32']} | {C['cov_s_STRAT_64']} | {C['cov_s_STRAT_128']} | {C['cov_s_STRAT_256']} |

The only primary-design failure of the 0.93 adequacy rule is assisted SRS at 64 groups; its neighbours pass. With
R = 2,000 the coverage Monte Carlo SE is about 0.5 points, so the failure sits close to the boundary and is reported as
measured, not explained away. No zero-variance or empty-domain intervals occurred for the primary global target.

## Known limits

Coverage is measured for this fixed population only. Intervals ignore annotation error. The weighted good-only target
assumes full-frame eligibility weights are known. Adaptive or convenience review would need a different derivation.
"""
    (REPORTS / "sampling_card.md").write_text(card)

    # ------------------------------------------------------------------ failure analysis
    fa = f"""# Failure analysis and sensitivities (A8)

{BANNER} All rows are secondary/exploratory except the two registered primary comparisons.

## 1 · Interval approximation failure (primary design)

Assisted SRS intervals at 64 groups covered {C['cov_s_64']} (Wilson {C['cov_s_lo_64']}–{C['cov_s_hi_64']}), failing the
pre-registered adequacy rule; the same method passed at 32 ({C['cov_s_SRS_32']}) and 128 ({C['cov_s_SRS_128']}). The
precision gain at 64 is real (comparison interval {C['d_lo_64']} to {C['d_hi_64']}) but is **not claimed**. The
conservative Serfling diagnostic always covered ({C['serf_c_s_64']}) but at {C['serf_w_s_64']} width it is too wide to be useful,
and its residual bound (b − a = 2 for λ = 1) makes it *wider* for the assisted estimator than for human-only ({C['serf_w_h_64']}).

## 2 · Weak and adversarial scores

| Control (64 groups, SRS) | MSE ÷ human-only (95% paired bootstrap) | Interpretation |
|---|---|---|
| Constant score, λ = 1 | {C['rr_const']} ({C['rr_const_lo']}–{C['rr_const_hi']}) | Correction cancels exactly (identity verified per repetition) |
| Inverted score 1 − F, λ = 1 | {C['rr_inv']} ({C['rr_inv_lo']}–{C['rr_inv_hi']}) | Still unbiased; variance inflated — fixed λ = 1 with a bad score is harmful |
| Inverted score, stratified | {C['rr_inv_strat']} ({C['rr_inv_strat_lo']}–{C['rr_inv_strat_hi']}) | Stratification limits but does not remove the damage |

## 3 · Where the gain comes from

* Stratified human-only RMSE at 64 groups: {C['rmse_h_STRAT_64']} vs SRS assisted {C['rmse_s_SRS_64']}.
* Assistance within strata: MSE ratio {C['rr_strat']} ({C['rr_strat_lo']}–{C['rr_strat_hi']}).
* Without generator-ID features the within-stratum gain disappears: ratio {C['rr_abl_strat']} ({C['rr_abl_strat_lo']}–{C['rr_abl_strat_hi']}).
  Much of the surrogate's useful signal is historical generator prevalence, not passage-level grounding judgement.

## 4 · Semantic, quality and calibration sensitivities (64 groups, SRS)

| Sensitivity | MSE ÷ human-only of the same target |
|---|---|
| Non-implicit labels (fixed scores) | {C['rr_ni']} ({C['rr_ni_lo']}–{C['rr_ni_hi']}) |
| Good-quality weighted target (known weights assumed) | {C['rr_wg']} ({C['rr_wg_lo']}–{C['rr_wg_hi']}) |
| Raw (uncalibrated) scores | {C['rr_raw']} ({C['rr_raw_lo']}–{C['rr_raw_hi']}) |
| Isotonic calibration | {C['rr_iso']} ({C['rr_iso_lo']}–{C['rr_iso_hi']}) |
| HHEM challenger (secondary) | {C['rr_hhem']} ({C['rr_hhem_lo']}–{C['rr_hhem_hi']}); stratified {C['rr_hhem_strat']} |
| Paired target (A − B) | {C['rr_pair']} ({C['rr_pair_lo']}–{C['rr_pair_hi']}) |

Calibration choice barely changes precision even though sigmoid calibration slightly *worsened* test log loss
({C['ll_sel']} vs raw {C['ll_raw']}): probability calibration and residual variance are different objectives.

## 5 · Predictive failures

* The surrogate beats the task × generator prior on test log loss by {C['ll_diff_cell']} ({C['ll_diff_cell_lo']} to
  {C['ll_diff_cell_hi']}), a real but modest margin; the HHEM challenger ({C['ll_hhem']}) was worse than that prior ({C['ll_cell']}).
* Per-task and per-generator metrics, including NA flags, are in `reports/tables/test_classifier_metrics.csv`.

## 6 · Duplicate policy and invalid controls

* Exact-only, J ≥ 0.95 and J ≥ 0.90 content policies produce identical partitions; no development source was linked to
  test ({C['purged_sources']} purged), so the duplicate-policy sensitivity is a documented no-op.
* SYNTHETIC invalid controls: treating six labels as independent gives variance {C['iid_ratio_64']}× the true value and
  {C['iid_cov_64']} coverage; a convenience top-risk sample is biased by {C['conv_bias_64']}.
"""
    (REPORTS / "failure_analysis.md").write_text(fa)

    # ------------------------------------------------------------------ technical report
    tr = f"""# AuditBudget technical report

**Human-Anchored AI Evaluation Under Limited Review Budgets.** {BANNER}

Results commit `{commit}`; lock created {lock['created_utc']} (committed before any official-test label was read).
Every number is linked in `evidence/claim_ledger.json`.

## 1 · Motivation

An evaluation team often has an automatic score for every model output but can afford reference review for only a
sample. Prediction-powered and survey difference estimators promise more precise estimates by correcting the score
average with sampled residuals. Whether that holds — and whether the intervals stay honest at small budgets — is an
empirical question for a given score and population. This study answers it on a public benchmark with existing labels.

## 2 · Benchmark and rights

RAGTruth (Niu et al., ACL 2024; MIT licence; Copyright 2023 Particle Media), two files pinned by SHA-256 and matching
the Git blob IDs at upstream data commit `1d52a81c` and at current `main`. Passages are third-party content and are never
redistributed; only aggregates appear in outputs.

## 3 · Grounding semantics

Primary label: the response has **any annotated span**, including `implicit_true` content (true in the world but
unsupported by the supplied context). Non-implicit spans are a sensitivity. Quality categories (truncated, incorrect
refusal) stay in the population and are never labels or features.

## 4 · Research questions and estimands

θ = {C['theta']} — the share of the {C['test_responses']} official-test responses with any annotated span (equal six-response groups make
the source average equal the response average). Δ = {C['delta_pair']} — gpt-4-0613 minus llama-2-7b-chat on the same sources.

## 5 · Grouped prediction

Official train only, split by content-aware source components into fit {C['fit_sources']} / tune {C['tune_sources']} / calibration
{C['cal_sources']} sources (one exact duplicate pair kept atomic; no near-duplicates at Jaccard ≥ 0.90; none linked to test).
Twelve registered configurations (overall prior, task × generator prior, six sparse L2 logistic, four HGB) were fitted on
fit only and selected by tune log loss: logistic on response + source TF-IDF and engineered overlap features, C = 1
(tune log loss {C['tune_ll_sel']} vs HGB {C['tune_ll_hgb']} and cell prior {C['tune_ll_cell']}). Full development run: {C['dev_runtime']} s on CPU.

## 6 · Calibration

Sigmoid (Platt) map on the 377 calibration sources only, base model fingerprint unchanged. On test it slightly worsened
log loss relative to raw scores ({C['ll_sel']} vs {C['ll_raw']}); reported, not repaired.

## 7 · Estimator derivation (summary)

With fixed F and λ, each source is sampled with probability n/N, so E[mean_S(R)] = mean_U(R) and θ̂ = λ·mean_U(F) +
mean_S(R) is unbiased. Its variance is (1 − n/N)S²_R/n with S²_R = S²_Y + λ²S²_F − 2λS_YF; only a reduction of that residual
variance helps. Full derivation and stratified, paired and weighted forms: `docs/analysis_plan.md`, `reports/sampling_card.md`,
and the executed walkthrough `notebooks/02_difference_estimator_walkthrough.ipynb`.

## 8 · Sampling and replay

R = {C['R']} independent draws per noncensus budget (16/32/64/128/256 groups = 96–1,536 labels) and design (SRS,
task-stratified), PCG64/SeedSequence(20261012, (design, budget, repetition)); all estimators share each draw's sources;
census once. {C['replay_records']} estimator records in {C['replay_seconds']} s. Estimators received only gateway-issued samples.

## 9 · Classifier results (official test, after the lock)

| Model | Log loss | Brier | AP |
|---|---|---:|---:|
| Selected logistic, sigmoid (primary) | {C['ll_sel']} ({C['ll_sel_lo']}–{C['ll_sel_hi']}) | {C['brier_sel']} | {C['ap_sel']} |
| Selected logistic, raw | {C['ll_raw']} | | |
| No generator ID, sigmoid | {C['ll_abl']} | | |
| Task × generator prior | {C['ll_cell']} | | {C['ap_cell']} |
| HHEM-2.1-Open, sigmoid (secondary challenger) | {C['ll_hhem']} | | {C['ap_hhem']} |
| Overall prior | {C['ll_overall']} | | |

Prevalence {C['prev_test']}; primary ECE {C['ece_sel']}. Selected minus cell prior: {C['ll_diff_cell']} ({C['ll_diff_cell_lo']} to {C['ll_diff_cell_hi']}, 2,000 whole-source bootstrap draws).

## 10 · Precision and coverage

| Groups (labels) | SRS human RMSE | SRS assisted RMSE | Stratified human RMSE | Stratified assisted RMSE |
|---|---:|---:|---:|---:|
| 16 (96) | {C['rmse_h_SRS_16']} | {C['rmse_s_SRS_16']} | {C['rmse_h_STRAT_16']} | {C['rmse_s_STRAT_16']} |
| 32 (192) | {C['rmse_h_SRS_32']} | {C['rmse_s_SRS_32']} | {C['rmse_h_STRAT_32']} | {C['rmse_s_STRAT_32']} |
| 64 (384) | {C['rmse_h_SRS_64']} | {C['rmse_s_SRS_64']} | {C['rmse_h_STRAT_64']} | {C['rmse_s_STRAT_64']} |
| 128 (768) | {C['rmse_h_SRS_128']} | {C['rmse_s_SRS_128']} | {C['rmse_h_STRAT_128']} | {C['rmse_s_STRAT_128']} |
| 256 (1,536) | {C['rmse_h_SRS_256']} | {C['rmse_s_SRS_256']} | {C['rmse_h_STRAT_256']} | {C['rmse_s_STRAT_256']} |

Primary comparisons (SRS, 97.5% Monte Carlo intervals for mean e²_human − e²_assisted): 64 groups {C['d_64']}
({C['d_lo_64']} to {C['d_hi_64']}; exact design {C['d_exact_64']}), claim **{C['claim_64']}** because assisted coverage {C['cov_s_64']} has Wilson
lower bound {C['cov_s_lo_64']} < 0.93; 128 groups {C['d_128']} ({C['d_lo_128']} to {C['d_hi_128']}; exact {C['d_exact_128']}), claim **{C['claim_128']}**
(coverage {C['cov_s_128']}). Exact SRS variance ratio {C['exact_ratio_srs']} at every budget. Practical target (RMSE ≤ 0.03 with
adequate coverage) first met at {C['pt_srs_h']} groups human-only SRS, {C['pt_srs_s']} groups assisted SRS (which then fails the coverage rule
at 64), {C['pt_strat_h']} groups for stratified human-only.

## 11 · Sensitivities and failures

See `reports/failure_analysis.md` and figure 6: constant scores cancel ({C['rr_const']}), inverted scores inflate MSE {C['rr_inv']}×,
calibration variants are indistinguishable, the generator-ID ablation removes the within-stratum gain ({C['rr_abl_strat']}), and the
paired contrast gains little ({C['rr_pair']}). HHEM (secondary; λ_global {ch['lambda_global']:g}) gave MSE ratio {C['rr_hhem']}.

## 12 · Annotation and transport limitations

`reports/limitations.md`. Intervals treat annotations as truth; historical generators; one benchmark; no cost model.

## 13 · Practical implications

If review can be stratified by task, do that first — it captures most of the precision. A classifier score adds a
smaller, real within-stratum gain, but its value must be judged on residual variance and *measured* interval coverage
for the population at hand, and a poorly aligned score with λ fixed at 1 can make estimates much worse.

## 14 · Reproduction

`README.md` gives the commands. A fresh-copy, fresh-environment rebuild is recorded in `evidence/reproduction.json`.
Figures: `reports/figures/01_benchmark.svg` … `06_pair_and_failures.svg` with source tables `reports/tables/figure_*.csv`.
"""
    (REPORTS / "technical_report.md").write_text(tr)
    write_interview_guide(C)
    write_resume(C, commit)
    print(f"reports written from {len(claims)} ledger claims (results commit {commit})")
    return 0


def write_resume(C, commit):
    t = f"""# Resume bullet candidates (not applied to any resume)

Evidence-backed candidates for the user's own review. Every number is in `evidence/claim_ledger.json` (results commit
`{commit}`). Tools are listed only where they were executed in this project.

1. Built a leakage-safe annotated-grounding classifier for {C['test_responses']} RAGTruth test responses (TF-IDF + logistic regression,
   content-grouped splits, calibration on held-out sources), reaching {C['ll_sel']} test log loss vs {C['ll_cell']} for a task × generator
   prior (paired bootstrap difference {C['ll_diff_cell']}, 95% {C['ll_diff_cell_lo']} to {C['ll_diff_cell_hi']}).
2. Evaluated finite-population prediction-assisted estimation in a {C['R']}-repetition benchmark replay: at 128 reviewed sources (768 labels)
   RMSE fell from {C['rmse_h_128']} to {C['rmse_s_128']} versus human-only sampling with {C['cov_s_128']} interval coverage; at 64 sources the gain was
   withheld because coverage ({C['cov_s_64']}) failed a pre-registered 93% rule.
3. Showed that task stratification alone matched most of the gain (RMSE {C['rmse_h_STRAT_64']} vs {C['rmse_s_SRS_64']} at 64 sources) and that an inverted
   score inflated error {C['rr_inv']}×; validated SRS, stratified, paired and weighted estimators by exhaustive enumeration and automated tests
   (Python, NumPy, pandas, scikit-learn, DuckDB SQL, pytest).

Do not claim annotation savings, production use or new human review.
"""
    (ROOT / "docs" / "resume_bullet_candidates.md").write_text(t)


def write_interview_guide(C):
    Q = [
        ("What exactly is a grounding violation here?", f"Any annotated span in the response, including implicit_true content that is true in the world but unsupported by the supplied context. It is not factual falsehood, task failure or refusal. θ = {C['theta']} on the test population.", True),
        ("What do the quality flags mean and how did you use them?", "Truncated and incorrect_refusal are reference-side quality categories. They stay in the primary population, are never features, and define only the good-only weighted sensitivity.", False),
        ("Why aggregate multiple spans to one response label?", "The estimand is the share of responses with any violation, not span counts. Spans are pre-aggregated before the LEFT JOIN so responses are never multiplied; SQL 03 shows a naive join would add rows.", False),
        ("What is the target population?", f"Exactly {C['test_sources']} official-test sources × 6 historical generators = {C['test_responses']} responses, all quality categories. No universal or current-model rate.", False),
        ("Why can you average source means?", "Every source has six responses, so the mean of source means equals the response mean. With unequal eligible counts (good-only target) I used weights a_g = K_g/M, and the enumeration tests show the unweighted average of group means is a different target.", True),
        ("Sampling unit versus observation unit?", "Sources are sampled; six labels are observed per source. 64 groups = 384 labels. Variance uses n sources, never 6n labels.", False),
        ("Why not split individual responses into train/test?", "Six responses share one context; splitting responses leaks the context. Splits are by content components of sources.", False),
        ("What if two IDs share the same context?", f"I hashed canonical text and ran exact all-pair 5-shingle Jaccard; one exact duplicate pair (both train) is kept atomic; nothing linked to test, so {C['purged_sources']} sources were purged.", False),
        ("Does design inference need independent sources?", "No. Labels are fixed; randomness comes only from the probability sample. Dependence matters for prediction splits, not the design-based variance.", False),
        ("Which features are allowed?", "Context, question, response, task and generator ID. Labels, spans, quality, temperature, dataset tag and prompt are excluded by contract and tested (SQL 07 plus code-level rejection).", False),
        ("How did you prevent vocabulary leakage?", "TF-IDF, cosine vocabulary and scalers are fit on fit sources only; transform never extends the vocabulary; each builder records the hash of its fit-source IDs.", False),
        ("Why logistic regression rather than a transformer?", f"A strong, bounded, explainable baseline that runs on CPU in seconds (development run {C['dev_runtime']} s). The optional HHEM transformer was evaluated as a secondary challenger and was worse ({C['ll_hhem']} vs {C['ll_sel']} log loss).", False),
        ("Why does a task × generator prior matter?", f"Prevalence varies enormously by cell (1% to 92%). The prior is a strong baseline ({C['ll_cell']} log loss); the selected model beat it by {C['ll_diff_cell']}.", False),
        ("Why select on log loss?", "It is a proper scoring rule and penalises confident errors; accuracy depends on a threshold and prevalence. Brier and AP are reported alongside.", False),
        ("What does average precision measure?", f"Ranking quality across thresholds, compared with prevalence ({C['prev_test']}); not calibration and not an unbiased rate.", False),
        ("Why a dedicated calibration partition?", "The calibration map needs labels the base model never saw; 377 calibration sources, grouped 4-fold OOF diagnostics, then one final map.", False),
        ("How does sigmoid calibration work?", "A two-parameter logistic map of the raw logit fitted on calibration sources (Platt targets, matching scikit-learn's FrozenEstimator path, verified in tests); constant scores fall back to an intercept-only map.", False),
        ("When can isotonic calibration fail?", "Small support, step overfitting and shift. A support gate was frozen in advance (≥200 sources, ≥250 of each class); it passed and isotonic was a sensitivity only.", False),
        ("Does calibration guarantee variance reduction?", f"No. Precision depends on residual variance. Sigmoid calibration slightly worsened test log loss ({C['ll_sel']} vs raw {C['ll_raw']}) yet raw and sigmoid give the same precision (MSE ratios {C['rr_raw']} vs {C['rr_srs']}).", True),
        ("Derive the difference estimator's unbiasedness.", "With fixed F and λ, E[I_g] = n/N, so E[(1/n)Σ I_g R_g] = mean_U(R); adding the fixed λ·mean_U(F) recovers θ. No assumption about score quality is needed.", True),
        ("Derive its variance and FPC.", "Inclusion indicators sampled without replacement have covariance −(n/N)(1−n/N)/(N−1); summing gives (1−n/N)S²_R/n with N−1 and n−1 divisors. Tested by exhaustive enumeration and an independent inclusion-indicator derivation.", True),
        ("What happens at λ = 0 and λ = 1?", "λ = 0 is the human-only sample mean; λ = 1 is the basic difference estimator; a constant F cancels at any λ (verified exactly per repetition in the replay).", False),
        ("Why freeze λ outside the test?", f"A sample-chosen λ is a different estimator with extra dependence. λ_global = {C['lambda_global']} was chosen on tune residual variance and locked before any test label was read.", True),
        ("What is the variance-optimal coefficient?", "S_YF / S²_F; on tune it was ≈1.0, so the grid choice λ = 1 was near optimal. The test oracle is reported as a diagnostic only.", False),
        ("Why are exact SRS relative gains budget-invariant?", f"Both variances share (1−n/N)/n, so the ratio S²_R/S²_Y = {C['exact_ratio_srs']} at every budget; 64 and 128 are not independent confirmations.", False),
        ("Why is the t interval approximate?", f"Bounded, skewed source residuals give no exact t pivot. Measured coverage ranged around nominal, and the assisted SRS interval at 64 groups covered only {C['cov_s_64']} (Wilson low {C['cov_s_lo_64']}), failing the rule.", True),
        ("What does census zero variance mean?", "Reviewing all 450 sources gives the exact benchmark mean; design uncertainty vanishes but annotation uncertainty does not. Run once, not as coverage evidence.", False),
        ("How do strata change the estimator?", "Weighted within-task means, independent draws, stratum FPCs and Satterthwaite degrees of freedom. Here stratification alone captured most of the precision gain.", False),
        ("Proportional versus Neyman allocation?", "Proportional uses known N_h (registered). Neyman would use residual variability and must be chosen on development data; not used.", False),
        ("Why preserve pairing between generators?", "Same sources for both generators keeps Cov(Y_A, Y_B) in the variance; on test Var(D) was smaller than the independent sum. Subtracting separate intervals would be too wide.", True),
        ("Can confidence-based review be treated as random sampling?", f"No. A synthetic top-risk convenience sample was biased by {C['conv_bias_64']}; zero inclusion probabilities make unbiased estimation impossible.", False),
        ("How do estimators avoid unrevealed gold?", "A review gateway copies labels only for registered sampled sources; estimators accept only gateway-issued objects; tests prove unrevealed requests and full-gold arrays are rejected.", True),
        ("Are repeated review samples independent if sources overlap?", "Yes in the RNG sense: each repetition is an independent draw from a registered stream; overlap across repetitions is allowed. Within a repetition all methods share sources.", False),
        ("What uncertainty do Monte Carlo intervals describe?", "Replay randomness for this fixed benchmark and these frozen scores — not sampling intervals an analyst would report, not annotation error, not transfer.", True),
        ("Why 97.5% intervals for two primary comparisons?", "Bonferroni over two registered contrasts for approximate 95% family coverage; sensitivities are exploratory.", False),
        ("How did you evaluate weak or miscalibrated scores?", f"Constant (ratio {C['rr_const']}), inverted (ratio {C['rr_inv']}), raw/isotonic variants and a generator-ID ablation, all frozen before test.", False),
        ("Why not pool FaithBench?", "Different population and rubric; it would not be more random draws from RAGTruth.", False),
        ("What limits the pretrained evaluator comparison?", f"Possible benchmark exposure (its card reports RAGTruth), rubric mismatch and context length. It ran locally from pinned revisions ({C['hhem_rss']} GiB extra RSS) and stayed secondary.", False),
        ("What makes this different from an AI-eval demo?", "Design-based inference, FPC variances, paired covariance, an access boundary and measured coverage failures — not judge scores.", False),
        ("How would you take this to production?", "New sampling frame and target, real review costs and nonresponse, adjudication, fresh calibration and coverage checks. This replay does not establish production validity.", False),
    ]
    deep = [i for i, q in enumerate(Q) if q[2]]
    lines = ["# Interview guide — AuditBudget", "", BANNER, "", "## One-minute introduction", "",
             f"AuditBudget asks whether a fixed classifier score can make a limited human review budget measure AI grounding failures more precisely. "
             f"On RAGTruth's {C['test_responses']} official-test responses I trained a leakage-safe logistic surrogate, froze it, then replayed {C['R']} random "
             f"review samples per budget. At 128 reviewed sources assistance cut RMSE from {C['rmse_h_128']} to {C['rmse_s_128']} with adequate coverage; at 64 the gain "
             f"was real but the intervals under-covered, so I did not claim it. And simply stratifying by task captured most of the gain.", "",
             "## Five-minute walkthrough", "",
             "1. Stakeholder, target and label semantics (implicit_true included; refusal separate).",
             "2. Content-aware splits, fit-only features, 12-configuration selection, calibration on separate sources, λ frozen on tune.",
             "3. Derive θ̂ = λ·mean_U(F) + mean_S(R), its FPC variance, and the budget-invariant ratio.",
             f"4. Results: primary table (64 fails coverage, 128 passes), stratification result, inverted-score failure ({C['rr_inv']}×).",
             "5. Recommendation and limits: stratify first; judge scores by residual variance and measured coverage; benchmark replay only.", "",
             "## Detailed technical walkthrough", "",
             "Open `configs/protocol.json` → `reports/data_quality.md` (30 contract checks) → `manifests/split_manifest.json` → `reports/model_card.md` → "
             "`configs/selected_method.json` → `src/auditbudget/estimators.py` and `review.py` → `evidence/formula_checks.json` → `manifests/lock_manifest.json` → "
             "`reports/tables/primary_comparisons.csv` → figures 3–6 → `reports/failure_analysis.md` → `evidence/reproduction.json`.", "",
             "## Forty questions", ""]
    for i, (q, a, d) in enumerate(Q, 1):
        lines += [f"**{i}. {'[Deep] ' if d else ''}{q}**  ", a, ""]
    lines += ["## Ten deeper explanations", ""]
    deeper = {
        0: "Start with an outside-context true fact: it is span-positive here because grounding is judged against the supplied context. A refusal is a separate quality failure. One binary target cannot stand for all reliability.",
        4: "Two sources with six and one eligible responses must not get equal weight in a response average. Write Σ e·y / Σ e, factor into a_g = K_g/M, and check the census identity.",
        18: "A constant score can be perfectly calibrated on average yet gives zero precision benefit (it cancels). Conversely a miscalibrated but correlated score lowers residual variance. Different objectives.",
        19: "Write θ̂ − θ = mean_S(R) − mean_U(R) and take expectations with inclusion indicators; E[I_g] = n/N gives zero. The score can be biased; the estimator is not.",
        20: "Var(Σ I_g R_g / n) uses π_i = n/N and π_ij = n(n−1)/(N(N−1)); the negative covariance yields the (1 − n/N) factor with an N−1 population variance. With-replacement variance would not vanish at the census.",
        22: "Choosing λ from the same sample couples the coefficient to sampling noise; the fixed-λ derivation no longer applies. Fixing λ on tune keeps the registered estimator; λ = 0 would have been an acceptable outcome.",
        25: "Unbiased estimates can still have poorly approximated tails. Measured coverage, Wilson bounds and the registered 0.93 floor make the failure at 64 visible rather than hidden behind a narrower width.",
        29: "When hard contexts trip both generators, Cov(Y_A, Y_B) > 0 and Var(D) < Var(Y_A) + Var(Y_B). Using the same sampled sources and source-level differences keeps that term automatically.",
        31: "The evaluator needs full truth to score the replay; the estimator must not. Objects holding full gold defeat the boundary, so estimators accept only gateway-issued samples and tests prove denial.",
        33: "Layers: design sampling uncertainty (the 95% intervals), Monte Carlo error of the replay (MCSE, 97.5% comparison intervals), model-training variability, annotation error and transfer. Only the first two are quantified.",
    }
    for i in deep:
        lines += [f"**{i + 1}. {Q[i][0]}** {deeper[i]}", ""]
    lines += ["## If the result is questioned", "",
              "Separate predictive (log loss), inferential (residual variance), interval (coverage) and implementation (access/formula) failure. "
              "The 64-group coverage failure is an interval-approximation result reported under a rule fixed in advance, not a software defect."]
    (ROOT / "docs" / "interview_guide.md").write_text("\n".join(lines) + "\n")
    assert len(Q) == 40 and len(deep) == 10, (len(Q), len(deep))


if __name__ == "__main__":
    raise SystemExit(main())
