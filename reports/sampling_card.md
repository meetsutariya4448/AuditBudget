# Sampling card — AuditBudget review-budget estimators

**Benchmark replay using previously released reference annotations; no live human review or production monitoring.**

| Item | Specification |
|---|---|
| Frame | 450 official-test sources; every source has exactly 6 responses (2,700 responses) |
| Sampling unit / observation unit | Source / annotated response (one review reveals 6 labels) |
| Designs | SRS without replacement (π = n/N); task-stratified SRS, N_h = 150, allocations 16→(6,5,5), 32→(11,11,10), 64→(22,21,21), 128→(43,43,42), 256→(86,85,85) |
| Targets | θ = 0.3493 (share of responses with any annotated span); Δ = −0.4089 (gpt-4-0613 minus llama-2-7b-chat); non-implicit and good-only weighted sensitivities |
| Fixed auxiliary scores | Calibrated logistic surrogate frozen in the lock; λ_global = 1, λ_pair = 1 chosen on development tune data |
| Estimator | θ̂ = λ·mean_U(F) + mean_S(Y − λF); V̂ = (1 − n/N) s²_R / n (divisor n − 1); stratified: Σ W_h[…], Σ W_h²(1 − n_h/N_h)s²_h/n_h |
| Interval | Approximate t, nominal 95% (SRS df n − 1; stratified Satterthwaite); domain intersection recorded, point estimates never clipped |
| Conservative diagnostic | Serfling bound, SRS only: width 0.630 (assisted) vs 0.315 (human-only) at 64 groups; coverage 100.0% |
| Access boundary | Estimators receive only gateway-issued samples of the sampled sources; unrevealed requests raise errors |

## Validity evidence

* Exhaustive enumeration on small synthetic populations: unbiasedness, exact variance and unbiased variance estimation to
  1e-12 for SRS, stratified, paired and unequal-eligibility designs (`evidence/formula_checks.json`: PASS).
* On the benchmark replay (R = 2,000 per budget/design), empirical estimator variance agreed with the exact design
  variance and every bias was within 2.5 Monte Carlo SE (`reports/tables/design_diagnostics.csv`); census rows are exact.

## Measured interval behaviour (nominal 95%)

| Design | Method | 16 | 32 | 64 | 128 | 256 |
|---|---|---:|---:|---:|---:|---:|
| SRS | Human-only | 94.4% | 94.8% | 94.6% | 94.3% | 95.0% |
| SRS | Assisted | 94.7% | 94.8% | 93.8% | 94.8% | 95.4% |
| Stratified | Human-only | 95.2% | 95.0% | 94.7% | 94.5% | 95.2% |
| Stratified | Assisted | 95.5% | 95.2% | 95.0% | 95.4% | 94.9% |

The only primary-design failure of the 0.93 adequacy rule is assisted SRS at 64 groups; its neighbours pass. With
R = 2,000 the coverage Monte Carlo SE is about 0.5 points, so the failure sits close to the boundary and is reported as
measured, not explained away. No zero-variance or empty-domain intervals occurred for the primary global target.

## Known limits

Coverage is measured for this fixed population only. Intervals ignore annotation error. The weighted good-only target
assumes full-frame eligibility weights are known. Adaptive or convenience review would need a different derivation.
