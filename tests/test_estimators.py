import itertools

import numpy as np
import pytest
from scipy import stats

from auditbudget.estimators import (exact_srs_variance, exact_stratified_variance, serfling_radius, srs_difference,
                                    stratified_difference)
from auditbudget.validation import enumerate_srs, enumerate_stratified, invalid_convenience_top_risk, invalid_response_iid_variance

RNG = np.random.default_rng(7)
Y = RNG.integers(0, 7, 7) / 6
F = np.clip(Y + RNG.normal(0, 0.2, 7), 0, 1)


@pytest.mark.parametrize("n", [2, 3, 5, 6])
@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_exhaustive_srs_unbiased_variance_and_variance_estimator(n, lam):
    r = enumerate_srs(Y, F, n, lam)
    assert abs(r["design_bias"]) < 1e-12
    assert r["enumerated_variance"] == pytest.approx(r["formula_variance"], abs=1e-14)
    assert r["mean_estimated_variance"] == pytest.approx(r["formula_variance"], abs=1e-14)


def test_independent_derivation_of_srs_variance_via_inclusion_indicators():
    """Var(mean_S R) = sum_ij cov(I_i, I_j) R_i R_j / n^2 with pi_i = n/N, pi_ij = n(n-1)/(N(N-1))."""
    N, n, lam = len(Y), 3, 0.25
    R = Y - lam * F
    pi, pij = n / N, n * (n - 1) / (N * (N - 1))
    cov = np.full((N, N), pij - pi**2)
    np.fill_diagonal(cov, pi * (1 - pi))
    v = R @ cov @ R / n**2
    assert v == pytest.approx((1 - n / N) * np.var(R, ddof=1) / n, abs=1e-15)
    # with-replacement formula differs and does not vanish at census
    assert (np.var(R, ddof=0) / N) > 0


def test_exhaustive_stratified_with_unequal_strata():
    y = RNG.integers(0, 7, 11) / 6
    f = np.clip(y + RNG.normal(0, 0.2, 11), 0, 1)
    strata = np.array([0] * 3 + [1] * 5 + [2] * 3)
    r = enumerate_stratified(y, f, strata, (2, 3, 2), 0.5)
    assert abs(r["design_bias"]) < 1e-12
    assert r["enumerated_variance"] == pytest.approx(r["formula_variance"], abs=1e-14)
    assert r["mean_estimated_variance"] == pytest.approx(r["formula_variance"], abs=1e-14)
    assert exact_stratified_variance(y, f, 0.5, strata, (2, 3, 2)) == pytest.approx(r["formula_variance"])


def test_lambda_zero_constant_and_perfect_predictor_identities():
    S = [0, 2, 5]
    e0 = srs_difference(Y[S], F[S], F.mean(), 7, 0.0)
    assert e0.estimate == pytest.approx(Y[S].mean())
    for lam in (0.25, 1.0):
        assert srs_difference(Y[S], np.full(3, 0.4), 0.4, 7, lam).estimate == pytest.approx(Y[S].mean())
    perfect = srs_difference(Y[S], Y[S], Y.mean(), 7, 1.0)
    assert perfect.estimate == pytest.approx(Y.mean()) and perfect.zero_sample_variance


def test_census_identity_for_every_target_and_lambda():
    for lam in (0.0, 0.5, 1.0):
        e = srs_difference(Y, F, F.mean(), 7, lam)
        assert e.census and e.estimate == pytest.approx(Y.mean()) and e.variance == 0 and e.lo_raw == e.hi_raw
    d = np.array([1, 0, -1, 0, 1.0])
    g = np.array([0.5, 0.1, -0.4, 0.0, 0.3])
    assert srs_difference(d, g, g.mean(), 5, 1.0, (-1, 1)).estimate == pytest.approx(d.mean())
    st = stratified_difference([Y[:3], Y[3:]], [F[:3], F[3:]], [F[:3].mean(), F[3:].mean()], [3, 4], 0.75)
    assert st.census and st.estimate == pytest.approx(Y.mean())


def test_pairing_preserves_covariance_and_independent_subtraction_is_wrong():
    a = np.array([1, 1, 0, 1, 0, 0, 1, 1.0])
    b = np.array([1, 1, 0, 1, 0, 1, 1, 0.0])
    n, N = 3, 8
    r = enumerate_srs(a - b, np.zeros(8), n, 0.0, domain=(-1, 1))
    paired = (1 - n / N) * np.var(a - b, ddof=1) / n
    indep = (1 - n / N) * (np.var(a, ddof=1) + np.var(b, ddof=1)) / n
    assert r["enumerated_variance"] == pytest.approx(paired)
    assert np.var(a - b, ddof=1) == pytest.approx(np.var(a, ddof=1) + np.var(b, ddof=1) - 2 * np.cov(a, b, ddof=1)[0, 1])
    assert indep > 1.5 * paired  # positively correlated generators: independent subtraction overstates variance (here 1.87x)


def test_unequal_eligibility_weighting_and_zero_eligible_source():
    labels = np.array([[1, 0, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1], [0] * 6, [1, 0, 0, 0, 0, 1]], float)
    elig = np.array([[1, 1, 1, 1, 1, 1], [1, 0, 0, 0, 0, 0], [0] * 6, [1, 1, 1, 1, 1, 0]], float)
    N, M = 4, elig.sum()
    yq = N * (elig * labels).sum(1) / M
    target = (elig * labels).sum() / M
    r = enumerate_srs(yq, np.zeros(4), 2, 0.0)
    assert r["theta"] == pytest.approx(target) and abs(r["design_bias"]) < 1e-12
    naive = np.mean([(elig[k] * labels[k]).sum() / elig[k].sum() for k in (0, 1, 3)])
    assert abs(naive - target) > 0.1  # averaging eligible group means is a different (wrong) target


def test_interval_flags_zero_variance_out_of_domain_and_empty_intersection():
    z = srs_difference(np.zeros(4), np.zeros(4), 0.0, 20, 1.0)
    assert z.zero_sample_variance and z.lo_raw == z.hi_raw == 0.0 and not z.census
    # lambda=1 with a large population auxiliary mean can push the point estimate above 1 (never clipped)
    o = srs_difference(np.array([1.0, 1.0, 0.8]), np.zeros(3), 0.9, 30, 1.0)
    assert o.estimate == pytest.approx(0.9 + 2.8 / 3) and o.out_of_domain_estimate and o.empty_domain and o.lo_raw > 1
    assert np.isnan(o.lo_dom) and o.domain_width == 0.0 and o.raw_width > 0
    p = srs_difference(np.array([0.0, 1.0, 0.5]), np.zeros(3), 0.0, 30, 0.0)
    assert p.raw_endpoint_outside and p.lo_dom == 0.0 and p.hi_dom == 1.0 and not p.empty_domain


def test_t_quantile_and_satterthwaite_df():
    y = np.array([0, 1 / 6, 0.5, 1, 2 / 3])
    e = srs_difference(y, np.zeros(5), 0.0, 50, 0.0)
    assert e.df == 4 and (e.hi_raw - e.estimate) == pytest.approx(stats.t.ppf(0.975, 4) * np.sqrt(e.variance))
    y1, y2 = np.array([0, 1, 0.5]), np.array([0.2, 0.2, 0.3, 0.9])
    st = stratified_difference([y1, y2], [np.zeros(3), np.zeros(4)], [0, 0], [10, 20], 0.0)
    v1 = (1 / 3) ** 2 * (1 - 3 / 10) * np.var(y1, ddof=1) / 3
    v2 = (2 / 3) ** 2 * (1 - 4 / 20) * np.var(y2, ddof=1) / 4
    assert st.variance == pytest.approx(v1 + v2)
    assert st.df == pytest.approx((v1 + v2) ** 2 / (v1**2 / 2 + v2**2 / 3))


def test_serfling_radius_constants_and_conservativeness():
    assert serfling_radius(64, 450, -1.0, 1.0) == pytest.approx(2.0 * np.sqrt((1 - 63 / 450) * np.log(40) / 128))  # (b-a)=2
    assert serfling_radius(64, 450, -2.0, 2.0) == pytest.approx(2 * serfling_radius(64, 450, -1.0, 1.0))
    assert serfling_radius(450, 450, -1.0, 1.0) == 0.0
    # exhaustive check on a tiny population: |mean_S - mean_U| <= radius holds in >= 95% of samples
    vals = np.array([0, 0, 0, 1, 1, 0.5, 0, 1.0])
    mu = vals.mean()
    for n in (2, 4, 6):
        rad = serfling_radius(n, 8, 0.0, 1.0)
        hits = [abs(vals[list(S)].mean() - mu) <= rad for S in itertools.combinations(range(8), n)]
        assert np.mean(hits) >= 0.95


def test_budget_invariant_exact_variance_ratio():
    y = RNG.integers(0, 7, 450) / 6
    f = np.clip(y + RNG.normal(0, 0.25, 450), 0, 1)
    ratios = [exact_srs_variance(y, f, 1.0, n) / exact_srs_variance(y, f, 0.0, n) for n in (16, 32, 64, 128, 256)]
    assert max(ratios) - min(ratios) < 1e-12
    assert ratios[0] == pytest.approx(np.var(y - f, ddof=1) / np.var(y, ddof=1))


def test_invalid_controls_are_detectably_wrong():
    labels = np.repeat(RNG.integers(0, 2, (100, 1)), 6, axis=1)
    S = np.arange(10)
    m, v_iid = invalid_response_iid_variance(labels[S], 100)
    v_true = exact_srs_variance(labels.mean(1), np.zeros(100), 0.0, 10)
    assert v_iid < v_true / 4  # clustered identical labels: iid variance far too small
    scores = labels + RNG.normal(0, 0.01, labels.shape)
    assert invalid_convenience_top_risk(labels, scores, 10) == 1.0 != labels.mean()


def test_input_validation():
    with pytest.raises(TypeError):
        srs_difference(np.zeros(3), np.zeros(2), 0.0, 10, 1.0)
    with pytest.raises(TypeError):
        srs_difference(np.zeros(1), np.zeros(1), 0.0, 10, 1.0)
    with pytest.raises(TypeError):
        srs_difference(np.zeros(11), np.zeros(11), 0.0, 10, 1.0)
