import inspect

import numpy as np
import pandas as pd
import pytest

from auditbudget import estimators as E
from auditbudget.estimators import EstimatorInputError, FixedScores, estimate_srs, estimate_stratified
from auditbudget.review import RevealedSample, ReviewGateway, UnrevealedAccessError


def _gateway(N=40, seed=0):
    rng = np.random.default_rng(seed)
    lab = rng.integers(0, 2, (N, 6)).astype(np.int8)
    ni = lab * (rng.random((N, 6)) < 0.9)
    elig = (rng.random((N, 6)) < 0.95).astype(np.int8)
    strata = np.repeat(np.arange(4), N // 4)
    return ReviewGateway(lab, ni, elig, strata), lab, FixedScores(np.clip(lab * 0.6 + rng.random((N, 6)) * 0.3, 0, 1))


def test_reveal_returns_exactly_the_sampled_rows_read_only():
    gw, lab, _ = _gateway()
    S = np.array([3, 7, 11, 20])
    gw.register_sample(S)
    rs = gw.reveal(S)
    assert rs.n == 4 and np.array_equal(rs.labels_primary, lab[S]) and rs.labels_revealed == 24
    with pytest.raises(ValueError):
        rs.labels_primary[0, 0] = 1  # read-only copy
    assert gw.labels_revealed_total == 24


def test_unrevealed_requests_are_denied():
    gw, _, _ = _gateway()
    with pytest.raises(UnrevealedAccessError):
        gw.reveal([1, 2])  # nothing registered yet
    gw.register_sample([1, 2, 3])
    with pytest.raises(UnrevealedAccessError, match="not sampled"):
        gw.reveal([1, 2, 30])
    with pytest.raises(UnrevealedAccessError):
        gw.register_sample([1, 1])


def test_estimators_reject_full_gold_and_non_gateway_inputs():
    gw, lab, scores = _gateway()
    for bad in (lab, pd.DataFrame(lab), gw, {"labels": lab}):
        with pytest.raises(EstimatorInputError):
            estimate_srs(bad, scores, 1.0)
    forged = RevealedSample(indices=np.arange(40), N=40, labels_primary=lab, labels_nonimplicit=lab, eligible_good=lab)
    with pytest.raises(EstimatorInputError, match="gateway"):
        estimate_srs(forged, scores, 1.0)  # a hand-built object holding full gold is rejected


def test_estimator_signatures_have_no_full_reference_parameters():
    for fn in (E.estimate_srs, E.estimate_stratified, E.target_arrays):
        params = set(inspect.signature(fn).parameters)
        assert not params & {"labels", "gold", "truth", "reference", "lookup", "gateway", "theta"}


def test_gateway_estimate_equals_direct_formula():
    gw, lab, scores = _gateway()
    S = np.array([0, 5, 9, 13, 22, 31])
    gw.register_sample(S)
    est = estimate_srs(gw.reveal(S), scores, 0.75)
    y, f = lab.mean(1), scores.f.mean(1)
    r = y[S] - 0.75 * f[S]
    assert est.estimate == pytest.approx(0.75 * f.mean() + r.mean())
    assert est.variance == pytest.approx((1 - 6 / 40) * np.var(r, ddof=1) / 6)


def test_stratified_uses_only_revealed_strata_and_known_frame_strata():
    gw, lab, scores = _gateway()
    frame = np.repeat(np.arange(4), 10)
    S = np.array([0, 1, 10, 11, 20, 21, 30, 31])
    gw.register_sample(S)
    est = estimate_stratified(gw.reveal(S, design="STRAT"), scores, 1.0, frame)
    y, f = lab.mean(1), scores.f.mean(1)
    manual = sum(0.25 * (f[frame == h].mean() + (y[S][frame[S] == h] - f[S][frame[S] == h]).mean()) for h in range(4))
    assert est.estimate == pytest.approx(manual)


def test_weighted_target_requires_consistent_eligibility_frame():
    gw, lab, scores = _gateway()
    S = np.array([2, 4, 6, 8])
    gw.register_sample(S)
    rs = gw.reveal(S)
    with pytest.raises(EstimatorInputError):
        estimate_srs(rs, scores, 1.0, target="weighted_good")
    bad = gw.eligibility_frame().copy()
    bad[S[0]] = 1 - bad[S[0]]
    with pytest.raises(EstimatorInputError, match="inconsistent"):
        estimate_srs(rs, scores, 1.0, target="weighted_good", eligibility=bad)
    assert np.isfinite(estimate_srs(rs, scores, 1.0, target="weighted_good", eligibility=gw.eligibility_frame()).estimate)
