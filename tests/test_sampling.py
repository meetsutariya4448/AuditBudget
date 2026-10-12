import numpy as np
import pytest

from auditbudget.sampling import (REGISTERED_ALLOCATIONS, DesignError, SRSDesign, StratifiedDesign, proportional_allocation, rng_for,
                                  validate_sample)


def test_registered_allocations_are_proportional_largest_remainder():
    for n, alloc in REGISTERED_ALLOCATIONS.items():
        assert proportional_allocation(n, (150, 150, 150)) == alloc
        assert sum(alloc) == n


def test_srs_draws_distinct_sorted_and_correct_inclusion():
    d = SRSDesign(450, 64)
    s = d.draw(rng_for("SRS", 64, 0))
    assert len(s) == 64 and len(np.unique(s)) == 64 and np.all(np.diff(s) > 0)
    assert np.allclose(d.inclusion_probability(), 64 / 450)
    counts = np.zeros(450)
    for r in range(3000):
        counts[SRSDesign(450, 64).draw(rng_for("SRS", 64, r))] += 1
    # empirical inclusion frequencies agree with n/N (binomial sd ~ 0.0063)
    assert abs(counts.mean() / 3000 - 64 / 450) < 1e-12
    assert np.abs(counts / 3000 - 64 / 450).max() < 0.04


def test_census_and_stratified_designs():
    assert np.array_equal(SRSDesign(10, 10).draw(rng_for("SRS", 10, 0)), np.arange(10))
    strata = (tuple(range(0, 5)), tuple(range(5, 12)), tuple(range(12, 15)))
    d = StratifiedDesign(strata, (2, 3, 2))
    parts = d.draw(rng_for("STRAT", 7, 0))
    assert [len(p) for p in parts] == [2, 3, 2]
    for p, s in zip(parts, strata):
        assert set(p) <= set(s)
    p = d.inclusion_probability()
    assert np.allclose(p[:5], 2 / 5) and np.allclose(p[5:12], 3 / 7) and np.allclose(p[12:], 2 / 3)


@pytest.mark.parametrize("N,n", [(10, 11), (10, 1), (10, 0)])
def test_invalid_srs_designs_rejected(N, n):
    with pytest.raises(DesignError):
        SRSDesign(N, n)


def test_invalid_stratified_designs_rejected():
    with pytest.raises(DesignError):
        StratifiedDesign(((0, 1, 2), (3, 4)), (1, 2))  # noncensus stratum with n_h < 2
    with pytest.raises(DesignError):
        StratifiedDesign(((0, 1, 2), (2, 3)), (2, 2))  # overlapping strata
    with pytest.raises(DesignError):
        StratifiedDesign(((0, 1), (2, 3)), (3, 2))  # n_h > N_h


def test_sample_validation_catches_duplicates_and_range():
    with pytest.raises(DesignError):
        validate_sample(np.array([1, 1, 2]), 10)
    with pytest.raises(DesignError):
        validate_sample(np.array([1, 10]), 10)


def test_rng_streams_are_stable_and_independent():
    a = SRSDesign(450, 16).draw(rng_for("SRS", 16, 5))
    b = SRSDesign(450, 16).draw(rng_for("SRS", 16, 5))
    c = SRSDesign(450, 16).draw(rng_for("SRS", 16, 6))
    d = SRSDesign(450, 16).draw(rng_for("STRAT", 16, 5))
    assert np.array_equal(a, b) and not np.array_equal(a, c) and not np.array_equal(a, d)
    # registered stream definition: SeedSequence(20261012, spawn_key=(1, 16, 5))
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=20261012, spawn_key=(1, 16, 5))))
    assert np.array_equal(a, np.sort(g.choice(450, 16, replace=False)))
