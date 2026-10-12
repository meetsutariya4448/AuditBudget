import numpy as np
import pytest

from auditbudget.estimators import exact_srs_variance
from auditbudget.replay import Method, Population, run_replay
from auditbudget.replay_analysis import analyze, exact_variance
from auditbudget.validation import synthetic_population


def _pop(seed=0, per_task=40):
    s = synthetic_population("good_score", np.random.default_rng(seed), N_per_task=per_task)
    sc = {"sigmoid": s["scores"], "constant": np.full_like(s["scores"], 0.3), "inverted": 1 - s["scores"], "raw": s["scores"],
          "ablation": s["scores"]}
    elig = np.ones_like(s["labels"])
    elig[0] = 0
    return Population(labels_primary=s["labels"], labels_nonimplicit=s["labels"] * (np.random.default_rng(1).random(s["labels"].shape) < 0.9),
                      eligible_good=elig, strata=s["strata"], scores=sc, truth={"lambda_global": 1.0})


METHODS = [Method("human_only", "global", "sigmoid", 0.0, serfling=True), Method("basic_assisted", "global", "sigmoid", 1.0, serfling=True),
           Method("fixed_shrinkage", "global", "sigmoid", 1.0, serfling=True), Method("pair_human_only", "pair", "sigmoid", 0.0, family="pair"),
           Method("pair_fixed_shrinkage", "pair", "sigmoid", 1.0, family="pair"), Method("constant_score_lambda1", "global", "constant", 1.0),
           Method("inverted_score_lambda1", "global", "inverted", 1.0), Method("nonimplicit_human_only", "global", "sigmoid", 0.0, label="nonimplicit"),
           Method("nonimplicit_fixed_shrinkage", "global", "sigmoid", 1.0, label="nonimplicit"),
           Method("weighted_good_human_only", "weighted_good", "sigmoid", 0.0), Method("weighted_good_fixed_shrinkage", "weighted_good", "sigmoid", 1.0)]


def test_replay_pairs_samples_and_accounts_labels():
    pop = _pop()
    rec, meta = run_replay(pop, METHODS, R=30, budgets=(16, 64))
    h = rec[rec.method == "human_only"].sort_values(["design", "groups", "rep"])
    c = rec[rec.method == "constant_score_lambda1"].sort_values(["design", "groups", "rep"])
    np.testing.assert_allclose(h.estimate.to_numpy(), c.estimate.to_numpy(), atol=1e-12)  # same sample, correction cancels
    reps = 2 * 30 * (16 + 64) + 2 * pop.N
    assert meta["labels_revealed_total"] == 6 * reps
    g = rec[rec.target == "global"]
    assert (g.labels_used == 6 * g.groups).all()
    w = rec[rec.target == "weighted_good"]
    assert (w.labels_used <= 6 * w.groups).all()
    census = rec[(rec.groups == pop.N) & rec.target.isin(["global", "pair", "weighted_good"])]
    assert np.allclose(census.estimate, census.theta) and census.census.all()


def test_replay_is_deterministic_and_seed_registered():
    pop = _pop()
    r1, m1 = run_replay(pop, METHODS[:2], R=10, budgets=(16,), task_slices=False)
    r2, m2 = run_replay(pop, METHODS[:2], R=10, budgets=(16,), task_slices=False)
    assert m1["sample_id_sha256"] == m2["sample_id_sha256"]
    np.testing.assert_array_equal(r1.estimate.to_numpy(), r2.estimate.to_numpy())


def test_monte_carlo_matches_exact_design_variance():
    pop = _pop(per_task=60)
    rec, _ = run_replay(pop, METHODS[:3], R=600, budgets=(32,), designs=("SRS",), task_slices=False)
    for m in METHODS[:3]:
        e = rec[(rec.method == m.name) & (rec.groups == 32)].estimate
        ex = exact_variance(pop, m, "SRS", 32)
        y = pop.labels_primary.mean(1)
        assert ex == pytest.approx(exact_srs_variance(y, pop.scores["sigmoid"].mean(1), m.lam, 32))
        # variance of a sample variance with R=600: allow ~4 relative standard errors
        assert abs(e.var(ddof=1) / ex - 1) < 4 * np.sqrt(2 / 599) + 0.05


def test_analysis_tables_and_primary_comparisons():
    pop = _pop(per_task=60)
    rec, _ = run_replay(pop, METHODS, R=40, budgets=(16, 64, 128))
    out = analyze(rec, pop, METHODS, bootstrap_B=50)
    p = out["primary"]
    assert list(p.groups) == [64, 128] and (p.comparison_interval_level == 0.975).all()
    assert (p.lo_975 <= p.mean_d).all() and (p.mean_d <= p.hi_975).all()
    s = out["summary"]
    assert {"coverage_wilson_lo", "rmse_mcse", "empty_domain_interval_rate", "exact_design_variance"} <= set(s.columns)
    assert (s[s.census_row & s.target.isin(["global", "pair"])].R == 1).all()
    assert out["pair_covariance"]["var_D"] == pytest.approx(out["pair_covariance"]["var_Y_A"] + out["pair_covariance"]["var_Y_B"]
                                                              - 2 * out["pair_covariance"]["cov_Y_A_Y_B"])
