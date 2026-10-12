"""A5 mathematical validation on synthetic populations only (no RAGTruth labels are read).

Outputs: evidence/formula_checks.json, reports/tables/synthetic_mc_checks.csv, reports/tables/invalid_control_demo.csv
"""
from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from auditbudget.estimators import (exact_srs_variance, exact_stratified_variance, serfling_radius, srs_difference,  # noqa: E402
                                    stratified_difference)
from auditbudget.sampling import REGISTERED_ALLOCATIONS, SRSDesign, StratifiedDesign, proportional_allocation  # noqa: E402
from auditbudget.utils import EVIDENCE, MASTER_SEED, TABLES, environment_record, write_json  # noqa: E402
from auditbudget.validation import (enumerate_srs, enumerate_stratified, invalid_convenience_top_risk,  # noqa: E402
                                    invalid_response_iid_variance, synthetic_population, wilson)

TOL = 1e-12
R_MC = 2000
SCENARIOS = ["good_score", "clustered_identical", "weak_noisy", "inverted", "constant", "heterogeneous_tasks", "rare_skewed"]


def rng(*key):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=MASTER_SEED, spawn_key=(99, *key))))


def exhaustive() -> dict:
    out = {"srs": [], "stratified": [], "pair": [], "weighted": [], "identities": []}
    g = rng(0)
    # grouped source means in sixths, scores correlated but imperfect
    y = g.integers(0, 7, 8) / 6.0
    f = np.clip(y + g.normal(0, 0.15, 8), 0, 1)
    for n in range(2, 9):
        for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
            r = enumerate_srs(y, f, n, lam)
            r["pass"] = abs(r["design_bias"]) < TOL and abs(r["enumerated_variance"] - r["formula_variance"]) < TOL and abs(r["mean_estimated_variance"] - r["formula_variance"]) < TOL
            out["srs"].append(r)
    ys = g.integers(0, 7, 12) / 6.0
    fs = np.clip(ys + g.normal(0, 0.2, 12), 0, 1)
    strata = np.array([0] * 4 + [1] * 5 + [2] * 3)
    for n_h in [(2, 2, 2), (2, 3, 2), (3, 4, 2), (4, 5, 3)]:
        for lam in (0.0, 0.5, 1.0):
            r = enumerate_stratified(ys, fs, strata, n_h, lam)
            r["pass"] = abs(r["design_bias"]) < TOL and abs(r["enumerated_variance"] - r["formula_variance"]) < TOL and abs(r["mean_estimated_variance"] - r["formula_variance"]) < TOL
            out["stratified"].append(r)
    # paired: correlated A/B responses on the same sources
    a = np.array([1, 1, 0, 1, 0, 0, 1, 1, 0, 1], float)
    b = np.array([1, 1, 0, 1, 0, 1, 1, 0, 0, 1], float)
    fa, fb = np.clip(a * 0.7 + 0.15, 0, 1), np.clip(b * 0.6 + 0.2, 0, 1)
    d, gdiff = a - b, fa - fb
    for n in (3, 5):
        for lam in (0.0, 1.0):
            r = enumerate_srs(d, gdiff, n, lam, domain=(-1, 1))
            N = len(d)
            indep = (1 - n / N) * (np.var(a - lam * fa, ddof=1) + np.var(b - lam * fb, ddof=1)) / n
            cov = np.cov(a - lam * fa, b - lam * fb, ddof=1)[0, 1]
            r.update(independent_subtraction_variance=float(indep), residual_covariance=float(cov),
                     pass_=abs(r["design_bias"]) < TOL and abs(r["enumerated_variance"] - r["formula_variance"]) < TOL
                     and abs(r["mean_estimated_variance"] - r["formula_variance"]) < TOL)
            r["pass"] = r.pop("pass_")
            out["pair"].append(r)
    # unequal eligibility weights, including a source with zero eligible responses
    labels = g.integers(0, 2, (7, 6)).astype(float)
    scores = np.clip(labels * 0.6 + g.normal(0.2, 0.1, (7, 6)), 0, 1)
    elig = np.ones((7, 6))
    elig[0, :] = 0
    elig[1, :4] = 0
    elig[3, 5] = 0
    N, M = 7, elig.sum()
    yq = N * (elig * labels).sum(1) / M
    fq = N * (elig * scores).sum(1) / M
    theta_w = (elig * labels).sum() / M
    naive = np.nanmean([(elig[k] * labels[k]).sum() / elig[k].sum() for k in range(N) if elig[k].sum() > 0])
    for n in (2, 4):
        for lam in (0.0, 1.0):
            r = enumerate_srs(yq, fq, n, lam)
            r.update(target_eligible_response_average=float(theta_w), naive_mean_of_eligible_group_means=float(naive),
                     pass_=abs(r["theta"] - theta_w) < TOL and abs(r["design_bias"]) < TOL and abs(r["enumerated_variance"] - r["formula_variance"]) < TOL)
            r["pass"] = r.pop("pass_")
            out["weighted"].append(r)
    # identities
    full_elig = np.ones((7, 6))
    yq_full = N * (full_elig * labels).sum(1) / full_elig.sum()
    ids = {
        "weighted_target_equals_global_when_all_eligible": abs(yq_full.mean() - labels.mean()) < TOL,
        "lambda0_equals_sample_mean": abs(srs_difference(y[:3], f[:3], f.mean(), 8, 0.0).estimate - y[:3].mean()) < TOL,
        "constant_score_cancels_any_lambda": all(abs(srs_difference(y[:4], np.full(4, 0.37), 0.37, 8, lam).estimate - y[:4].mean()) < TOL for lam in (0.25, 0.5, 1.0)),
        "perfect_score_lambda1_exact": all(abs(srs_difference(y[S], y[S], y.mean(), 8, 1.0).estimate - y.mean()) < TOL for S in ([0, 1], [2, 5, 7])),
        "census_global_exact_point_interval": (lambda e: abs(e.estimate - y.mean()) < TOL and e.census and e.lo_raw == e.hi_raw == e.estimate)(srs_difference(y, f, f.mean(), 8, 0.5)),
        "census_pair_exact": abs(srs_difference(d, gdiff, gdiff.mean(), len(d), 1.0, (-1, 1)).estimate - d.mean()) < TOL,
        "census_stratified_exact": abs(stratified_difference([ys[strata == h] for h in range(3)], [fs[strata == h] for h in range(3)],
                                                             [fs[strata == h].mean() for h in range(3)], [4, 5, 3], 0.75).estimate - ys.mean()) < TOL,
        "serfling_census_radius_zero": serfling_radius(450, 450, -1, 1) == 0.0,
        "registered_allocations_match_largest_remainder": all(proportional_allocation(n, (150, 150, 150)) == alloc for n, alloc in REGISTERED_ALLOCATIONS.items()),
    }
    out["identities"] = ids
    # budget invariance of the exact SRS variance ratio for fixed scores/lambda
    big = rng(1)
    yb = big.integers(0, 7, 450) / 6
    fb_ = np.clip(yb + big.normal(0, 0.2, 450), 0, 1)
    ratios = {n: exact_srs_variance(yb, fb_, 1.0, n) / exact_srs_variance(yb, fb_, 0.0, n) for n in (16, 32, 64, 128, 256)}
    out["budget_invariance"] = {"exact_variance_ratio_lambda1_vs_0": ratios, "S_R2_over_S_Y2": float(np.var(yb - fb_, ddof=1) / np.var(yb, ddof=1)),
                                "pass": max(ratios.values()) - min(ratios.values()) < 1e-12}
    return out


def mc_checks() -> pd.DataFrame:
    rows = []
    for si, sc in enumerate(SCENARIOS):
        pop = synthetic_population(sc, rng(2, si))
        L, F, strata = pop["labels"], pop["scores"], pop["strata"]
        N = L.shape[0]
        Y, Fg = L.mean(1), F.mean(1)
        theta = Y.mean()
        for n in (16, 64):
            alloc = proportional_allocation(n, (150, 150, 150))
            sdes = SRSDesign(N, n)
            tdes = StratifiedDesign(tuple(tuple(np.flatnonzero(strata == h)) for h in range(3)), alloc)
            for design in ("SRS", "STRAT"):
                for lam in (0.0, 1.0):
                    est, var, cov_t, cov_s, zero = [], [], 0, 0, 0
                    for r in range(R_MC):
                        g = rng(3, si, n, 0 if design == "SRS" else 1, r)
                        if design == "SRS":
                            S = sdes.draw(g)
                            e = srs_difference(Y[S], Fg[S], Fg.mean(), N, lam)
                            rad = serfling_radius(n, N, -lam, 1.0)
                            cov_s += abs(e.estimate - theta) <= rad
                        else:
                            parts = tdes.draw(g)
                            e = stratified_difference([Y[p] for p in parts], [Fg[p] for p in parts], [Fg[strata == h].mean() for h in range(3)], [150] * 3, lam)
                        est.append(e.estimate)
                        var.append(e.variance)
                        cov_t += e.covers(theta)
                        zero += e.zero_sample_variance
                    est, var = np.array(est), np.array(var)
                    exact = exact_srs_variance(Y, Fg, lam, n) if design == "SRS" else exact_stratified_variance(Y, Fg, lam, strata, alloc)
                    err = est - theta
                    mcse_bias = err.std(ddof=1) / np.sqrt(R_MC)
                    # MC standard error of the empirical variance (approximate, via squared deviations)
                    mcse_var = ((err - err.mean()) ** 2).std(ddof=1) / np.sqrt(R_MC)
                    lo, hi = wilson(cov_t, R_MC)
                    rows.append({"scenario": sc, "design": design, "n": n, "lambda": lam, "R": R_MC, "theta": theta, "bias": err.mean(), "bias_mcse": mcse_bias,
                                 "bias_within_4mcse": abs(err.mean()) <= 4 * mcse_bias + 1e-12, "empirical_variance": err.var(ddof=1), "exact_variance": exact,
                                 "empirical_variance_mcse": mcse_var, "variance_within_4mcse": abs(err.var(ddof=1) - exact) <= 4 * mcse_var + 1e-12,
                                 "mean_vhat": var.mean(), "mean_vhat_mcse": var.std(ddof=1) / np.sqrt(R_MC),
                                 "mean_vhat_within_4mcse": abs(var.mean() - exact) <= 4 * var.std(ddof=1) / np.sqrt(R_MC) + 1e-12,
                                 "t_coverage": cov_t / R_MC, "t_coverage_wilson_lo": lo, "t_coverage_wilson_hi": hi, "zero_variance_rate": zero / R_MC,
                                 "serfling_coverage": cov_s / R_MC if design == "SRS" else np.nan,
                                 "serfling_within_mc": (wilson(cov_s, R_MC)[1] >= 0.95) if design == "SRS" else np.nan})
        print(f"MC scenario {sc} done", flush=True)
    return pd.DataFrame(rows)


def invalid_controls() -> pd.DataFrame:
    rows = []
    pop = synthetic_population("clustered_identical", rng(4, 0))
    L, F = pop["labels"], pop["scores"]
    N = L.shape[0]
    Y = L.mean(1)
    theta = Y.mean()
    for n in (16, 64):
        des = SRSDesign(N, n)
        e_valid, v_valid, c_valid, v_iid, c_iid = [], [], 0, [], 0
        for r in range(R_MC):
            S = des.draw(rng(5, n, r))
            ev = srs_difference(Y[S], F.mean(1)[S], F.mean(1).mean(), N, 0.0)
            e_valid.append(ev.estimate)
            v_valid.append(ev.variance)
            c_valid += ev.covers(theta)
            m_iid, var_iid = invalid_response_iid_variance(L[S], N)
            h = stats.t.ppf(0.975, 6 * n - 1) * np.sqrt(var_iid)
            v_iid.append(var_iid)
            c_iid += (m_iid - h) <= theta <= (m_iid + h)
        exact = exact_srs_variance(Y, F.mean(1), 0.0, n)
        rows.append({"demo": "response_iid_variance", "status": "INVALID negative control (synthetic only)", "valid_method": False, "n_groups": n, "labels": 6 * n,
                     "R": R_MC, "bias": float(np.mean(e_valid) - theta), "mean_estimated_variance": float(np.mean(v_iid)), "exact_design_variance": exact,
                     "variance_ratio_estimated_to_exact": float(np.mean(v_iid) / exact), "coverage": c_iid / R_MC,
                     "mechanism": "six identical labels per source treated as independent observations; variance about six times too small"})
        rows.append({"demo": "source_level_srs_reference", "status": "valid comparator", "valid_method": True, "n_groups": n, "labels": 6 * n, "R": R_MC,
                     "bias": float(np.mean(e_valid) - theta), "mean_estimated_variance": float(np.mean(v_valid)), "exact_design_variance": exact,
                     "variance_ratio_estimated_to_exact": float(np.mean(v_valid) / exact), "coverage": c_valid / R_MC,
                     "mechanism": "source is the sampling unit; FPC with n-1/N-1 divisors"})
        conv = invalid_convenience_top_risk(L, F, n)
        rows.append({"demo": "convenience_top_risk_sample", "status": "INVALID negative control (synthetic only)", "valid_method": False, "n_groups": n, "labels": 6 * n,
                     "R": 1, "bias": conv - theta, "mean_estimated_variance": np.nan, "exact_design_variance": np.nan, "variance_ratio_estimated_to_exact": np.nan,
                     "coverage": np.nan, "mechanism": "deterministic review of highest-scored sources with an unweighted mean; unsampled sources have zero inclusion probability"})
    return pd.DataFrame(rows)


def main() -> int:
    t0 = time.time()
    ex = exhaustive()
    mc = mc_checks()
    inv = invalid_controls()
    TABLES.mkdir(parents=True, exist_ok=True)
    mc.to_csv(TABLES / "synthetic_mc_checks.csv", index=False)
    inv.to_csv(TABLES / "invalid_control_demo.csv", index=False)
    exhaustive_pass = all(r["pass"] for k in ("srs", "stratified", "pair", "weighted") for r in ex[k]) and all(ex["identities"].values()) and ex["budget_invariance"]["pass"]
    # Monte Carlo: unbiasedness and variance agreement must hold within 4 MCSE; coverage is reported, not required
    mc_pass = bool(mc.bias_within_4mcse.all() and mc.variance_within_4mcse.all() and mc.mean_vhat_within_4mcse.all())
    serf = mc[mc.design == "SRS"]
    serfling_pass = bool(serf.serfling_within_mc.astype(bool).all())
    out = {"stage": "A5", "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "scope": "synthetic populations only",
           "exhaustive": ex, "exhaustive_pass": exhaustive_pass,
           "monte_carlo": {"R": R_MC, "rows": len(mc), "bias_within_4mcse": int(mc.bias_within_4mcse.sum()), "variance_within_4mcse": int(mc.variance_within_4mcse.sum()),
                           "mean_vhat_within_4mcse": int(mc.mean_vhat_within_4mcse.sum()), "pass": mc_pass,
                           "t_coverage_min": float(mc.t_coverage.min()), "t_coverage_min_case": mc.loc[mc.t_coverage.idxmin(), ["scenario", "design", "n", "lambda"]].to_dict(),
                           "serfling_coverage_min": float(serf.serfling_coverage.min()), "serfling_pass": serfling_pass},
           "invalid_controls": inv.to_dict(orient="records"),
           "status": "PASS" if (exhaustive_pass and mc_pass and serfling_pass) else "FAIL",
           "environment": environment_record(), "runtime_seconds": round(time.time() - t0, 1)}
    write_json(EVIDENCE / "formula_checks.json", out)
    print("exhaustive", exhaustive_pass, "mc", mc_pass, "serfling", serfling_pass, "status", out["status"], f"{out['runtime_seconds']}s")
    print(mc[["scenario", "design", "n", "lambda", "bias", "bias_mcse", "empirical_variance", "exact_variance", "mean_vhat", "t_coverage", "serfling_coverage", "zero_variance_rate"]].round(5).to_string(index=False))
    print(inv[["demo", "n_groups", "bias", "variance_ratio_estimated_to_exact", "coverage"]].to_string(index=False))
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
