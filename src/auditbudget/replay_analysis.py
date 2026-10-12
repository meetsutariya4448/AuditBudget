"""Turn replay records into the registered tables (summary, primary comparisons, pair, sensitivities, slices)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .estimators import exact_srs_variance, exact_stratified_variance
from .evaluation import paired_ratio_bootstrap, primary_comparison, summarize_records
from .replay import PAIR_COLS, Method, Population
from .sampling import DESIGN_CODES, proportional_allocation

PRIMARY_BUDGETS = (64, 128)
PRACTICAL_RMSE = 0.03
TARGET_CODES = {"global": 1, "pair": 2}


def population_arrays(pop: Population, m: Method) -> tuple[np.ndarray, np.ndarray]:
    lab = {"primary": pop.labels_primary, "nonimplicit": pop.labels_nonimplicit}[m.label].astype(np.float64)
    F = pop.scores[m.score]
    if m.target == "global":
        return lab.mean(1), F.mean(1)
    if m.target == "pair":
        a, b = PAIR_COLS
        return lab[:, a] - lab[:, b], F[:, a] - F[:, b]
    if m.target.startswith("gen:"):
        k = int(m.target.split(":")[1])
        return lab[:, k], F[:, k]
    if m.target == "weighted_good":
        E = pop.eligible_good.astype(np.float64)
        N, M = E.shape[0], E.sum()
        return N * (E * lab).sum(1) / M, N * (E * F).sum(1) / M
    raise ValueError(m.target)


def exact_variance(pop: Population, m: Method, design: str, n: int) -> float:
    y, f = population_arrays(pop, m)
    if design == "SRS":
        return exact_srs_variance(y, f, m.lam, n)
    N_h = tuple(int((pop.strata == h).sum()) for h in range(len(pop.task_names)))
    alloc = N_h if n == pop.N else proportional_allocation(n, N_h)
    return exact_stratified_variance(y, f, m.lam, pop.strata, alloc)


def analyze(rec: pd.DataFrame, pop: Population, methods: list[Method], bootstrap_B: int = 5000) -> dict:
    mby = {m.name: m for m in methods}
    summ = summarize_records(rec, keys=("target", "design", "groups", "method"))
    summ["labels_revealed_per_review"] = summ.groups * 6
    exact = []
    for r in summ.itertuples():
        if r.method in mby and r.R > 0:
            ev = exact_variance(pop, mby[r.method], r.design, int(r.groups))
            exact.append(ev)
        else:
            exact.append(np.nan)
    summ["exact_design_variance"] = exact
    summ["empirical_to_exact_variance_ratio"] = summ.empirical_variance / summ.exact_design_variance
    summ["mean_vhat_to_exact_ratio"] = summ.mean_variance_estimate / summ.exact_design_variance
    summ["census_row"] = summ.groups == pop.N
    meta_cols = {m.name: (m.family, m.score, m.lam, m.label) for m in methods}
    summ["family"] = summ.method.map(lambda k: meta_cols.get(k, ("slice",))[0])
    summ["score"] = summ.method.map(lambda k: meta_cols.get(k, (None, "sigmoid"))[1])
    summ["lambda"] = summ.method.map(lambda k: meta_cols.get(k, (None, None, np.nan))[2])
    summ["label"] = summ.method.map(lambda k: meta_cols.get(k, (None, None, None, "primary"))[3])

    # ---------------- primary comparisons (SRS, global target, n = 64 and 128) ----------------
    def errors(design, n, method):
        g = rec[(rec.design == design) & (rec.groups == n) & (rec.method == method)].sort_values("rep")
        return (g.estimate - g.theta).to_numpy(), g.rep.to_numpy()

    prim = []
    for n in PRIMARY_BUDGETS:
        e_h, rh = errors("SRS", n, "human_only")
        e_s, rs_ = errors("SRS", n, "fixed_shrinkage")
        assert np.array_equal(rh, rs_), "repetitions must be paired"
        c = primary_comparison(e_h, e_s)
        ex_h = exact_variance(pop, mby["human_only"], "SRS", n)
        ex_s = exact_variance(pop, mby["fixed_shrinkage"], "SRS", n)
        srow = summ[(summ.design == "SRS") & (summ.groups == n) & (summ.method == "fixed_shrinkage")].iloc[0]
        hrow = summ[(summ.design == "SRS") & (summ.groups == n) & (summ.method == "human_only")].iloc[0]
        exact_diff = ex_h - ex_s
        cov_ok = bool(srow.coverage_rule_pass)
        eligible = bool(c["lo_975"] > 0 and cov_ok and not c["identical_estimators"])
        prim.append({"comparison": f"SRS n={n}: human-only vs fixed shrinkage (lambda={mby['fixed_shrinkage'].lam})", "design": "SRS", "groups": n,
                     "labels_revealed": 6 * n, **c, "exact_design_mse_difference": exact_diff,
                     "simulation_minus_exact_in_mcse": (c["mean_d"] - exact_diff) / c["mcse_d"] if c["mcse_d"] > 0 else np.nan,
                     "exact_variance_human": ex_h, "exact_variance_shrinkage": ex_s, "exact_variance_ratio": ex_s / ex_h,
                     "rmse_human": hrow.rmse, "rmse_shrinkage": srow.rmse,
                     "coverage_human": hrow.coverage, "coverage_human_wilson_lo": hrow.coverage_wilson_lo,
                     "coverage_shrinkage": srow.coverage, "coverage_shrinkage_wilson_lo": srow.coverage_wilson_lo,
                     "coverage_shrinkage_wilson_hi": srow.coverage_wilson_hi, "coverage_rule_pass_shrinkage": cov_ok,
                     "coverage_rule_pass_human": bool(hrow.coverage_rule_pass),
                     "comparison_interval_level": 0.975, "family": "two registered primary comparisons (Bonferroni, approx. 95% family)",
                     "claim_eligible": eligible,
                     "claim_text": ("Useful benchmark precision improvement at this budget (lower 97.5% bound > 0 and coverage rule passes)" if eligible else
                                    "No precision-improvement claim at this budget" + (" (identical estimators: lambda=0)" if c["identical_estimators"] else
                                    "" if c["lo_975"] > 0 else " (comparison lower bound not > 0)") + ("" if cov_ok else " (coverage rule fails)"))})
    prim = pd.DataFrame(prim)

    # ---------------- relative reductions (secondary, paired repetition bootstrap) ----------------
    rel = []
    for (target, ref, alts) in (("global", "human_only", ("basic_assisted", "fixed_shrinkage", "constant_score_lambda1", "inverted_score_lambda1",
                                                              "raw_score_selected_lambda", "isotonic_selected_lambda", "ablation_no_generator_selected_lambda",
                                                              "hhem_challenger_selected_lambda")),
                                ("pair", "pair_human_only", ("pair_basic_assisted", "pair_fixed_shrinkage", "pair_raw_score_selected_lambda",
                                                             "pair_isotonic_selected_lambda", "pair_ablation_no_generator_selected_lambda",
                                                             "pair_hhem_challenger_selected_lambda")),
                                ("global_nonimplicit", "nonimplicit_human_only", ("nonimplicit_fixed_shrinkage",)),
                                ("weighted_good", "weighted_good_human_only", ("weighted_good_fixed_shrinkage",))):
        for design in ("SRS", "STRAT"):
            for n in sorted(rec.groups.unique()):
                if n == pop.N:
                    continue
                e_ref, r1 = errors(design, n, ref)
                for alt in alts:
                    if alt not in mby:
                        continue
                    e_alt, r2 = errors(design, n, alt)
                    assert np.array_equal(r1, r2)
                    b = paired_ratio_bootstrap(e_ref, e_alt, (8, int(n), DESIGN_CODES[design], TARGET_CODES.get(target, 3)), B=bootstrap_B)
                    rel.append({"target": target, "design": design, "groups": n, "reference": ref, "alternative": alt, **b})
    # design comparison: stratified human-only vs SRS human-only (independent draws, so not paired: ratio of MSEs only)
    rel = pd.DataFrame(rel)

    # ---------------- practical target: RMSE <= 0.03 and coverage rule ----------------
    pt = []
    for (design, method), g in summ[(summ.groups < pop.N) & summ.target.isin(["global", "pair"])].groupby(["design", "method"]):
        g = g.sort_values("groups")
        ok = g[(g.rmse <= PRACTICAL_RMSE) & g.coverage_rule_pass]
        pt.append({"design": design, "method": method, "target": g.target.iloc[0], "first_passing_groups": int(ok.groups.iloc[0]) if len(ok) else np.nan,
                   "first_passing_labels": int(ok.groups.iloc[0]) * 6 if len(ok) else np.nan,
                   "rmse_at_first_pass": float(ok.rmse.iloc[0]) if len(ok) else np.nan, "rmse_mcse_at_first_pass": float(ok.rmse_mcse.iloc[0]) if len(ok) else np.nan,
                   "passes_on_grid": bool(len(ok)), "note": "evaluated grid only (16/32/64/128/256); no interpolation; census excluded"})
    pt = pd.DataFrame(pt)

    # ---------------- paired generator covariance decomposition (evaluator) ----------------
    a, b = PAIR_COLS
    lab = pop.labels_primary.astype(np.float64)
    F = pop.scores["sigmoid"]
    lam_p = mby["pair_fixed_shrinkage"].lam
    cov_rows = {"var_Y_A": np.var(lab[:, a], ddof=1), "var_Y_B": np.var(lab[:, b], ddof=1), "cov_Y_A_Y_B": np.cov(lab[:, a], lab[:, b], ddof=1)[0, 1],
                "var_D": np.var(lab[:, a] - lab[:, b], ddof=1),
                "var_D_if_independent": np.var(lab[:, a], ddof=1) + np.var(lab[:, b], ddof=1),
                "var_R_pair_lambda_pair": np.var((lab[:, a] - lab[:, b]) - lam_p * (F[:, a] - F[:, b]), ddof=1),
                "theta_A": lab[:, a].mean(), "theta_B": lab[:, b].mean(), "delta": (lab[:, a] - lab[:, b]).mean(), "lambda_pair": lam_p}
    return {"summary": summ, "primary": prim, "relative": rel, "practical": pt, "pair_covariance": {k: float(v) for k, v in cov_rows.items()}}
