"""Write the two AuditBudget notebook SOURCES (unexecuted). Execution is separate: scripts/run_notebooks.py."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
KERNEL = {"display_name": "Python 3.12 (AuditBudget .venv)", "language": "python", "name": "python3"}

STYLE = '''
import matplotlib as mpl
import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, INK2, GRID, SURF, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#55544f", "#e4e3df", "#fcfcfb", "#8a8984"
mpl.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 100, "axes.axisbelow": True})
'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def setup_cell():
    return code('''
import hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)

ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
sys.path.insert(0, str(ROOT / "src"))
TABLES = ROOT / "reports" / "tables"
print("python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__)
''' + STYLE)


def notebook_1():
    c = [md("""
# AuditBudget 01 · Review-budget decision from the frozen benchmark outputs

**Benchmark replay using previously released RAGTruth reference annotations; no live human review or production
monitoring.** This notebook reads the frozen aggregate tables written by the locked replay
(`reports/tables/*.csv`). It retrains nothing, selects nothing and reads no row-level data.

**Question.** For the 2,700 official-test responses (450 sources × 6 historical generators), does correcting a
fixed, calibrated violation-probability average with a random sample of reviewed sources estimate the
annotated grounding-violation rate more precisely than reviewing a random sample alone — and are its intervals
trustworthy at each review budget?
"""), setup_cell(),
         md("## 1 · Provenance: the tables this notebook reads"),
         code('''
files = ["replay_summary.csv", "primary_comparisons.csv", "test_classifier_metrics.csv", "practical_target.csv", "relative_reductions.csv"]
lock = json.loads((ROOT / "manifests" / "lock_manifest.json").read_text())
run = json.loads((ROOT / "evidence" / "replay_run_manifest.json").read_text())
print("lock created", lock["created_utc"], "| replay R =", run["R"], "| records", f"{run['records']:,}")
for f in files:
    print(f"{f:32s} sha256 {hashlib.sha256((TABLES / f).read_bytes()).hexdigest()[:16]}…")
summary = pd.read_csv(TABLES / "replay_summary.csv")
primary = pd.read_csv(TABLES / "primary_comparisons.csv")
'''),
         md("""
## 2 · The registered answer: two primary comparisons

The decision rule was fixed before any test label was read: claim a useful precision improvement at a budget only if
the **97.5% Monte Carlo interval** for the mean squared-error difference (human-only minus assisted) is above zero
**and** the assisted method's nominal 95% intervals cover at least 93% of the time (Wilson lower bound ≥ 0.93 too).
The 97.5% comparison interval describes replay randomness on this fixed benchmark; it is a different object from
the 95% review-sampling intervals an analyst would report.
"""),
         code('''
cols = ["groups", "labels_revealed", "mean_d", "lo_975", "hi_975", "exact_design_mse_difference", "rmse_human", "rmse_shrinkage",
        "coverage_human", "coverage_shrinkage", "coverage_shrinkage_wilson_lo", "claim_eligible"]
primary[cols].round(5)
'''),
         md("### Reconcile one headline from the summary table (independent recomputation)"),
         code('''
for n in (64, 128):
    h = summary.query("target == 'global' and design == 'SRS' and groups == @n and method == 'human_only'").iloc[0]
    s = summary.query("target == 'global' and design == 'SRS' and groups == @n and method == 'fixed_shrinkage'").iloc[0]
    p = primary.query("groups == @n").iloc[0]
    # mean of e_h^2 - e_s^2 equals MSE_h - MSE_s because the repetitions are paired
    assert abs((h.mse - s.mse) - p.mean_d) < 1e-12, n
    # exact design MSE difference equals the difference of exact SRS variances (both estimators unbiased)
    assert abs((h.exact_design_variance - s.exact_design_variance) - p.exact_design_mse_difference) < 1e-15, n
    print(f"n={n}: MSE human {h.mse:.6f} − assisted {s.mse:.6f} = {p.mean_d:.6f} (table) ; exact {p.exact_design_mse_difference:.6f}; "
          f"RMSE {h.rmse:.4f} → {s.rmse:.4f}")
'''),
         md("## 3 · Every registered budget, both designs"),
         code('''
g = summary.query("target == 'global' and method in ['human_only', 'fixed_shrinkage'] and groups < 450")
view = g[["design", "groups", "labels_revealed_per_review", "method", "bias", "rmse", "rmse_mcse", "coverage", "coverage_wilson_lo",
          "coverage_wilson_hi", "mean_raw_width", "zero_sample_variance_rate", "empty_domain_interval_rate", "coverage_rule_pass"]]
view.round(4)
'''),
         code('''
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for design, ls in (("SRS", "-"), ("STRAT", "--")):
    for meth, col, mk in (("human_only", ORANGE, "s"), ("fixed_shrinkage", BLUE, "o")):
        d = g.query("design == @design and method == @meth").sort_values("groups")
        axes[0].plot(d.groups, d.rmse, color=col, ls=ls, marker=mk, label=f"{meth} · {design}")
        axes[1].plot(d.groups, d.coverage, color=col, ls=ls, marker=mk)
for ax in axes:
    ax.set_xscale("log", base=2); ax.set_xticks([16, 32, 64, 128, 256]); ax.set_xticklabels(["16", "32", "64", "128", "256"]); ax.minorticks_off()
    ax.set_xlabel("source groups reviewed (×6 response labels)")
axes[0].set_title("RMSE of the rate estimate"); axes[0].legend(fontsize=8)
axes[1].axhline(0.95, color=INK2, lw=1); axes[1].axhline(0.93, color=MUTED, ls=":"); axes[1].set_title("Nominal 95% interval coverage")
plt.tight_layout(); plt.show()
'''),
         md("## 4 · Why: residual variance, not probability calibration, drives precision"),
         code('''
rv = pd.read_csv(TABLES / "test_residual_variance.csv").query("score == 'p_sigmoid' and target == 'global'")
print(rv[["lambda", "residual_variance", "ratio_to_lambda0"]].round(5).to_string(index=False))
ratio = rv[rv["lambda"] == rv["frozen_lambda"]].ratio_to_lambda0.iloc[0]
print(f"\\nExact SRS variance ratio (assisted ÷ human-only) = {ratio:.3f} at every non-census budget: the factor (1 − n/N)/n cancels.")
'''),
         md("## 5 · What changes the decision: sensitivities and failure controls"),
         code('''
rel = pd.read_csv(TABLES / "relative_reductions.csv").query("design == 'SRS' and groups == 64")
rel[["target", "alternative", "mse_ratio", "mse_ratio_lo", "mse_ratio_hi"]].round(3)
'''),
         code('''
pt = pd.read_csv(TABLES / "practical_target.csv")
pt[["design", "method", "first_passing_groups", "first_passing_labels", "rmse_at_first_pass"]]
'''),
         md("""
## 6 · Recommendation and its limits

The cell below prints the registered claim text for each primary budget. Whatever it says, the scope is fixed: this
is a **benchmark replay with existing annotations** on one historical corpus. Label counts are not annotation hours or
dollars; the intervals do not cover annotator disagreement; and nothing here establishes how the surrogate would
transfer to current models, other tasks or a production review queue.
"""),
         code('''
for r in primary.itertuples():
    print(f"n = {r.groups} groups ({r.labels_revealed} labels): {r.claim_text}")
''')]
    nb = nbf.v4.new_notebook(cells=c, metadata={"kernelspec": KERNEL, "language_info": {"name": "python"}})
    nbf.write(nb, NB / "01_review_budget_decision.ipynb")


def notebook_2():
    c = [md("""
# AuditBudget 02 · The difference estimator, the review gateway and how they fail

**Everything above section 7 uses SYNTHETIC populations with known answers, not RAGTruth.** The cells call the
project's actual functions (`auditbudget.estimators`, `auditbudget.sampling`, `auditbudget.review`). Section 7
then points to the registered benchmark results, which are a **benchmark replay using previously released reference
annotations; no live human review or production monitoring**.
"""), setup_cell(),
         code('''
import itertools
from auditbudget.estimators import srs_difference, stratified_difference, exact_srs_variance, serfling_radius, FixedScores, estimate_srs, EstimatorInputError
from auditbudget.sampling import SRSDesign, rng_for, proportional_allocation
from auditbudget.review import ReviewGateway, UnrevealedAccessError
from auditbudget.validation import enumerate_srs, synthetic_population, invalid_response_iid_variance
'''),
         md("""
## 1 · SYNTHETIC: the estimator and its exact behaviour on a tiny population

Eight sources, six responses each. Y_g is the source's share of violating responses (a multiple of 1/6, not a
Bernoulli outcome); F_g is a fixed, imperfect predicted share. With residual R_g = Y_g − λF_g, the estimate is
λ·mean_U(F) + mean_S(R). Because every source has inclusion probability n/N, the estimate is unbiased for any fixed λ,
and its variance is (1 − n/N)·S²_R/n with N−1 / n−1 divisors. Enumerating all C(8, 3) = 56 samples checks this exactly.
"""),
         code('''
rng = np.random.default_rng(3)
Y = rng.integers(0, 7, 8) / 6                       # SYNTHETIC source means
F = np.clip(Y + rng.normal(0, 0.15, 8), 0, 1)        # SYNTHETIC fixed predictions
rows = [enumerate_srs(Y, F, 3, lam) for lam in (0.0, 0.5, 1.0)]
pd.DataFrame(rows)[["lambda", "samples", "theta", "design_bias", "enumerated_variance", "formula_variance", "mean_estimated_variance"]]
'''),
         md("## 2 · SYNTHETIC identities: λ = 0, constant scores, a perfect predictor, the census"),
         code('''
S = [0, 3, 6]
print("λ=0 equals the reviewed-sample mean:", srs_difference(Y[S], F[S], F.mean(), 8, 0.0).estimate, "=", Y[S].mean())
print("constant score cancels at any λ:", [round(srs_difference(Y[S], np.full(3, .4), .4, 8, lam).estimate, 12) for lam in (.25, .5, 1)])
perfect = srs_difference(Y[S], Y[S], Y.mean(), 8, 1.0)
print("perfect predictor, λ=1:", perfect.estimate, "=", Y.mean(), "| zero sample variance flagged:", perfect.zero_sample_variance)
census = srs_difference(Y, F, F.mean(), 8, 0.5)
print("census:", census.estimate, "variance", census.variance, "point interval", (census.lo_raw, census.hi_raw))
'''),
         md("""
## 3 · SYNTHETIC: the review gateway exposes only sampled labels

The evaluator holds the full reference labels. Estimators receive a `RevealedSample` issued by the gateway for exactly
the sampled sources. Asking for an unsampled source fails, and so does handing an estimator the full label array.
"""),
         code('''
pop = synthetic_population("good_score", np.random.default_rng(11), N_per_task=20)     # SYNTHETIC: 60 sources x 6
gw = ReviewGateway(pop["labels"], pop["labels"], np.ones_like(pop["labels"]), pop["strata"])
sample = SRSDesign(60, 8).draw(rng_for("SRS", 8, 0))
gw.register_sample(sample)
revealed = gw.reveal(sample)
print("sampled sources:", sample.tolist(), "| labels revealed:", revealed.labels_revealed)
unsampled = int(np.setdiff1d(np.arange(60), sample)[0])
try:
    gw.reveal([unsampled])
except UnrevealedAccessError as exc:
    print("request for unsampled source", unsampled, "->", type(exc).__name__ + ":", exc)
try:
    estimate_srs(pop["labels"], FixedScores(pop["scores"]), 1.0)
except EstimatorInputError as exc:
    print("full label array passed to estimator ->", type(exc).__name__ + ":", exc)
e = estimate_srs(revealed, FixedScores(pop["scores"]), 1.0)
print(f"estimate from the revealed sample: {e.estimate:.4f}  (95% t interval {e.lo_raw:.4f} to {e.hi_raw:.4f})")
'''),
         md("""
## 4 · SYNTHETIC: pairing keeps the covariance

For a paired generator difference, review the same sources for both generators and work with D_g = Y_gA − Y_gB.
Var(D) = Var(Y_A) + Var(Y_B) − 2 Cov(Y_A, Y_B): when the same hard contexts trip both generators, the covariance is
positive and subtracting two independent intervals would be far too wide.
"""),
         code('''
a = np.array([1, 1, 0, 1, 0, 0, 1, 1, 0, 1.0]); b = np.array([1, 1, 0, 1, 0, 1, 1, 0, 0, 1.0])   # SYNTHETIC
n, N = 4, 10
paired = (1 - n / N) * np.var(a - b, ddof=1) / n
indep = (1 - n / N) * (np.var(a, ddof=1) + np.var(b, ddof=1)) / n
r = enumerate_srs(a - b, np.zeros(N), n, 0.0, domain=(-1, 1))
print(f"enumerated variance {r['enumerated_variance']:.5f} = paired formula {paired:.5f};  independent-subtraction variance {indep:.5f}")
'''),
         md("""
## 5 · SYNTHETIC: when assistance hurts — weak, constant and inverted scores

Unbiasedness never depends on the scores being good; precision does. 2,000 registered draws per scenario.
"""),
         code('''
rows = []
for scen in ("good_score", "weak_noisy", "constant", "inverted"):
    p = synthetic_population(scen, np.random.default_rng(5))                 # SYNTHETIC
    Yg, Fg = p["labels"].mean(1), p["scores"].mean(1)
    for lam in (0.0, 1.0):
        est = [srs_difference(Yg[s], Fg[s], Fg.mean(), 450, lam).estimate
               for s in (SRSDesign(450, 64).draw(rng_for("SRS", 64, r, master=7)) for r in range(2000))]
        rows.append({"scenario": scen, "lambda": lam, "bias": np.mean(est) - Yg.mean(), "rmse": np.sqrt(np.mean((np.array(est) - Yg.mean()) ** 2)),
                     "exact_sd": np.sqrt(exact_srs_variance(Yg, Fg, lam, 64))})
pd.DataFrame(rows).round(4)
'''),
         md("""
## 6 · SYNTHETIC INVALID negative control: treating six labels as independent

When the six responses of a source share their label, the 6n labels carry the information of n sources. The
**invalid** response-iid variance below is about six times too small and its intervals under-cover. It is shown only to
explain the mechanism; it is not one of the valid methods.
"""),
         code('''
p = synthetic_population("clustered_identical", np.random.default_rng(4))      # SYNTHETIC
L = p["labels"]; theta = L.mean(); cov_valid = cov_iid = 0
for r in range(2000):
    s = SRSDesign(450, 32).draw(rng_for("SRS", 32, r, master=9))
    v = srs_difference(L[s].mean(1), np.zeros(32), 0.0, 450, 0.0); cov_valid += v.covers(theta)
    m, var_iid = invalid_response_iid_variance(L[s], 450); h = 1.96 * np.sqrt(var_iid); cov_iid += (m - h) <= theta <= (m + h)
print(f"source-level SRS interval coverage {cov_valid / 2000:.3f}  |  INVALID response-iid interval coverage {cov_iid / 2000:.3f}")
print("budget-invariant exact SRS variance ratio:", {n: round(exact_srs_variance(L.mean(1), p["scores"].mean(1), 1.0, n) / exact_srs_variance(L.mean(1), p["scores"].mean(1), 0.0, n), 6) for n in (16, 64, 256)})
'''),
         md("""
## 7 · Connecting to the registered benchmark results (historical benchmark replay, not synthetic)

The same functions, applied to the frozen official-test population after the lock, produced the tables below.
"""),
         code('''
summary = pd.read_csv(TABLES / "replay_summary.csv")
summary.query("target == 'global' and design == 'SRS' and method in ['human_only', 'fixed_shrinkage', 'inverted_score_lambda1', 'constant_score_lambda1'] and groups in [16, 64, 128]")[
    ["groups", "method", "rmse", "coverage", "coverage_wilson_lo", "mean_raw_width", "serfling_coverage"]].round(4)
''')]
    nb = nbf.v4.new_notebook(cells=c, metadata={"kernelspec": KERNEL, "language_info": {"name": "python"}})
    nbf.write(nb, NB / "02_difference_estimator_walkthrough.ipynb")


if __name__ == "__main__":
    NB.mkdir(exist_ok=True)
    notebook_1()
    notebook_2()
    print("notebook sources written")
