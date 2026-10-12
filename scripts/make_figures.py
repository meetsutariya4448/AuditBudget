"""Six registered scientific figures (SVG + PNG) and their tidy source tables, from reports/tables only."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from auditbudget.utils import FIGURES, TABLES  # noqa: E402

# validated categorical slots (dataviz validator: light surface, adjacent CVD dE >= 9.2); identity also by marker/line style
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF, MUTED = "#1d1d1b", "#55544f", "#e4e3df", "#fcfcfb", "#8a8984"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "legend.frameon": False, "axes.axisbelow": True, "svg.fonttype": "path",
                     "font.family": "DejaVu Sans", "svg.hashsalt": "auditbudget"})
BUDGETS = [16, 32, 64, 128, 256]
METHOD_STYLE = {"human_only": ("Human-only (λ=0)", ORANGE, "s", "-"), "fixed_shrinkage": ("Prediction-assisted, fixed λ", BLUE, "o", "-"),
                "pair_human_only": ("Human-only (λ=0)", ORANGE, "s", "-"), "pair_fixed_shrinkage": ("Prediction-assisted, fixed λ", BLUE, "o", "-")}


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.svg", metadata={"Date": None})
    fig.savefig(FIGURES / f"{name}.png", dpi=160, metadata={"Software": None})
    plt.close(fig)


def budget_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUDGETS)
    ax.set_xticklabels([f"{n}\n({6 * n})" for n in BUDGETS])
    ax.set_xlabel("Source groups reviewed (response labels revealed)")
    ax.minorticks_off()


def fig1():
    sc = pd.read_csv(TABLES / "split_counts.csv")
    lc = pd.read_csv(TABLES / "label_crosstab.csv")
    test = lc[lc.split == "test"].assign(rate=lambda d: d.primary_positive / d.n)
    gens = ["gpt-4-0613", "gpt-3.5-turbo-0613", "mistral-7B-instruct", "llama-2-7b-chat", "llama-2-13b-chat", "llama-2-70b-chat"]
    tasks = ["Data2txt", "QA", "Summary"]
    rows = [{"panel": "A_partition_sources", "partition": r.partition, "task_type": t, "value": int(getattr(r, t))} for r in sc.itertuples() for t in tasks]
    rows += [{"panel": "B_test_span_positive_rate", "task_type": r.task_type, "generator": r.model, "value": r.rate, "n": r.n,
              "positives": r.primary_positive} for r in test.itertuples()]
    pd.DataFrame(rows).to_csv(TABLES / "figure_1_benchmark.csv", index=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
    parts = ["fit", "tune", "calibration", "purged", "test"]
    left = np.zeros(len(parts))
    for t, col in zip(tasks, (BLUE, ORANGE, AQUA)):
        vals = np.array([int(sc.loc[sc.partition == p, t].iloc[0]) for p in parts])
        a.barh(parts, vals, left=left, color=col, edgecolor=SURF, linewidth=2, label=t, height=0.62)
        left += vals
    for i, p in enumerate(parts):
        a.text(left[i] + 15, i, f"{int(left[i]):,} sources · {int(left[i]) * 6:,} responses", va="center", fontsize=8.5, color=INK)
    a.invert_yaxis()
    a.set_xlim(0, 2900)
    a.set_title("A · Content-aware partitions (six responses per source)")
    a.set_xlabel("Sources")
    a.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8.5)
    a.grid(axis="y", visible=False)
    mat = np.array([[test[(test.task_type == t) & (test.model == g)].rate.iloc[0] for g in gens] for t in tasks])
    im = b.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(3):
        for j in range(6):
            b.text(j, i, f"{100 * mat[i, j]:.0f}%", ha="center", va="center", fontsize=8.5, color="white" if mat[i, j] > 0.55 else INK)
    b.set_xticks(range(6))
    b.set_xticklabels([g.replace("-chat", "").replace("-instruct", "").replace("-0613", "") for g in gens], rotation=25, ha="right", fontsize=8.5)
    b.set_yticks(range(3))
    b.set_yticklabels(tasks)
    b.grid(False)
    b.set_title("B · Test population: share of responses with any span")
    fig.colorbar(im, ax=b, fraction=0.03, pad=0.02).set_label("Span-positive share")
    fig.text(0.01, 0.005, "Official test = 450 sources × 6 generators = 2,700 responses, all quality categories. Content audit: 1 exact duplicate pair (train, kept atomic); "
             "0 development sources purged for links to test.", fontsize=7.8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "01_benchmark")


def fig2():
    m = pd.read_csv(TABLES / "test_classifier_metrics.csv")
    rel = pd.read_csv(TABLES / "test_reliability.csv")
    names = {"p_sigmoid": "Selected logistic, sigmoid (primary)", "p_raw": "Selected logistic, raw", "p_isotonic": "Selected logistic, isotonic",
             "p_ablation": "No generator ID, sigmoid", "p_cell_prior": "Task × generator prior", "p_overall_prior": "Overall prior", "p_hhem": "HHEM challenger, sigmoid"}
    o = m[(m.slice == "all") & m.model_variant.isin(names)].copy()
    o["label"] = o.model_variant.map(names)
    o = o.sort_values("log_loss")
    show = ["p_sigmoid", "p_raw", "p_cell_prior"] + (["p_hhem"] if "p_hhem" in set(rel.model_variant) else [])
    r = rel[rel.model_variant.isin(show)]
    pd.concat([o[["model_variant", "label", "log_loss", "log_loss_lo", "log_loss_hi", "brier", "brier_lo", "brier_hi", "average_precision", "prevalence", "ece", "cal_slope"]].assign(panel="B_scores"),
               r.assign(panel="A_reliability")]).to_csv(TABLES / "figure_2_prediction.csv", index=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.1), gridspec_kw={"width_ratios": [1, 1.15]})
    a.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    sty = {"p_sigmoid": (BLUE, "o", "-"), "p_raw": (BLUE, "o", ":"), "p_cell_prior": (ORANGE, "s", "-"), "p_hhem": (AQUA, "^", "-")}
    for v in show:
        d = r[(r.model_variant == v) & (r["count"] > 0)]
        col, mk, ls = sty[v]
        a.plot(d.mean_predicted, d.observed_rate, color=col, ls=ls, lw=1.6, marker=mk, ms=4.5, label=names[v], mec=SURF)
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)
    a.set_xlabel("Mean predicted probability (10 equal-width bins)")
    a.set_ylabel("Observed span-positive share")
    a.set_title("A · Test reliability (2,700 responses)")
    a.legend(fontsize=8, loc="upper left")
    y = np.arange(len(o))
    b.errorbar(o.log_loss, y, xerr=[o.log_loss - o.log_loss_lo, o.log_loss_hi - o.log_loss], fmt="o", color=BLUE, ecolor=BLUE, capsize=0, lw=2, ms=6, mec=SURF)
    for yi, rr in zip(y, o.itertuples()):
        b.text(rr.log_loss_hi + 0.006, yi, f"{rr.log_loss:.3f}  (Brier {rr.brier:.3f}, AP {rr.average_precision:.3f})", va="center", fontsize=8, color=INK)
    b.set_yticks(y)
    b.set_yticklabels(o.label, fontsize=8.5)
    b.invert_yaxis()
    b.set_xlim(o.log_loss_lo.min() - 0.02, o.log_loss_hi.max() + 0.21)
    b.set_xlabel("Log loss, lower is better")
    b.set_title("B · Test log loss (95% whole-source bootstrap)")
    b.grid(axis="y", visible=False)
    fig.text(0.01, 0.005, f"Prevalence {o.prevalence.iloc[0]:.3f}. Calibration map and model fixed before the test labels were read; no test-time recalibration.",
             fontsize=7.8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "02_prediction_calibration")


def _summary():
    return pd.read_csv(TABLES / "replay_summary.csv")


def fig3():
    s = _summary()
    d = s[(s.target == "global") & s.method.isin(["human_only", "fixed_shrinkage"]) & s.groups.isin(BUDGETS)]
    d[["design", "method", "groups", "labels_revealed_per_review", "R", "bias", "bias_mcse", "rmse", "rmse_mcse"]].to_csv(TABLES / "figure_3_error_budget.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.0), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    axes[0, 1].sharey(axes[0, 0])
    axes[1, 1].sharey(axes[1, 0])
    for j, design in enumerate(["SRS", "STRAT"]):
        ax, bx = axes[0, j], axes[1, j]
        for meth in ["human_only", "fixed_shrinkage"]:
            g = d[(d.design == design) & (d.method == meth)].sort_values("groups")
            lab, col, mk, ls = METHOD_STYLE[meth]
            ax.errorbar(g.groups, g.rmse, yerr=2 * g.rmse_mcse, color=col, marker=mk, ls=ls, lw=1.8, ms=6, mec=SURF, capsize=0, label=lab)
            bx.errorbar(g.groups, g.bias, yerr=2 * g.bias_mcse, color=col, marker=mk, ls="none", ms=5, mec=SURF, capsize=0)
            last = g.iloc[-1]
            ax.annotate(f"{last.rmse:.4f}", (last.groups, last.rmse), xytext=(6, 5 if meth == "human_only" else -6), textcoords="offset points", fontsize=8, color=INK, va="center")
        ax.axhline(0.03, color=MUTED, ls=":", lw=1)
        ax.text(16, 0.031, "practical target RMSE 0.03", fontsize=7.5, color=INK2)
        ax.set_title(f"{'A' if j == 0 else 'B'} · {'Simple random sample' if design == 'SRS' else 'Task-stratified sample'}: RMSE (same y-axis)")
        ax.set_ylabel("RMSE of the rate estimate")
        bx.axhline(0, color=INK2, lw=1)
        bx.set_ylabel("Bias ± 2 MCSE")
        budget_axis(bx)
        ax.set_ylim(bottom=0)
    axes[0, 0].legend(fontsize=8.5)
    fig.text(0.01, 0.005, "Target: share of the 2,700 official-test responses with any annotated span. 2,000 repetitions per point; error bars ± 2 Monte Carlo SE. "
             "Same sampled sources for both methods in each repetition.", fontsize=7.8, color=INK2)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    save(fig, "03_error_vs_budget")


def fig4():
    s = _summary()
    d = s[(s.target == "global") & s.method.isin(["human_only", "fixed_shrinkage"]) & s.groups.isin(BUDGETS)]
    d[["design", "method", "groups", "R", "coverage", "coverage_wilson_lo", "coverage_wilson_hi", "coverage_rule_pass", "undercoverage_evidence",
       "zero_sample_variance_rate", "empty_domain_interval_rate", "out_of_domain_estimate_rate"]].to_csv(TABLES / "figure_4_coverage.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    for ax, design in zip(axes, ["SRS", "STRAT"]):
        ax.axhspan(0.93, 0.95, color="#f1efe9", zorder=0)
        ax.axhline(0.95, color=INK2, lw=1)
        ax.axhline(0.93, color=MUTED, lw=1, ls="--")
        for k, meth in enumerate(["human_only", "fixed_shrinkage"]):
            g = d[(d.design == design) & (d.method == meth)].sort_values("groups")
            lab, col, mk, ls = METHOD_STYLE[meth]
            x = g.groups * (0.94 if k == 0 else 1.06)
            ax.errorbar(x, g.coverage, yerr=[g.coverage - g.coverage_wilson_lo, g.coverage_wilson_hi - g.coverage], color=col, marker=mk, ls=ls, lw=1.6,
                        ms=6, mec=SURF, capsize=0, label=lab)
            for xi, rr in zip(x, g.itertuples()):
                if rr.zero_sample_variance_rate > 0 or rr.empty_domain_interval_rate > 0:
                    ax.annotate(f"zero-var {100 * rr.zero_sample_variance_rate:.1f}%", (xi, rr.coverage_wilson_lo), xytext=(0, -12), textcoords="offset points",
                                fontsize=7, color=INK2, ha="center")
        budget_axis(ax)
        ax.set_title(f"{'A' if design == 'SRS' else 'B'} · {'SRS' if design == 'SRS' else 'Task-stratified'}: nominal 95% interval coverage")
        ax.text(15.2, 0.9512, "nominal 0.95", fontsize=7.5, color=INK2, ha="left")
        ax.text(300, 0.9265, "adequacy floor 0.93", fontsize=7.5, color=INK2, ha="right")
    axes[0].set_ylabel("Empirical coverage (95% Wilson MC interval)")
    lo = float(d.coverage_wilson_lo.min()) - 0.012
    axes[0].set_ylim(lo, 0.985)
    axes[0].legend(fontsize=8.5, loc="lower right")
    fig.text(0.01, 0.005, "Approximate t intervals (SRS df n−1; stratified Satterthwaite df). Coverage is measured over 2,000 replay draws of this fixed benchmark, "
             "not guaranteed.", fontsize=7.8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "04_interval_coverage")


def fig5():
    s = _summary()
    d = s[(s.target == "global") & s.method.isin(["human_only", "fixed_shrinkage"]) & s.groups.isin(BUDGETS)].copy()
    ratio = d.pivot_table(index=["design", "groups"], columns="method", values="exact_design_variance").reset_index()
    ratio["exact_variance_ratio"] = ratio.fixed_shrinkage / ratio.human_only
    out = pd.concat([d[["design", "method", "groups", "mean_raw_width", "raw_width_mcse", "mean_domain_width", "serfling_mean_width"]].assign(panel="A_width"),
                     ratio[["design", "groups", "exact_variance_ratio"]].assign(panel="B_exact_ratio")])
    out.to_csv(TABLES / "figure_5_width_design.csv", index=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for meth in ["human_only", "fixed_shrinkage"]:
        for design, ls in (("SRS", "-"), ("STRAT", "--")):
            g = d[(d.design == design) & (d.method == meth)].sort_values("groups")
            lab, col, mk, _ = METHOD_STYLE[meth]
            a.plot(g.groups, g.mean_raw_width, color=col, marker=mk, ls=ls, lw=1.6, ms=5.5, mec=SURF, label=f"{lab} · {'SRS' if design == 'SRS' else 'stratified'}")
    budget_axis(a)
    a.set_yscale("log")
    a.set_yticks([0.03, 0.05, 0.1, 0.2, 0.3])
    a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_ylabel("Mean 95% interval width (log scale)")
    a.set_title("A · Interval width by method and design")
    a.legend(fontsize=7.8)
    for k, (design, col) in enumerate((("SRS", INK2), ("STRAT", AQUA))):
        g = ratio[ratio.design == design].sort_values("groups")
        x = np.arange(len(g)) + (k - 0.5) * 0.36
        b.bar(x, g.exact_variance_ratio, width=0.34, color=col, edgecolor=SURF, linewidth=2, label="SRS" if design == "SRS" else "Task-stratified")
        for xi, v in zip(x, g.exact_variance_ratio):
            b.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=7.8, color=INK)
    b.axhline(1, color=INK2, lw=1)
    b.set_xticks(np.arange(len(BUDGETS)))
    b.set_xticklabels([str(n) for n in BUDGETS])
    b.set_xlabel("Source groups reviewed")
    b.set_ylabel("Exact design variance: assisted ÷ human-only")
    b.set_title("B · Exact variance ratio, assisted ÷ human-only")
    b.legend(fontsize=8.5, ncol=2, loc="upper left")
    b.grid(axis="x", visible=False)
    b.set_ylim(0, 1.25)
    fig.text(0.01, 0.005, "SRS ratio is identical at every budget because (1 − n/N)/n cancels. Exact ratios use the full fixed population inside the evaluator only; they never selected scores or coefficients.", fontsize=7.8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "05_width_precision_design")


def fig6():
    s = _summary()
    rel = pd.read_csv(TABLES / "relative_reductions.csv")
    pair = s[(s.target == "pair") & s.method.isin(["pair_human_only", "pair_fixed_shrinkage"]) & (s.design == "SRS") & s.groups.isin(BUDGETS)]
    labels = {"basic_assisted": "Basic assisted (λ=1)", "fixed_shrinkage": "Fixed shrinkage (primary)", "constant_score_lambda1": "Constant score, λ=1",
              "inverted_score_lambda1": "Inverted score 1−F, λ=1", "raw_score_selected_lambda": "Raw (uncalibrated) scores",
              "isotonic_selected_lambda": "Isotonic calibration", "ablation_no_generator_selected_lambda": "No generator-ID features",
              "hhem_challenger_selected_lambda": "HHEM challenger (secondary)", "nonimplicit_fixed_shrinkage": "Non-implicit labels",
              "weighted_good_fixed_shrinkage": "Good-quality weighted target", "pair_fixed_shrinkage": "Pair target (A − B)"}
    r = rel[(rel.design == "SRS") & (rel.groups == 64) & rel.alternative.isin(labels)].copy()
    r["label"] = r.alternative.map(labels)
    r = r.drop_duplicates("alternative").sort_values("mse_ratio")
    pd.concat([pair[["method", "groups", "rmse", "rmse_mcse", "coverage", "coverage_wilson_lo", "coverage_wilson_hi"]].assign(panel="A_pair"),
               r[["alternative", "label", "reference", "mse_ratio", "mse_ratio_lo", "mse_ratio_hi"]].assign(panel="B_sensitivity_n64_SRS")]).to_csv(
        TABLES / "figure_6_pair_failures.csv", index=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
    for meth in ["pair_human_only", "pair_fixed_shrinkage"]:
        g = pair[pair.method == meth].sort_values("groups")
        lab, col, mk, ls = METHOD_STYLE[meth]
        a.errorbar(g.groups, g.rmse, yerr=2 * g.rmse_mcse, color=col, marker=mk, ls=ls, lw=1.8, ms=6, mec=SURF, label=lab)
        for rr in g.itertuples():
            a.annotate(f"{100 * rr.coverage:.1f}%", (rr.groups, rr.rmse), xytext=(0, 7 if meth.endswith("only") else -12), textcoords="offset points",
                       fontsize=7, color=INK2, ha="center")
    budget_axis(a)
    a.set_ylim(bottom=0)
    a.set_ylabel("RMSE of the paired difference")
    a.set_title("A · Pair: gpt-4 − llama-2-7b (SRS; labels = coverage)")
    a.legend(fontsize=8.5)
    y = np.arange(len(r))
    worse = r.mse_ratio > 1
    for yi, rr, w in zip(y, r.itertuples(), worse):
        col = ORANGE if w else BLUE
        b.plot([rr.mse_ratio_lo, rr.mse_ratio_hi], [yi, yi], color=col, lw=2.2)
        b.plot(rr.mse_ratio, yi, "o" if not w else "s", color=col, ms=6, mec=SURF)
        b.text(rr.mse_ratio_hi * 1.04, yi, f"{rr.mse_ratio:.2f}", va="center", fontsize=8, color=INK)
    b.axvline(1, color=INK2, lw=1)
    b.set_xscale("log")
    b.set_xticks([0.3, 0.5, 1, 2, 3])
    b.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    b.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.set_yticks(y)
    b.set_yticklabels(r.label, fontsize=8.3)
    b.invert_yaxis()
    b.set_xlabel("MSE ÷ human-only MSE, 64 groups, SRS (log; 95% bootstrap)")
    b.set_title("B · Sensitivities and failure controls")
    b.grid(axis="y", visible=False)
    fig.text(0.01, 0.005, "Ratios < 1 favour the alternative over human-only sampling of the same target. Squares mark variance inflation (ratio > 1). "
             "Secondary, exploratory comparisons.", fontsize=7.8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "06_pair_and_failures")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f()
        print("wrote", f.__name__)
