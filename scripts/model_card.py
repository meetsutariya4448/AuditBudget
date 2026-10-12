"""Generate reports/tables/feature_summary.csv and reports/model_card.md from recorded tables (no refitting)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from auditbudget.utils import CONFIGS, MANIFESTS, MODELS_DIR, REPORTS, TABLES, read_json  # noqa: E402


def f(x, d=4):
    return "NA" if pd.isna(x) else f"{x:.{d}f}"


def main() -> int:
    sel = read_json(CONFIGS / "selected_method.json")
    split = read_json(MANIFESTS / "split_manifest.json")
    ms = pd.read_csv(TABLES / "model_selection.csv")
    dc = pd.read_csv(TABLES / "development_calibration.csv")
    lam = pd.read_csv(TABLES / "lambda_selection.csv")

    rows = []
    for p in sorted((MODELS_DIR / "candidates").glob("*.joblib")):
        c = joblib.load(p)
        d = {"config_id": c.config_id, "family": c.family, "n_features": c.n_features, "include_generator": c.include_generator}
        if c.builder is not None:
            d.update({k: v for k, v in c.builder.describe().items() if k.endswith("_size") or k == "fit_source_sha256"})
        rows.append(d)
    fs = pd.DataFrame(rows)
    fs.to_csv(TABLES / "feature_summary.csv", index=False)

    s_row = ms[ms.selected].iloc[0]
    L = ["# Model card — AuditBudget grounding-violation surrogate", "",
         "Benchmark replay using previously released RAGTruth reference annotations. The surrogate is an auxiliary",
         "prediction for finite-population difference estimation; it is never treated as truth.", "",
         "## Intended use and target", "",
         "* Predicts the probability that a historical RAGTruth response carries **any annotated grounding-violation span**",
         "  (implicit_true included) given the supplied context, the response, the task and the historical generator ID.",
         "* Not a factuality detector, not a refusal/truncation detector, not validated for current models or other domains.", "",
         "## Data and partitions (official train only)", "",
         f"* Fit {split['counts_sources']['fit']} / tune {split['counts_sources']['tune']} / calibration {split['counts_sources']['calibration']} sources "
         f"(six responses each); {split['counts_sources']['purged']} development sources purged for content links to official test.",
         "* Content components (exact canonical text or 5-shingle Jaccard ≥ 0.90) are atomic; official test (450 sources) is untouched.", "",
         "## Features (contract AuditBudget-features-v1)", "",
         "* A: response word TF-IDF (1–2-grams, min_df 3, ≤32,000), task and generator indicators, log response length.",
         "* B: A + source TF-IDF (≤16,000), fit-only shared-vocabulary context/response cosine, token overlap, context length, length",
         "  ratio, absent-number fraction, absent-capitalized-token fraction, structured-field counts, question overlap.",
         "* HGB: the numeric features of B plus task/generator categorical codes.",
         "* Excluded: labels, spans, quality, temperature, dataset-of-origin tag, prompt text, IDs. All vocabularies/scalers fitted on fit sources only.", "",
         "## Registered selection (tune log loss; 12 configurations attempted, "
         f"{int((ms.status != 'success').sum())} failed)", "",
         "| Config | Family | Tune log loss | Tune Brier | Tune AP | Fit s | Peak extra RSS MiB | Converged |", "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in ms.itertuples():
        L.append(f"| {r.config_id}{' **(selected)**' if r.selected else ''} | {r.family} | {f(r.tune_log_loss)} | {f(r.tune_brier)} | "
                 f"{f(r.tune_average_precision)} | {r.fit_wall_seconds:.2f} | {r.fit_peak_extra_rss_mib:.1f} | {r.converged} |")
    L += ["", f"Tune prevalence {f(s_row.tune_prevalence)}. Selection: lowest tune log loss with 1e-4 tie tolerance and the registered",
          "simplicity order. Tune losses are reused development evidence and optimistic, not held-out results.", "",
          "## Calibration (dedicated calibration sources)", "",
          f"* Primary: sigmoid (Platt) on logit(raw p): slope a = {sel['primary_calibration']['a_slope']:.4f}, intercept b = "
          f"{sel['primary_calibration']['b_intercept']:.4f} (n = {sel['primary_calibration']['n']} responses). Base model fingerprint unchanged by calibration.",
          f"* Isotonic sensitivity attempted: {sel['isotonic_supported']} (support gate ≥200 sources, ≥250 positives, ≥250 negatives).", "",
          "| Score | Evaluated on | Log loss | Brier | AP | ECE | Cal. intercept | Cal. slope |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in dc[dc.evaluated_on.isin(["calibration_oof", "tune"])].itertuples():
        L.append(f"| {r.score} | {r.evaluated_on} | {f(r.log_loss)} | {f(r.brier)} | {f(r.average_precision)} | {f(r.ece)} | {f(r.cal_intercept)} | {f(r.cal_slope)} |")
    L += ["", "Sigmoid calibration did not improve tune log loss relative to the raw scores; this is reported, not repaired.", "",
          "## Fixed coefficients (tune residual variance, frozen before test)", "",
          f"* λ_global = {sel['lambda_global']}, λ_pair = {sel['lambda_pair']} (grid 0–1 by 0.25, ties → smaller).", ""]
    g = lam[(lam.score == "sigmoid")].rename(columns={"lambda": "lam"})
    L += ["| Target | λ | Tune residual variance | Selected |", "|---|---:|---:|---|"]
    for r in g.itertuples():
        L.append(f"| {r.target} | {r.lam} | {r.residual_variance:.6f} | {r.selected} |")
    L += ["", f"Generator-ID ablation (same hyperparameters, no generator features): tune log loss "
          f"{f(dc[dc.score == 'ablation_no_generator_sigmoid'].log_loss.iloc[0])}; λ_global {sel['sensitivity_lambdas']['ablation_global']}, "
          f"λ_pair {sel['sensitivity_lambdas']['ablation_pair']}.", ""]
    test_path = TABLES / "test_classifier_metrics.csv"
    if test_path.exists():
        t = pd.read_csv(test_path)
        o = t[(t.slice == "overall")]
        L += ["## Official-test evaluation (after the committed lock)", "",
              "| Model | Log loss [95% source bootstrap] | Brier | AP | Prevalence | ECE | Cal. slope |", "|---|---|---:|---:|---:|---:|---:|"]
        for r in o.itertuples():
            L.append(f"| {r.model_variant} | {f(r.log_loss)} [{f(r.log_loss_lo)}, {f(r.log_loss_hi)}] | {f(r.brier)} | {f(r.average_precision)} | "
                     f"{f(r.prevalence)} | {f(r.ece)} | {f(r.cal_slope)} |")
        L += ["", "Task and generator slices: `reports/tables/test_classifier_metrics.csv`.", ""]
    else:
        L += ["## Official-test evaluation", "", "Not yet run: requires the committed lock manifest (A7).", ""]
    L += ["## Limitations", "",
          "* Historical generators and a single benchmark; annotations define the reference and annotation uncertainty is not modelled.",
          "* Public benchmark text may appear in pretrained resources; no claim of an unseen benchmark.",
          "* Fitted vocabularies can expose passage text and are not published."]
    (REPORTS / "model_card.md").write_text("\n".join(L) + "\n")
    print("model card written;", len(fs), "feature summaries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
