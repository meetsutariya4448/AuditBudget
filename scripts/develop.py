"""A3-A4 development: registered model grid, selection, calibration, coefficient selection, generator-ID ablation.

Only development partitions (fit/tune/calibration) are loaded; official-test rows are filtered out before any feature
computation and official-test labels are unreachable through `reference.load_development_labels`.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import datetime as dt  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from auditbudget import reference  # noqa: E402
from auditbudget.calibration import IdentityCalibrator, IsotonicCalibrator, SigmoidCalibrator, grouped_oof, isotonic_supported  # noqa: E402
from auditbudget.coefficients import oracle_lambda, select_lambda, source_arrays  # noqa: E402
from auditbudget.features import engineered  # noqa: E402
from auditbudget.metrics import reliability_bins, summary  # noqa: E402
from auditbudget.models import Candidate, ResourceMonitor, select  # noqa: E402
from auditbudget.utils import (CONFIGS, DERIVED, EVIDENCE, FEATURES_DIR, FIGURES, MODELS_DIR, PREDICTIONS_DIR, TABLES,  # noqa: E402
                               environment_record, load_config, sha256_file, write_json)

PAIR = ("gpt-4-0613", "llama-2-7b-chat")


def load_development():
    parts = pd.read_parquet(DERIVED / "partitions.parquet")
    dev_parts = parts[parts.partition.isin(["fit", "tune", "calibration"])]
    fv = pd.read_parquet(FEATURES_DIR / "input_view.parquet")
    fv = fv[fv.source_id.isin(set(dev_parts.source_id))].reset_index(drop=True)
    labels = reference.load_development_labels(dev_parts.source_id)
    fv = fv.merge(dev_parts[["source_id", "partition", "cal_fold"]], on="source_id", how="left", validate="many_to_one")
    lab = labels.set_index("response_id").loc[fv.response_id]
    if (lab.source_id.to_numpy() != fv.source_id.to_numpy()).any():
        raise AssertionError("label/feature alignment failure")
    y = lab.y_primary.to_numpy(dtype=np.int64)
    y_ni = lab.y_nonimplicit.to_numpy(dtype=np.int64)
    meta = fv[["response_id", "source_id", "task_type", "model", "partition", "cal_fold"]].copy()
    features = fv.drop(columns=["partition", "cal_fold"])
    return features, meta, y, y_ni


def main() -> int:
    t_start = time.time()
    grid = load_config("model_grid.json")
    if len(grid["configurations"]) > grid["max_configurations"]:
        raise SystemExit("model grid exceeds the registered maximum of twelve configurations")
    fv, meta, y, y_ni = load_development()
    with ResourceMonitor() as eng_mon:
        eng = engineered(fv)
    part = meta.partition.to_numpy()
    m_fit, m_tune, m_cal = part == "fit", part == "tune", part == "calibration"
    fv_fit, eng_fit = fv[m_fit].reset_index(drop=True), eng[m_fit].reset_index(drop=True)
    fv_tune, eng_tune = fv[m_tune].reset_index(drop=True), eng[m_tune].reset_index(drop=True)
    fv_cal, eng_cal = fv[m_cal].reset_index(drop=True), eng[m_cal].reset_index(drop=True)
    y_fit, y_tune, y_cal = y[m_fit], y[m_tune], y[m_cal]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "candidates").mkdir(exist_ok=True)
    rows, fitted = [], {}
    for cfg in grid["configurations"]:
        cand = Candidate(cfg["config_id"], cfg["family"], cfg["params"])
        rec = {"config_id": cfg["config_id"], "family": cfg["family"], "params": cfg["params"]}
        try:
            with ResourceMonitor() as mon:
                cand.fit(fv_fit, eng_fit, y_fit)
            with ResourceMonitor() as pmon:
                p_tune = cand.predict_proba(fv_tune, eng_tune)
            if not np.all((p_tune >= 0) & (p_tune <= 1)) or not np.all(np.isfinite(p_tune)):
                raise ValueError("probabilities outside [0,1]")
            s = summary(y_tune, p_tune)
            rec.update(status="success", tune_log_loss=s["log_loss"], tune_brier=s["brier"], tune_average_precision=s["average_precision"],
                       tune_prevalence=s["prevalence"], tune_mean_predicted=s["mean_predicted"], n_features=cand.n_features,
                       converged=cand.converged, n_iter=cand.n_iter, convergence_warnings=len(cand.warnings),
                       fit_wall_seconds=round(mon.wall_seconds, 3), fit_cpu_seconds=round(mon.cpu_seconds, 3),
                       fit_peak_extra_rss_mib=round(mon.peak_extra_rss_mib, 1), fit_peak_rss_mib=round(mon.peak_rss_mib, 1),
                       predict_wall_seconds=round(pmon.wall_seconds, 3), fingerprint=cand.fingerprint(), tie_key=list(cand.tie_key()))
            fitted[cfg["config_id"]] = cand
            joblib.dump(cand, MODELS_DIR / "candidates" / f"{cfg['config_id']}.joblib", compress=3)
        except Exception as exc:  # failures are recorded, never hidden
            rec.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        rows.append(rec)
        print(f"{rec['config_id']:18s} {rec['status']} loss={rec.get('tune_log_loss', float('nan')):.5f} "
              f"t={rec.get('fit_wall_seconds')}s rss+={rec.get('fit_peak_extra_rss_mib')}MiB conv={rec.get('converged')}")
    res = pd.DataFrame(rows)
    selected_id = select(res, grid["tie_tolerance"])
    best = fitted[selected_id]
    res["selected"] = res.config_id == selected_id
    res["delta_vs_best_tune_log_loss"] = res.tune_log_loss - res.loc[res.status == "success", "tune_log_loss"].min()
    TABLES.mkdir(parents=True, exist_ok=True)
    res.drop(columns=["fingerprint", "tie_key"]).assign(params=res.params.map(lambda d: ";".join(f"{k}={v}" for k, v in d.items()))).to_csv(
        TABLES / "model_selection.csv", index=False)
    joblib.dump(best, MODELS_DIR / "selected_base.joblib", compress=3)
    print("selected:", selected_id)

    # ---------------- A4 calibration (calibration sources only) ----------------
    fp_before = best.fingerprint()
    raw_cal = best.predict_proba(fv_cal, eng_cal)
    raw_tune = best.predict_proba(fv_tune, eng_tune)
    folds = meta.cal_fold[m_cal].to_numpy(dtype=np.int64)
    n_cal_sources = meta.source_id[m_cal].nunique()
    iso_ok = isotonic_supported(n_cal_sources, int(y_cal.sum()), int((1 - y_cal).sum()))
    calibrators = {"sigmoid": SigmoidCalibrator().fit(raw_cal, y_cal), "raw": IdentityCalibrator()}
    oof = {"raw": raw_cal, "sigmoid": grouped_oof(raw_cal, y_cal, folds, SigmoidCalibrator)}
    if iso_ok:
        calibrators["isotonic"] = IsotonicCalibrator().fit(raw_cal, y_cal)
        oof["isotonic"] = grouped_oof(raw_cal, y_cal, folds, IsotonicCalibrator)
    fp_after = best.fingerprint()
    if fp_before != fp_after:
        raise AssertionError("base model changed during calibration")
    for name, cal in calibrators.items():
        joblib.dump(cal, MODELS_DIR / f"calibration_{name}.joblib")

    dev_rows, rel_rows = [], []
    for name in calibrators:
        p_t = calibrators[name].predict(raw_tune)
        for where, yy, pp in (("calibration_oof", y_cal, oof[name]), ("tune", y_tune, p_t)):
            s = summary(yy, pp)
            dev_rows.append({"score": name, "evaluated_on": where, **s})
            for b in reliability_bins(yy, pp):
                rel_rows.append({"score": name, "evaluated_on": where, **b})
        # per-task diagnostics on tune
        for task in ("Data2txt", "QA", "Summary"):
            mt = meta.task_type[m_tune].to_numpy() == task
            dev_rows.append({"score": name, "evaluated_on": f"tune_task={task}", **summary(y_tune[mt], p_t[mt])})
    # prior baselines on tune for reference
    for cid in ("M01_overall_prior", "M02_cell_prior"):
        dev_rows.append({"score": f"baseline_{cid}", "evaluated_on": "tune", **summary(y_tune, fitted[cid].predict_proba(fv_tune, eng_tune))})
    dev_cal = pd.DataFrame(dev_rows)
    dev_cal.to_csv(TABLES / "development_calibration.csv", index=False)
    pd.DataFrame(rel_rows).to_csv(TABLES / "development_reliability.csv", index=False)

    # ---------------- coefficient selection on tune ----------------
    tune_df = meta[m_tune][["response_id", "source_id", "task_type", "model"]].reset_index(drop=True).assign(y_primary=y_tune)
    lam_rows, lambdas = [], {}
    for name, cal in calibrators.items():
        tune_df[f"p_{name}"] = cal.predict(raw_tune)
        for target, pair in (("global", None), ("pair", PAIR)):
            yy, ff = source_arrays(tune_df, f"p_{name}", pair=pair)
            lam, grid_rows = select_lambda(yy, ff)
            lambdas[f"{name}_{target}"] = lam
            for r in grid_rows:
                lam_rows.append({"score": name, "target": target, **r, "oracle_lambda_explanatory": oracle_lambda(yy, ff),
                                 "S_Y2": float(np.var(yy, ddof=1)), "S_F2": float(np.var(ff, ddof=1)), "S_YF": float(np.cov(yy, ff, ddof=1)[0, 1]),
                                 "tune_sources": len(yy)})

    # ---------------- generator-ID ablation (selected family, same hyperparameters) ----------------
    abl = Candidate(selected_id + "_noGEN", best.family, best.params, include_generator=False)
    with ResourceMonitor() as amon:
        abl.fit(fv_fit, eng_fit, y_fit)
    abl_cal = SigmoidCalibrator().fit(abl.predict_proba(fv_cal, eng_cal), y_cal)
    joblib.dump(abl, MODELS_DIR / "ablation_no_generator_base.joblib", compress=3)
    joblib.dump(abl_cal, MODELS_DIR / "ablation_no_generator_calibration_sigmoid.joblib")
    tune_df["p_ablation"] = abl_cal.predict(abl.predict_proba(fv_tune, eng_tune))
    dev_cal = pd.concat([dev_cal, pd.DataFrame([{"score": "ablation_no_generator_sigmoid", "evaluated_on": "tune", **summary(y_tune, tune_df.p_ablation)}])])
    dev_cal.to_csv(TABLES / "development_calibration.csv", index=False)
    for target, pair in (("global", None), ("pair", PAIR)):
        yy, ff = source_arrays(tune_df, "p_ablation", pair=pair)
        lam, grid_rows = select_lambda(yy, ff)
        lambdas[f"ablation_{target}"] = lam
        for r in grid_rows:
            lam_rows.append({"score": "ablation_no_generator_sigmoid", "target": target, **r, "oracle_lambda_explanatory": oracle_lambda(yy, ff),
                             "S_Y2": float(np.var(yy, ddof=1)), "S_F2": float(np.var(ff, ddof=1)), "S_YF": float(np.cov(yy, ff, ddof=1)[0, 1]),
                             "tune_sources": len(yy)})
    lam_df = pd.DataFrame(lam_rows)
    lam_df.to_csv(TABLES / "lambda_selection.csv", index=False)

    # ---------------- development task-shift residual diagnostic (descriptive) ----------------
    shift_rows = []
    lg = lambdas["sigmoid_global"]
    for task in ("Data2txt", "QA", "Summary"):
        sub = tune_df[tune_df.task_type == task]
        yy, ff = source_arrays(sub, "p_sigmoid")
        for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
            shift_rows.append({"task_type": task, "lambda": lam, "residual_variance": float(np.var(yy - lam * ff, ddof=1)),
                               "ratio_to_lambda0": float(np.var(yy - lam * ff, ddof=1) / np.var(yy, ddof=1)) if np.var(yy, ddof=1) > 0 else float("nan"),
                               "is_lambda_global": lam == lg, "tune_sources": len(yy)})
        # leave-this-task-out lambda (scenario: coefficient chosen without the task)
        rest = tune_df[tune_df.task_type != task]
        lam_lo, _ = select_lambda(*source_arrays(rest, "p_sigmoid"))
        shift_rows.append({"task_type": task, "lambda": lam_lo, "residual_variance": float(np.var(yy - lam_lo * ff, ddof=1)),
                           "ratio_to_lambda0": float(np.var(yy - lam_lo * ff, ddof=1) / np.var(yy, ddof=1)) if np.var(yy, ddof=1) > 0 else float("nan"),
                           "is_lambda_global": False, "tune_sources": len(yy), "scenario": "lambda selected on the other two tasks"})
    pd.DataFrame(shift_rows).to_csv(TABLES / "development_task_shift.csv", index=False)

    # ---------------- persist development predictions (private) ----------------
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    devpred = pd.concat([
        meta[m_tune][["response_id", "source_id", "task_type", "model", "partition"]].reset_index(drop=True).assign(
            p_raw=raw_tune, **{f"p_{k}": c.predict(raw_tune) for k, c in calibrators.items() if k != "raw"}, p_ablation=tune_df.p_ablation),
        meta[m_cal][["response_id", "source_id", "task_type", "model", "partition"]].reset_index(drop=True).assign(
            p_raw=raw_cal, **{f"p_{k}": c.predict(raw_cal) for k, c in calibrators.items() if k != "raw"},
            p_ablation=abl_cal.predict(abl.predict_proba(fv_cal, eng_cal)), **{f"p_oof_{k}": v for k, v in oof.items() if k != "raw"}),
    ])
    devpred.to_parquet(PREDICTIONS_DIR / "development_predictions.parquet", index=False)

    constant_c = float(fitted["M01_overall_prior"].prior["overall"])
    selected = {
        "selected_config_id": selected_id, "selected_family": best.family, "selected_params": best.params,
        "selection_rule": "lowest tune log loss, tie tolerance 1e-4, simplicity order",
        "base_fingerprint": fp_after, "base_artifact": "artifacts/models/selected_base.joblib",
        "primary_calibration": calibrators["sigmoid"].params(), "isotonic_supported": iso_ok,
        "isotonic_params": calibrators["isotonic"].params() if iso_ok else None,
        "lambda_global": lambdas["sigmoid_global"], "lambda_pair": lambdas["sigmoid_pair"],
        "sensitivity_lambdas": {k: v for k, v in lambdas.items() if k not in ("sigmoid_global", "sigmoid_pair")},
        "pair": {"A": PAIR[0], "B": PAIR[1], "direction": "A minus B"},
        "constant_score_c": constant_c, "constant_score_source": "M01 overall prior (Beta(1,1)-smoothed fit prevalence)",
        "ablation": {"config_id": abl.config_id, "fingerprint": abl.fingerprint(), "calibration": abl_cal.params(),
                     "fit_wall_seconds": round(amon.wall_seconds, 3), "fit_peak_extra_rss_mib": round(amon.peak_extra_rss_mib, 1)},
        "tune_reuse_note": "tune predictions were used for model selection and coefficient selection; tune metrics are optimistic development evidence, not held-out claims",
    }
    write_json(CONFIGS / "selected_method.json", selected)
    write_json(EVIDENCE / "development_runs.json", {
        "stage": "A3-A4", "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "environment": environment_record(), "threads": {"OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"]},
        "inputs": {"feature_view_sha256": sha256_file(FEATURES_DIR / "input_view.parquet"), "partitions_sha256": sha256_file(DERIVED / "partitions.parquet")},
        "rows": {"fit": int(m_fit.sum()), "tune": int(m_tune.sum()), "calibration": int(m_cal.sum())},
        "engineered_features_seconds": round(eng_mon.wall_seconds, 2),
        "candidates": res.drop(columns=["tie_key"]).to_dict(orient="records"),
        "configurations_attempted": len(res), "configurations_failed": int((res.status != "success").sum()),
        "selected": selected_id, "base_fingerprint_before_calibration": fp_before, "base_fingerprint_after_calibration": fp_after,
        "lambdas": lambdas, "total_runtime_seconds": round(time.time() - t_start, 1),
        "peak_process_rss_mib": round(max([r.get("fit_peak_rss_mib", 0) for r in rows]), 1),
    })
    make_reliability_figure(pd.DataFrame(rel_rows))
    print(res[["config_id", "status", "tune_log_loss", "tune_brier", "tune_average_precision", "fit_wall_seconds", "fit_peak_extra_rss_mib", "converged"]].to_string(index=False))
    print(dev_cal[dev_cal.evaluated_on.isin(["calibration_oof", "tune"])][["score", "evaluated_on", "log_loss", "brier", "average_precision", "ece", "cal_intercept", "cal_slope"]].to_string(index=False))
    print("lambdas", lambdas)
    print(f"total {time.time() - t_start:.1f}s")
    return 0


def make_reliability_figure(rel: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    colors = {"raw": "#7a7a7a", "sigmoid": "#1f5fa8", "isotonic": "#c26b00"}
    for ax, where, title in zip(axes, ["calibration_oof", "tune"], ["Calibration sources (4-fold grouped OOF)", "Tune sources (map fitted on calibration)"]):
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--")
        for score, col in colors.items():
            d = rel[(rel.score == score) & (rel.evaluated_on == where) & (rel["count"] > 0)]
            if len(d):
                ax.plot(d.mean_predicted, d.observed_rate, color=col, label=score, lw=1.4)
                ax.scatter(d.mean_predicted, d.observed_rate, s=8 + 60 * d["count"] / d["count"].max(), color=col, zorder=3)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Mean predicted probability (10 equal-width bins)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Observed span-positive rate")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Development reliability of the selected surrogate (development data only; marker area ~ bin count)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "development_reliability.svg")
    fig.savefig(FIGURES / "development_reliability.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
