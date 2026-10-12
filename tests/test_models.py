import joblib
import numpy as np
import pandas as pd
import pytest
from conftest import needs_data
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression

from auditbudget.calibration import SigmoidCalibrator, grouped_oof, isotonic_supported
from auditbudget.coefficients import select_lambda
from auditbudget.features import FeatureBuilder, LeakageError, check_allowed, engineered
from auditbudget.metrics import calibration_intercept_slope, log_loss
from auditbudget.models import Candidate, select
from auditbudget.utils import CONFIGS, MODELS_DIR, PREDICTIONS_DIR, TABLES, DERIVED, load_config, read_json, sha256_ids


def _fv(n_sources, offset=0, extra_word=""):
    rows = []
    gens = ["gpt-4-0613", "gpt-3.5-turbo-0613", "mistral-7B-instruct", "llama-2-7b-chat", "llama-2-13b-chat", "llama-2-70b-chat"]
    rng = np.random.default_rng(offset)
    for s in range(n_sources):
        sid = str(offset + s)
        ctx = f"The hotel opened in {1990 + s % 7} near Lake Geneva with {s % 5} pools and common words alpha beta gamma"
        for k, g in enumerate(gens):
            resp = f"The hotel opened in {1990 + (s + k) % 9} with alpha beta {extra_word} words {'Paris' if k % 2 else 'Geneva'} " * (1 + k % 2)
            rows.append({"response_id": f"{sid}_{k}", "source_id": sid, "task_type": ["Data2txt", "QA", "Summary"][s % 3], "model": g,
                         "context_text": ctx, "question_text": "when did it open" if s % 3 == 1 else "", "response_text": resp,
                         "source_info_is_dict": s % 3 != 2, "n_structured_fields": 2 if s % 3 != 2 else 0, "n_null_structured_fields": s % 2})
    fv = pd.DataFrame(rows)
    y = rng.integers(0, 2, len(fv))
    return fv, y


def test_vocabulary_is_fit_only_and_provenance_recorded():
    fv_fit, _ = _fv(30)
    fv_tune, _ = _fv(10, offset=1000, extra_word="zzzuniquetuneword")
    for kind in ("A", "B"):
        b = FeatureBuilder(kind).fit(fv_fit, engineered(fv_fit))
        vocab_before = dict(b.resp_vec.vocabulary_)
        X = b.transform(fv_tune, engineered(fv_tune))
        assert b.resp_vec.vocabulary_ == vocab_before  # transform never extends vocabulary
        assert not any("zzzuniquetuneword" in t for t in b.resp_vec.vocabulary_)
        assert X.dtype == np.float32 and X.format == "csr"
        assert b.fit_source_sha256 == sha256_ids(sorted(fv_fit.source_id.unique(), key=lambda s: s.zfill(12)))
        if kind == "B":
            assert not any("zzzuniquetuneword" in t for t in b.src_vec.vocabulary_)


def test_forbidden_columns_rejected_by_feature_code():
    fv, _ = _fv(3)
    for col in ("quality", "y_primary", "temperature", "implicit_true", "partition"):
        with pytest.raises(LeakageError):
            check_allowed(fv.assign(**{col: 0}))
    with pytest.raises(LeakageError):
        FeatureBuilder("A").fit(fv.assign(quality="good"), engineered(fv))


def test_generator_ablation_removes_generator_columns():
    fv, _ = _fv(12)
    eng = engineered(fv)
    full = FeatureBuilder("A").fit(fv, eng).transform(fv, eng)
    abl = FeatureBuilder("A", include_generator=False).fit(fv, eng).transform(fv, eng)
    assert full.shape[1] - abl.shape[1] == 6
    h = FeatureBuilder("HGB", include_generator=False).fit(fv, eng)
    assert h.transform(fv, eng).shape[1] == len(h.categorical_mask())


@pytest.mark.parametrize("family,params", [("overall_prior", {}), ("cell_prior", {}), ("logistic_A", {"C": 1.0}),
                                           ("logistic_B", {"C": 0.1}), ("hgb", {"max_leaf_nodes": 7, "l2_regularization": 1.0})])
def test_candidates_produce_bounded_probabilities(family, params):
    fv, y = _fv(30)
    eng = engineered(fv)
    c = Candidate("x", family, params).fit(fv, eng, y)
    p = c.predict_proba(fv, eng)
    assert p.shape == (len(fv),) and np.all((p > 0) & (p < 1))


def test_cell_prior_smoothing_and_fallback():
    fv, y = _fv(6)
    c = Candidate("x", "cell_prior", {}).fit(fv, engineered(fv), y)
    key = fv.task_type + "|" + fv.model
    k0 = key.iloc[0]
    m = (key == k0).to_numpy()
    assert c.prior["cells"][k0] == pytest.approx((y[m].sum() + 1) / (m.sum() + 2))
    unseen = fv.head(1).assign(model="llama-2-70b-chat", task_type="Summary")
    if "Summary|llama-2-70b-chat" not in c.prior["cells"]:
        assert c.predict_proba(unseen, engineered(unseen))[0] == pytest.approx(c.prior["overall"])


def test_sigmoid_matches_sklearn_frozen_estimator_and_never_refits():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(800, 4))
    y = (rng.random(800) < 1 / (1 + np.exp(-(X[:, 0] - 0.5 * X[:, 1])))).astype(int)
    base = LogisticRegression(C=0.3).fit(X[:400], y[:400])
    coef = base.coef_.copy()
    ours = SigmoidCalibrator().fit(base.predict_proba(X[400:600])[:, 1], y[400:600])
    sk = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid").fit(X[400:600], y[400:600])
    np.testing.assert_allclose(ours.predict(base.predict_proba(X[600:])[:, 1]), sk.predict_proba(X[600:])[:, 1], atol=1e-6)
    assert np.array_equal(coef, base.coef_)


def test_constant_score_fallback_is_smoothed_prevalence():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 1])
    cal = SigmoidCalibrator().fit(np.full(8, 0.4), y)
    assert cal.fallback and np.allclose(cal.predict(np.array([0.1, 0.9])), (3 + 1) / (8 + 2))


def test_grouped_oof_never_uses_held_out_fold():
    raw = np.linspace(0.05, 0.95, 40)
    y = (raw > 0.5).astype(int)
    folds = np.repeat(np.arange(4), 10)
    oof = grouped_oof(raw, y, folds, SigmoidCalibrator)
    manual = SigmoidCalibrator().fit(raw[folds != 2], y[folds != 2]).predict(raw[folds == 2])
    np.testing.assert_allclose(oof[folds == 2], manual)


def test_selection_rule_tie_order_and_failures():
    res = pd.DataFrame([
        {"config_id": "hgb", "status": "success", "tune_log_loss": 0.40000, "tie_key": (4, 0, 7, 0.0)},
        {"config_id": "logB_C10", "status": "success", "tune_log_loss": 0.40005, "tie_key": (3, 10.0, 0, 0)},
        {"config_id": "logB_C1", "status": "success", "tune_log_loss": 0.40008, "tie_key": (3, 1.0, 0, 0)},
        {"config_id": "logA", "status": "success", "tune_log_loss": 0.40020, "tie_key": (2, 1.0, 0, 0)},
        {"config_id": "broken", "status": "failed", "tune_log_loss": np.nan, "tie_key": (0, 0, 0, 0)},
    ])
    assert select(res, 1e-4) == "logB_C1"  # within 1e-4 of best: logistic B beats HGB, lower C beats higher C
    assert select(res, 1e-6) == "hgb"


def test_lambda_selection_ties_and_constant_scores():
    rng = np.random.default_rng(1)
    y = rng.random(50)
    lam, rows = select_lambda(y, np.full(50, 0.3))
    assert lam == 0.0 and len({round(r["residual_variance"], 15) for r in rows}) == 1
    lam, _ = select_lambda(y, y)
    assert lam == 1.0


def test_isotonic_support_gate():
    assert isotonic_supported(200, 250, 250) and not isotonic_supported(199, 999, 999) and not isotonic_supported(300, 249, 999)


def test_registered_grid_size():
    grid = load_config("model_grid.json")
    assert len(grid["configurations"]) == 12 <= grid["max_configurations"]
    assert sum(c["family"] == "hgb" for c in grid["configurations"]) == 4


@needs_data
def test_real_selection_reproducible_and_calibration_isolated():
    from auditbudget.utils import EVIDENCE

    sel = read_json(CONFIGS / "selected_method.json")
    runs = read_json(EVIDENCE / "development_runs.json")
    res = pd.read_csv(TABLES / "model_selection.csv")
    grid = {c["config_id"]: c for c in load_config("model_grid.json")["configurations"]}
    res["tie_key"] = [Candidate(cid, grid[cid]["family"], grid[cid]["params"]).tie_key() for cid in res.config_id]
    assert len(res) <= 12 and select(res, 1e-4) == sel["selected_config_id"]  # recomputed from recorded tune losses
    base = joblib.load(MODELS_DIR / "selected_base.joblib")
    assert base.fingerprint() == sel["base_fingerprint"] == runs["base_fingerprint_before_calibration"] == runs["base_fingerprint_after_calibration"]
    parts = pd.read_parquet(DERIVED / "partitions.parquet")
    fit_ids = sorted(parts.loc[parts.partition == "fit", "source_id"], key=lambda s: s.zfill(12))
    if base.builder is not None:
        assert base.builder.fit_source_sha256 == sha256_ids(fit_ids)
    dev = pd.read_parquet(PREDICTIONS_DIR / "development_predictions.parquet")
    assert not set(dev.source_id) & set(parts.loc[parts.official_split == "test", "source_id"])
    assert set(dev.partition) == {"tune", "calibration"}
    pcols = [c for c in dev.columns if c.startswith("p_")]
    vals = dev[pcols].to_numpy()
    finite = np.isfinite(vals)
    assert np.all((vals[finite] >= 0) & (vals[finite] <= 1))
    oof_cols = [c for c in pcols if c.startswith("p_oof_")]
    assert dev.loc[dev.partition == "tune", oof_cols].isna().all().all()  # OOF maps exist only for calibration rows
    assert np.isfinite(dev.loc[dev.partition == "calibration", pcols].to_numpy()).all()
    assert np.isfinite(dev[[c for c in pcols if c not in oof_cols]].to_numpy()).all()
    assert sel["lambda_global"] in (0.0, 0.25, 0.5, 0.75, 1.0) and sel["lambda_pair"] in (0.0, 0.25, 0.5, 0.75, 1.0)


def test_calibration_regression_flags_single_class_and_constant():
    assert calibration_intercept_slope(np.zeros(10), np.full(10, 0.2))["cal_regression_flag"] == "single_class"
    out = calibration_intercept_slope(np.array([0, 1, 0, 0]), np.full(4, 0.25))
    assert out["cal_regression_flag"] == "constant_score" and np.isnan(out["cal_slope"])
    assert log_loss([1, 0], [1.0, 0.0]) < 1e-7  # epsilon-clipped, finite
