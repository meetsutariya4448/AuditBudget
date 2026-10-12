"""Table-to-text claim recomputation: reported numbers must equal their registered table rows."""
import json
import re

import pandas as pd
import pytest

from auditbudget.claims import REGISTRY, RUNTIME_CLAIMS, resolve
from auditbudget.utils import EVIDENCE, REPORTS, ROOT, TABLES

HAVE_RESULTS = (TABLES / "primary_comparisons.csv").exists() and (EVIDENCE / "claim_ledger.json").exists()
needs_results = pytest.mark.skipif(not HAVE_RESULTS, reason="replay results not generated")


@needs_results
def test_ledger_values_recompute_from_tables():
    ledger = json.loads((EVIDENCE / "claim_ledger.json").read_text())["claims"]
    assert set(ledger) == set(REGISTRY)
    for k, entry in ledger.items():
        if k in RUNTIME_CLAIMS:
            continue
        now = resolve(k)
        # the claimed value must recompute from its table row; table bytes may differ only in runtime/RSS columns after a rerun
        assert now["display"] == entry["display"], k
        assert now["value"] == entry["value"] or abs(float(now["value"]) - float(entry["value"])) <= 1e-12, k


@needs_results
def test_primary_comparison_recomputes_from_summary_and_claim_rule():
    s = pd.read_csv(TABLES / "replay_summary.csv")
    p = pd.read_csv(TABLES / "primary_comparisons.csv")
    for r in p.itertuples():
        h = s[(s.target == "global") & (s.design == "SRS") & (s.groups == r.groups) & (s.method == "human_only")].iloc[0]
        a = s[(s.target == "global") & (s.design == "SRS") & (s.groups == r.groups) & (s.method == "fixed_shrinkage")].iloc[0]
        assert abs((h.mse - a.mse) - r.mean_d) < 1e-12
        rule = a.coverage >= 0.93 and a.coverage_wilson_lo >= 0.93
        assert bool(r.coverage_rule_pass_shrinkage) == rule
        assert bool(r.claim_eligible) == (r.lo_975 > 0 and rule and not r.identical_estimators)


@needs_results
def test_reports_render_ledger_numbers_and_no_placeholders():
    memo = (REPORTS / "decision_memo.md").read_text()
    ledger = json.loads((EVIDENCE / "claim_ledger.json").read_text())["claims"]
    for k in ("rmse_h_64", "rmse_s_64", "cov_s_64", "cov_s_lo_64", "rmse_h_128", "rmse_s_128", "cov_s_128", "rr_strat", "rr_inv"):
        assert ledger[k]["display"] in memo, k
    for f in ("technical_report.md", "decision_memo.md", "sampling_card.md", "failure_analysis.md", "model_card.md"):
        text = (REPORTS / f).read_text()
        assert not re.search(r"\{[A-Za-z_]+\}|\[TEST_|\[RMSE_|PLACEHOLDER", text), f
    assert "no live human review or production monitoring" in memo


@needs_results
def test_figure_sources_match_registered_tables():
    s = pd.read_csv(TABLES / "replay_summary.csv")
    f3 = pd.read_csv(TABLES / "figure_3_error_budget.csv")
    m = f3.merge(s, on=["design", "method", "groups"], suffixes=("", "_s"))
    m = m[m.target == "global"]
    assert len(m) == 20 and (abs(m.rmse - m.rmse_s) < 1e-15).all()
    for i in range(1, 7):
        assert list(TABLES.glob(f"figure_{i}_*.csv")), i
        assert list((ROOT / "reports" / "figures").glob(f"0{i}_*.svg")), i


@needs_results
def test_interview_guide_has_forty_questions_and_ten_deeper():
    g = (ROOT / "docs" / "interview_guide.md").read_text()
    assert len(re.findall(r"^\*\*\d+\. ", g.split("## Ten deeper explanations")[0], flags=re.M)) == 40
    assert len(re.findall(r"^\*\*\d+\. ", g.split("## Ten deeper explanations")[1], flags=re.M)) == 10
