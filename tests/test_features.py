import pandas as pd
import pytest
from conftest import needs_data

from auditbudget import db, reference
from auditbudget.utils import FEATURES_DIR, load_config

CONTRACT = load_config("feature_contract.json")


def _allow_forbid():
    return pd.DataFrame({"name": CONTRACT["feature_view_columns_allowed"]}), pd.DataFrame({"name": CONTRACT["forbidden_columns"]})


def test_sql_allowlist_detects_injected_reference_columns():
    allow, forbid = _allow_forbid()
    fv = pd.DataFrame({"response_id": ["1"], "response_text": ["x"], "quality": ["good"], "y_primary": [1], "temperature": [0.7]})
    out = db.run_sql(db.connect({"feature_view": fv, "allowlist": allow, "forbidden": forbid}), "07_feature_allowlist.sql").set_index("column_name")
    assert out.loc["quality", "forbidden"] and out.loc["y_primary", "forbidden"] and out.loc["temperature", "forbidden"]
    assert not out.loc["quality", "allowlisted"]
    assert out.loc["response_text", "allowlisted"]


def test_contract_lists_are_disjoint():
    assert not set(CONTRACT["feature_view_columns_allowed"]) & set(CONTRACT["forbidden_columns"])


@needs_data
def test_feature_view_has_only_allowlisted_columns_and_no_label_content():
    fv = pd.read_parquet(FEATURES_DIR / "input_view.parquet")
    assert set(fv.columns) <= set(CONTRACT["feature_view_columns_allowed"])
    assert not set(fv.columns) & set(CONTRACT["forbidden_columns"])
    assert len(fv) == 17790 and fv.response_id.is_unique
    assert (fv.groupby("source_id").model.nunique() == 6).all()


@needs_data
def test_development_label_access_refuses_test_sources():
    parts = pd.read_parquet(reference.PARTITIONS_PATH)
    test_id = parts.loc[parts.official_split == "test", "source_id"].iloc[0]
    fit_id = parts.loc[parts.partition == "fit", "source_id"].iloc[0]
    assert len(reference.load_development_labels([fit_id])) == 6
    with pytest.raises(reference.TestLabelAccessError):
        reference.load_development_labels([fit_id, test_id])


@needs_data
def test_test_labels_unavailable_without_committed_lock(monkeypatch, tmp_path):
    monkeypatch.setattr(reference, "LOCK_PATH", tmp_path / "missing_lock.json")
    with pytest.raises(reference.TestLabelAccessError, match="no lock manifest"):
        reference.load_test_reference()
