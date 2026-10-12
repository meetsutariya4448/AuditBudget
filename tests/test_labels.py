import pandas as pd
from conftest import needs_data

from auditbudget import db
from auditbudget.labels import build_reference_targets

SPAN_COLS = ["response_id", "span_index", "start", "end", "text", "label_type", "implicit_true", "due_to_null", "meta",
             "implicit_flag_missing", "null_flag_missing"]


def _fixture():
    responses = pd.DataFrame({
        "response_id": ["1", "2", "3", "4", "5"], "source_id": ["s"] * 5, "model": list("abcde"), "split": ["train"] * 5,
        "quality": ["good", "good", "incorrect_refusal", "truncated", "good"], "response_text": ["x" * 20] * 5})
    spans = pd.DataFrame([
        # r1: zero spans; r2: three spans incl. repeated identical text; r3: only implicit; r4: mixed; r5: one explicit
        ("2", 0, 0, 3, "xxx", "Evident Conflict", False, False, None, False, False),
        ("2", 1, 0, 3, "xxx", "Evident Conflict", False, False, None, False, False),
        ("2", 2, 5, 9, "xxxx", "Subtle Baseless Info", True, False, None, False, False),
        ("3", 0, 1, 2, "x", "Evident Baseless Info", True, True, None, False, False),
        ("4", 0, 1, 2, "x", "Evident Baseless Info", True, False, None, False, False),
        ("4", 1, 3, 4, "x", "Subtle Conflict", False, False, "m", False, False),
        ("5", 0, 1, 2, "x", "Evident Conflict", False, False, None, False, False),
    ], columns=SPAN_COLS)
    return responses, spans


def test_binary_aggregation_semantics():
    responses, spans = _fixture()
    t = build_reference_targets(responses, spans).set_index("response_id")
    assert t.y_primary.to_dict() == {"1": 0, "2": 1, "3": 1, "4": 1, "5": 1}
    assert t.y_nonimplicit.to_dict() == {"1": 0, "2": 1, "3": 0, "4": 1, "5": 1}
    assert t.loc["2", "n_spans"] == 3  # span count kept separately, never used as the binary target
    # quality never alters the grounding label: the refusal with an implicit span stays primary-positive
    assert t.loc["3", "quality"] == "incorrect_refusal" and t.loc["3", "y_primary"] == 1
    assert t.loc["4", "quality"] == "truncated"


def test_no_row_multiplication_and_sql_matches_python():
    responses, spans = _fixture()
    t = build_reference_targets(responses, spans)
    assert len(t) == len(responses) and t.response_id.is_unique
    con = db.connect({"responses": responses, "annotations": spans})
    out = db.run_sql(con, "03_annotation_join.sql").iloc[0]
    assert out.joined_rows == 5 and out.distinct_responses == 5
    assert out.primary_positive == t.y_primary.sum() == 4
    assert out.nonimplicit_positive == t.y_nonimplicit.sum() == 3
    assert out.naive_join_rows == 8  # a direct span join would have produced 8 rows for 5 responses


@needs_data
def test_real_reference_counts_reconcile():
    t = pd.read_parquet(__import__("auditbudget.reference", fromlist=["x"]).REFERENCE_PATH)
    assert len(t) == 17790 and t.response_id.is_unique
    assert int(t.y_primary.sum()) == 7664
    test = t[t.split == "test"]
    assert int(test.y_primary.sum()) == 943 and int(test.y_nonimplicit.sum()) == 894
    assert (t.y_nonimplicit <= t.y_primary).all()
