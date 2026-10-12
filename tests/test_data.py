import json

import pandas as pd
import pytest
from conftest import needs_data

from auditbudget import data as D
from auditbudget.data import DataContractError, serialize_source_info, validate_relations, validate_span


def _span(start, end, text, **kw):
    return {"start": start, "end": end, "text": text, "label_type": kw.pop("label_type", "Evident Conflict"), **kw}


def test_unicode_offsets_use_python_code_points():
    resp = "Café 😀 opened in 1999."
    s = resp.index("1999")
    row = validate_span(_span(s, s + 4, "1999", implicit_true=False, due_to_null=False, meta=None), resp, "r1", 0)
    assert row["start"] == s and row["text"] == "1999"
    emoji = resp.index("😀")
    validate_span(_span(emoji, emoji + 1, "😀"), resp, "r1", 1)  # one code point, not UTF-16 units
    with pytest.raises(DataContractError, match="half-open slice"):
        validate_span(_span(emoji, emoji + 2, "😀"), resp, "r1", 2)


@pytest.mark.parametrize("start,end", [(-1, 3), (3, 3), (5, 2), (0, 999)])
def test_invalid_offsets_rejected(start, end):
    with pytest.raises(DataContractError, match="invalid offsets"):
        validate_span(_span(start, end, "x"), "short text", "r", 0)


def test_unexpected_label_type_and_flag_types_rejected():
    with pytest.raises(DataContractError, match="label_type"):
        validate_span(_span(0, 5, "short", label_type="Made Up"), "short text", "r", 0)
    with pytest.raises(DataContractError, match="implicit_true must be boolean"):
        validate_span(_span(0, 5, "short", implicit_true="yes"), "short text", "r", 0)
    with pytest.raises(DataContractError, match="fields"):
        validate_span({**_span(0, 5, "short"), "annotator_comment": "x"}, "short text", "r", 0)


def test_missing_flags_default_false_and_are_recorded():
    row = validate_span(_span(0, 5, "short"), "short text", "r", 0)
    assert row["implicit_true"] is False and row["due_to_null"] is False
    assert row["implicit_flag_missing"] and row["null_flag_missing"]


def test_serialization_is_deterministic_with_explicit_nulls():
    a = serialize_source_info({"b": None, "a": "Zürich", "c": [1, 2]})
    b = serialize_source_info({"c": [1, 2], "a": "Zürich", "b": None})
    assert a == b == '{"a":"Zürich","b":null,"c":[1,2]}'
    assert serialize_source_info("plain passage") == "plain passage"


def _responses(rows):
    return pd.DataFrame(rows, columns=["response_id", "source_id", "model", "split", "response_text"])


def _six(source, split="train", start=0, models=D.GENERATORS):
    return [(str(start + k), source, m, split, "text") for k, m in enumerate(models)]


def test_relations_detect_duplicate_pair_missing_generator_and_mixed_split():
    sources = pd.DataFrame({"source_id": ["s1", "s2"]})
    ok = _responses(_six("s1") + _six("s2", start=10))
    assert validate_relations(sources, ok)["six_distinct_generators_all_sources"]
    dup_model = _responses(_six("s1") + _six("s2", start=10, models=D.GENERATORS[:5] + (D.GENERATORS[0],)))
    with pytest.raises(DataContractError, match="source/model"):
        validate_relations(sources, dup_model)
    missing = _responses(_six("s1") + _six("s2", start=10, models=D.GENERATORS[:5]))
    with pytest.raises(DataContractError, match="six distinct"):
        validate_relations(sources, missing)
    mixed = _responses(_six("s1") + [(str(10 + k), "s2", m, "test" if k == 0 else "train", "t") for k, m in enumerate(D.GENERATORS)])
    with pytest.raises(DataContractError, match="mixed official splits"):
        validate_relations(sources, mixed)
    orphan = _responses(_six("s1") + _six("s2", start=10) + _six("s3", start=20))
    with pytest.raises(DataContractError, match="missing sources"):
        validate_relations(sources, orphan)


def test_parse_sources_rejects_unexpected_task(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps({"source_id": "1", "task_type": "Chat", "source": "x", "source_info": "y", "prompt": "z"}) + "\n")
    with pytest.raises(DataContractError, match="task_type"):
        D.parse_sources(p)


@needs_data
def test_pinned_inputs_verify_and_parse_to_contract():
    D.verify_pins()
    sources, responses, spans = D.load_all()
    assert len(sources) == 2965 and len(responses) == 17790 and len(spans) == 14289
    test = responses[responses.split == "test"]
    assert test.source_id.nunique() == 450 and len(test) == 2700
    assert sources.groupby("source_info_kind").size().to_dict() == {"dict": 2022, "str": 943}
