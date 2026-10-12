"""Parse and validate the pinned RAGTruth files into relational tables.

Tables (all keyed explicitly; nothing inferred from row position):
  sources      source_id | task_type | source | source_info_kind | context_text | question_text | n_structured_fields | n_null_structured_fields
  responses    response_id | source_id | model | temperature | split | quality | response_text
  annotations  response_id | span_index | start | end | text | label_type | implicit_true | due_to_null | meta | implicit_flag_missing | null_flag_missing
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .utils import RAW, load_config, sha256_file

TASKS = ("Data2txt", "QA", "Summary")
GENERATORS = ("gpt-4-0613", "gpt-3.5-turbo-0613", "mistral-7B-instruct", "llama-2-7b-chat", "llama-2-13b-chat", "llama-2-70b-chat")
QUALITY = ("good", "truncated", "incorrect_refusal")
LABEL_TYPES = ("Evident Conflict", "Evident Baseless Info", "Subtle Baseless Info", "Subtle Conflict")
SPLITS = ("train", "test")

SOURCE_FIELDS = {"source_id", "task_type", "source", "source_info", "prompt"}
RESPONSE_FIELDS = {"id", "source_id", "model", "temperature", "labels", "split", "quality", "response"}
SPAN_REQUIRED = {"start", "end", "text", "label_type"}
SPAN_OPTIONAL = {"implicit_true", "due_to_null", "meta"}


class DataContractError(ValueError):
    """Raised when the pinned input violates the data contract; processing must stop."""


def verify_pins(raw_dir: Path = RAW) -> dict:
    pins = load_config("protocol.json")["data"]["files"]
    out = {}
    for name, pin in pins.items():
        digest = sha256_file(raw_dir / name)
        if digest != pin["sha256"]:
            raise DataContractError(f"{name}: SHA-256 {digest} != pinned {pin['sha256']}")
        out[name] = digest
    return out


def serialize_source_info(info) -> str:
    """Deterministic context serialization: strings as-is; dicts sorted-key JSON with explicit nulls."""
    if isinstance(info, str):
        return info
    if isinstance(info, dict):
        return json.dumps(info, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    raise DataContractError(f"source_info has unexpected type {type(info).__name__}")


def _is_null_like(v) -> bool:
    return v is None or (isinstance(v, (str, list, dict)) and len(v) == 0)


def parse_sources(path: Path) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            rec = json.loads(line)
            if set(rec) != SOURCE_FIELDS:
                raise DataContractError(f"sources line {line_no}: fields {sorted(rec)}")
            if not isinstance(rec["source_id"], str) or not rec["source_id"]:
                raise DataContractError(f"sources line {line_no}: source_id must be a non-empty string")
            if rec["task_type"] not in TASKS:
                raise DataContractError(f"sources line {line_no}: unexpected task_type {rec['task_type']!r}")
            info = rec["source_info"]
            if rec["task_type"] == "Summary" and not isinstance(info, str):
                raise DataContractError(f"sources line {line_no}: Summary source_info must be a string")
            if rec["task_type"] in ("QA", "Data2txt") and not isinstance(info, dict):
                raise DataContractError(f"sources line {line_no}: {rec['task_type']} source_info must be a dict")
            question = ""
            if rec["task_type"] == "QA":
                if set(info) != {"question", "passages"} or not isinstance(info["question"], str):
                    raise DataContractError(f"sources line {line_no}: QA source_info must hold question and passages")
                question = info["question"]
            rows.append({
                "source_id": rec["source_id"],
                "task_type": rec["task_type"],
                "source": rec["source"],
                "source_info_kind": "dict" if isinstance(info, dict) else "str",
                "context_text": serialize_source_info(info),
                "question_text": question,
                "n_structured_fields": len(info) if isinstance(info, dict) else 0,
                "n_null_structured_fields": sum(_is_null_like(v) for v in info.values()) if isinstance(info, dict) else 0,
            })
    return pd.DataFrame(rows)


def parse_responses(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    resp_rows, span_rows = [], []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            rec = json.loads(line)
            if set(rec) != RESPONSE_FIELDS:
                raise DataContractError(f"responses line {line_no}: fields {sorted(rec)}")
            for key in ("id", "source_id", "model", "split", "quality", "response"):
                if not isinstance(rec[key], str):
                    raise DataContractError(f"responses line {line_no}: {key} must be a string")
            if rec["model"] not in GENERATORS:
                raise DataContractError(f"responses line {line_no}: unexpected generator {rec['model']!r}")
            if rec["split"] not in SPLITS:
                raise DataContractError(f"responses line {line_no}: unexpected split {rec['split']!r}")
            if rec["quality"] not in QUALITY:
                raise DataContractError(f"responses line {line_no}: unexpected quality {rec['quality']!r}")
            if not isinstance(rec["labels"], list):
                raise DataContractError(f"responses line {line_no}: labels must be a list")
            text = rec["response"]
            resp_rows.append({"response_id": rec["id"], "source_id": rec["source_id"], "model": rec["model"],
                              "temperature": float(rec["temperature"]), "split": rec["split"], "quality": rec["quality"],
                              "response_text": text})
            for k, span in enumerate(rec["labels"]):
                span_rows.append(validate_span(span, text, rec["id"], k, line_no))
    responses = pd.DataFrame(resp_rows)
    spans = pd.DataFrame(span_rows, columns=["response_id", "span_index", "start", "end", "text", "label_type", "implicit_true",
                                             "due_to_null", "meta", "implicit_flag_missing", "null_flag_missing"])
    return responses, spans


def validate_span(span: dict, response_text: str, response_id: str, k: int, line_no: int = 0) -> dict:
    keys = set(span)
    if not SPAN_REQUIRED <= keys or not keys <= SPAN_REQUIRED | SPAN_OPTIONAL:
        raise DataContractError(f"response {response_id} span {k}: fields {sorted(keys)}")
    if span["label_type"] not in LABEL_TYPES:
        raise DataContractError(f"response {response_id} span {k}: unexpected label_type {span['label_type']!r}")
    for flag in ("implicit_true", "due_to_null"):
        if flag in span and not isinstance(span[flag], bool):
            raise DataContractError(f"response {response_id} span {k}: {flag} must be boolean, got {type(span[flag]).__name__}")
    start, end = span["start"], span["end"]
    if not (isinstance(start, int) and isinstance(end, int)) or isinstance(start, bool) or isinstance(end, bool):
        raise DataContractError(f"response {response_id} span {k}: offsets must be integers")
    if not (0 <= start < end <= len(response_text)):
        raise DataContractError(f"response {response_id} span {k}: invalid offsets {start},{end} for length {len(response_text)}")
    if response_text[start:end] != span["text"]:
        raise DataContractError(f"response {response_id} span {k}: span text does not equal half-open slice")
    meta = span.get("meta")
    if meta is not None and not isinstance(meta, str):
        raise DataContractError(f"response {response_id} span {k}: meta must be string or null")
    return {"response_id": response_id, "span_index": k, "start": start, "end": end, "text": span["text"],
            "label_type": span["label_type"], "implicit_true": bool(span.get("implicit_true", False)),
            "due_to_null": bool(span.get("due_to_null", False)), "meta": meta,
            "implicit_flag_missing": "implicit_true" not in span, "null_flag_missing": "due_to_null" not in span}


def validate_relations(sources: pd.DataFrame, responses: pd.DataFrame) -> dict:
    """Grain, membership and official-split checks. Raises on any violation."""
    problems = []
    if sources.source_id.duplicated().any():
        problems.append("duplicate source_id")
    if responses.response_id.duplicated().any():
        problems.append("duplicate response_id")
    if responses.duplicated(["source_id", "model"]).any():
        problems.append("duplicate source/model pair")
    missing = set(responses.source_id) - set(sources.source_id)
    if missing:
        problems.append(f"{len(missing)} responses reference missing sources")
    no_resp = set(sources.source_id) - set(responses.source_id)
    if no_resp:
        problems.append(f"{len(no_resp)} sources without responses")
    per = responses.groupby("source_id").model.agg(["nunique", "size"])
    bad = per[(per["nunique"] != 6) | (per["size"] != 6)]
    if len(bad):
        problems.append(f"{len(bad)} sources without exactly six distinct generators")
    mixed = responses.groupby("source_id").split.nunique()
    if (mixed > 1).any():
        problems.append(f"{int((mixed > 1).sum())} sources with mixed official splits")
    if (responses.response_text.str.len() == 0).any():
        problems.append("empty responses")
    if problems:
        raise DataContractError("; ".join(problems))
    return {"sources": len(sources), "responses": len(responses), "six_distinct_generators_all_sources": True,
            "mixed_split_sources": 0, "duplicate_keys": 0, "missing_joins": 0}


def load_all(raw_dir: Path = RAW) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    verify_pins(raw_dir)
    sources = parse_sources(raw_dir / "source_info.jsonl")
    responses, spans = parse_responses(raw_dir / "response.jsonl")
    validate_relations(sources, responses)
    return sources, responses, spans
