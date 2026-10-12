"""Fit-only feature construction (feature contract AuditBudget-features-v1).

Every learned statistic (vocabularies, document frequencies, scalers) is fitted on fit-partition rows only and recorded
with the SHA-256 of the ordered fit-source IDs. Tune/calibration/test text is only ever passed to `transform`.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from .data import GENERATORS, TASKS
from .utils import sha256_ids

CONTRACT_ID = "AuditBudget-features-v1"
TOKEN_PATTERN = r"(?u)\b\w\w+\b"
FORBIDDEN = {"labels", "spans", "span_text", "start", "end", "label_type", "implicit_true", "due_to_null", "meta", "quality",
             "y_primary", "y_nonimplicit", "n_spans", "split", "dev_partition", "partition", "temperature", "source", "prompt",
             "reference_answer", "eligible_good"}
_WORD = re.compile(r"\w+")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_CAP = re.compile(r"\b[A-Z][\w'-]*")

B_NUMERIC = ["token_overlap", "log_context_words", "length_ratio", "absent_digit_fraction", "has_numbers",
             "absent_capitalized_fraction", "n_structured_fields", "n_null_structured_fields", "question_overlap"]


class LeakageError(ValueError):
    pass


def check_allowed(fv: pd.DataFrame) -> None:
    bad = FORBIDDEN & set(fv.columns)
    if bad:
        raise LeakageError(f"forbidden columns passed to feature construction: {sorted(bad)}")


def _types(text: str) -> set[str]:
    return {w.casefold() for w in _WORD.findall(text)}


def _nums(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUM.findall(text)}


def engineered(fv: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, unfitted per-row features from allowed text/metadata only."""
    check_allowed(fv)
    ctx_cache: dict[str, tuple[set, set, int]] = {}
    rows = []
    for sid, ctx, q, resp, nf, nn in zip(fv.source_id, fv.context_text, fv.question_text, fv.response_text,
                                         fv.n_structured_fields, fv.n_null_structured_fields):
        if sid not in ctx_cache:
            ctx_cache[sid] = (_types(ctx), _nums(ctx), len(_WORD.findall(ctx)))
        ctypes, cnums, cwords = ctx_cache[sid]
        rwords = _WORD.findall(resp)
        rtypes = {w.casefold() for w in rwords}
        rnums = _nums(resp)
        caps = {c.casefold() for c in _CAP.findall(resp)}
        qtypes = _types(q) if q else set()
        rows.append((
            len(rwords),
            len(rtypes & ctypes) / len(rtypes) if rtypes else 0.0,
            np.log1p(cwords),
            len(rwords) / (cwords + 1.0),
            len(rnums - cnums) / len(rnums) if rnums else 0.0,
            float(bool(rnums)),
            len({c for c in caps if not (_types(c) <= ctypes)}) / len(caps) if caps else 0.0,
            float(nf), float(nn),
            len(qtypes & rtypes) / len(qtypes) if qtypes else 0.0,
        ))
    out = pd.DataFrame(rows, columns=["response_words"] + B_NUMERIC, index=fv.index)
    out["log_response_words"] = np.log1p(out.pop("response_words"))
    return out


def _onehot(values: pd.Series, levels) -> sp.csr_matrix:
    idx = {v: k for k, v in enumerate(levels)}
    cols = values.map(idx)
    if cols.isna().any():
        raise ValueError(f"unknown category in {values.name}")
    n = len(values)
    return sp.csr_matrix((np.ones(n, dtype=np.float32), (np.arange(n), cols.to_numpy(dtype=np.int64))), shape=(n, len(levels)))


class FeatureBuilder:
    """kind: 'A' | 'B' | 'HGB'. include_generator=False implements the generator-ID ablation."""

    def __init__(self, kind: str, include_generator: bool = True, response_cap: int = 32000, source_cap: int = 16000):
        if kind not in ("A", "B", "HGB"):
            raise ValueError(kind)
        self.kind, self.include_generator = kind, include_generator
        self.response_cap, self.source_cap = response_cap, source_cap
        self.fitted = False

    # -- fitting (fit partition only) --
    def fit(self, fv_fit: pd.DataFrame, eng_fit: pd.DataFrame) -> "FeatureBuilder":
        check_allowed(fv_fit)
        self.fit_source_sha256 = sha256_ids(sorted(fv_fit.source_id.unique(), key=lambda s: s.zfill(12)))
        self.fit_rows = len(fv_fit)
        if self.kind in ("A", "B"):
            self.resp_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=self.response_cap,
                                            lowercase=True, token_pattern=TOKEN_PATTERN, dtype=np.float32).fit(fv_fit.response_text)
            self.scaler_a = StandardScaler().fit(eng_fit[["log_response_words"]].to_numpy())
        if self.kind in ("B", "HGB"):
            ctx_fit = fv_fit.drop_duplicates("source_id")
            self.cos_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 1), min_df=3, max_features=32000, lowercase=True,
                                           token_pattern=TOKEN_PATTERN, dtype=np.float32).fit(pd.concat([ctx_fit.context_text, fv_fit.response_text]))
        if self.kind == "B":
            self.src_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=self.source_cap,
                                           lowercase=True, token_pattern=TOKEN_PATTERN, dtype=np.float32).fit(ctx_fit.context_text)
            cos = self._cosine(fv_fit)
            self.scaler_b = StandardScaler().fit(np.column_stack([eng_fit[B_NUMERIC].to_numpy(), cos]))
        if self.kind == "HGB":
            num = self._hgb_numeric(fv_fit, eng_fit)
            self.medians = np.nanmedian(num, axis=0)
        self.fitted = True
        return self

    def _cosine(self, fv: pd.DataFrame) -> np.ndarray:
        uniq = fv.drop_duplicates("source_id")
        cmat = self.cos_vec.transform(uniq.context_text)
        pos = pd.Series(np.arange(len(uniq)), index=uniq.source_id.to_numpy())
        C = cmat[pos.loc[fv.source_id].to_numpy()]
        R = self.cos_vec.transform(fv.response_text)
        return np.asarray(C.multiply(R).sum(axis=1)).ravel()  # rows are L2-normalised

    def _hgb_numeric(self, fv, eng) -> np.ndarray:
        return np.column_stack([eng[B_NUMERIC + ["log_response_words"]].to_numpy(dtype=np.float64), self._cosine(fv)])

    # -- transform (any partition) --
    def transform(self, fv: pd.DataFrame, eng: pd.DataFrame):
        if not self.fitted:
            raise RuntimeError("FeatureBuilder must be fitted on the fit partition first")
        check_allowed(fv)
        if self.kind == "HGB":
            num = self._hgb_numeric(fv, eng)
            if np.isnan(num).any():
                num = np.where(np.isnan(num), self.medians, num)
            task = pd.Categorical(fv.task_type, categories=TASKS).codes.astype(np.float64)
            cols = [num, task[:, None]]
            if self.include_generator:
                cols.append(pd.Categorical(fv.model, categories=GENERATORS).codes.astype(np.float64)[:, None])
            return np.column_stack(cols)
        blocks = [self.resp_vec.transform(fv.response_text), _onehot(fv.task_type.rename("task_type"), TASKS)]
        if self.include_generator:
            blocks.append(_onehot(fv.model.rename("model"), GENERATORS))
        blocks.append(sp.csr_matrix(self.scaler_a.transform(eng[["log_response_words"]].to_numpy()).astype(np.float32)))
        if self.kind == "B":
            uniq = fv.drop_duplicates("source_id")
            smat = self.src_vec.transform(uniq.context_text)
            pos = pd.Series(np.arange(len(uniq)), index=uniq.source_id.to_numpy())
            blocks.append(smat[pos.loc[fv.source_id].to_numpy()])
            nb = np.column_stack([eng[B_NUMERIC].to_numpy(), self._cosine(fv)])
            blocks.append(sp.csr_matrix(self.scaler_b.transform(nb).astype(np.float32)))
        return sp.hstack(blocks, format="csr", dtype=np.float32)

    def categorical_mask(self) -> list[bool]:
        n_num = len(B_NUMERIC) + 2
        return [False] * n_num + [True] * (2 if self.include_generator else 1)

    def describe(self) -> dict:
        d = {"contract_id": CONTRACT_ID, "kind": self.kind, "include_generator": self.include_generator,
             "fit_source_sha256": self.fit_source_sha256, "fit_rows": self.fit_rows}
        if self.kind in ("A", "B"):
            d["response_vocabulary_size"] = len(self.resp_vec.vocabulary_)
        if self.kind in ("B", "HGB"):
            d["cosine_vocabulary_size"] = len(self.cos_vec.vocabulary_)
        if self.kind == "B":
            d["source_vocabulary_size"] = len(self.src_vec.vocabulary_)
        return d
