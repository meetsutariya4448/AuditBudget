"""Label-independent source-content audit: canonicalization, exact and near-duplicate components.

Near-duplicate rule (protocol): word 5-shingle sets, exact Jaccard >= threshold, both sources >= 50 canonical word
tokens; shorter sources participate through exact canonical equality only. Jaccard is computed exactly for every pair
via sparse incidence products (no approximate MinHash).
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd
import scipy.sparse as sp

SHINGLE = 5
MIN_TOKENS = 50
_WS = re.compile(r"\s+")
_TOK = re.compile(r"\w+")


def canonicalize(text: str) -> str:
    return _WS.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def tokens(canonical: str) -> list[str]:
    return _TOK.findall(canonical)


def shingles(toks: list[str], k: int = SHINGLE) -> set[str]:
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def pairwise_jaccard(shingle_sets: list[set[str]], eligible: np.ndarray, min_jaccard: float = 0.5) -> pd.DataFrame:
    """Exact Jaccard for every eligible pair with at least one shared shingle; returns pairs >= min_jaccard (i<j)."""
    vocab: dict[str, int] = {}
    indptr, indices = [0], []
    for s, ok in zip(shingle_sets, eligible):
        if ok:
            for sh in s:
                indices.append(vocab.setdefault(sh, len(vocab)))
        indptr.append(len(indices))
    X = sp.csr_matrix((np.ones(len(indices), dtype=np.int32), np.array(indices, dtype=np.int64), np.array(indptr)),
                      shape=(len(shingle_sets), max(len(vocab), 1)))
    sizes = np.asarray(X.sum(axis=1)).ravel()
    inter = (X @ X.T).tocoo()
    mask = inter.row < inter.col
    i, j, c = inter.row[mask], inter.col[mask], inter.data[mask].astype(np.float64)
    jac = c / (sizes[i] + sizes[j] - c)
    keep = jac >= min_jaccard
    return pd.DataFrame({"i": i[keep], "j": j[keep], "intersection": c[keep].astype(np.int64), "jaccard": jac[keep]})


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def components(n: int, edges: list[tuple[int, int]]) -> np.ndarray:
    uf = UnionFind(n)
    for a, b in edges:
        uf.union(a, b)
    return np.array([uf.find(k) for k in range(n)])


def content_audit(sources: pd.DataFrame, official_split: pd.Series) -> dict:
    """Return per-source canonical stats, pair table and component labels under P90/P95/EXACT.

    `sources` must have source_id, task_type, context_text (question already inside QA JSON).
    `official_split` maps source_id -> 'train'/'test'. No reference labels are used.
    """
    src = sources.reset_index(drop=True)
    canon = src.context_text.map(canonicalize)
    toks = canon.map(tokens)
    n_tok = toks.map(len).to_numpy()
    eligible = n_tok >= MIN_TOKENS
    sh = [shingles(t) if ok else set() for t, ok in zip(toks, eligible)]
    pairs = pairwise_jaccard(sh, eligible, min_jaccard=0.5)

    # exact canonical equality (all sources, any length)
    exact_edges = []
    first: dict[str, int] = {}
    for k, c in enumerate(canon):
        if c in first:
            exact_edges.append((first[c], k))
        else:
            first[c] = k
    exact_pairs = set()
    groups: dict[str, list[int]] = {}
    for k, c in enumerate(canon):
        groups.setdefault(c, []).append(k)
    for members in groups.values():
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                exact_pairs.add((members[a], members[b]))

    comp = {
        "EXACT": components(len(src), exact_edges),
        "P95": components(len(src), exact_edges + list(zip(pairs.i[pairs.jaccard >= 0.95], pairs.j[pairs.jaccard >= 0.95]))),
        "P90": components(len(src), exact_edges + list(zip(pairs.i[pairs.jaccard >= 0.90], pairs.j[pairs.jaccard >= 0.90]))),
    }
    split = src.source_id.map(official_split).to_numpy()
    per_source = pd.DataFrame({"source_id": src.source_id, "task_type": src.task_type, "official_split": split,
                               "n_canonical_tokens": n_tok, "near_dup_eligible": eligible,
                               "canonical_sha256": canon.map(lambda c: __import__("hashlib").sha256(c.encode()).hexdigest())})
    for pol, lab in comp.items():
        # canonical component id = smallest source_id (string order) among members
        cid = pd.Series(src.source_id.to_numpy()).groupby(lab).transform("min").to_numpy()
        per_source[f"component_{pol}"] = cid
    pairs = pairs.assign(source_i=src.source_id.to_numpy()[pairs.i], source_j=src.source_id.to_numpy()[pairs.j],
                         task_i=src.task_type.to_numpy()[pairs.i], task_j=src.task_type.to_numpy()[pairs.j],
                         split_i=split[pairs.i], split_j=split[pairs.j])
    exact_df = pd.DataFrame(sorted(exact_pairs), columns=["i", "j"])
    if len(exact_df):
        exact_df = exact_df.assign(task_i=src.task_type.to_numpy()[exact_df.i], task_j=src.task_type.to_numpy()[exact_df.j],
                                   split_i=split[exact_df.i], split_j=split[exact_df.j])
    return {"per_source": per_source, "pairs": pairs, "exact_pairs": exact_df}


def summarize_audit(audit: dict) -> pd.DataFrame:
    ps, pairs, ex = audit["per_source"], audit["pairs"], audit["exact_pairs"]
    rows = []
    for task, g in ps.groupby("task_type"):
        rows.append({"section": "tokens", "task_type": task, "metric": "sources", "value": len(g)})
        rows.append({"section": "tokens", "task_type": task, "metric": "near_dup_eligible_sources", "value": int(g.near_dup_eligible.sum())})
        for q in (0.0, 0.5, 1.0):
            rows.append({"section": "tokens", "task_type": task, "metric": f"canonical_tokens_q{int(q*100)}", "value": float(g.n_canonical_tokens.quantile(q))})
    rows.append({"section": "exact", "task_type": "all", "metric": "exact_canonical_pairs", "value": len(ex)})
    rows.append({"section": "exact", "task_type": "all", "metric": "exact_pairs_cross_official_split",
                 "value": int((ex.split_i != ex.split_j).sum()) if len(ex) else 0})
    for thr in (0.5, 0.8, 0.9, 0.95):
        sel = pairs[pairs.jaccard >= thr]
        rows.append({"section": "near", "task_type": "all", "metric": f"pairs_jaccard_ge_{thr}", "value": len(sel)})
        rows.append({"section": "near", "task_type": "all", "metric": f"pairs_jaccard_ge_{thr}_cross_task", "value": int((sel.task_i != sel.task_j).sum())})
        rows.append({"section": "near", "task_type": "all", "metric": f"pairs_jaccard_ge_{thr}_cross_official_split", "value": int((sel.split_i != sel.split_j).sum())})
        rows.append({"section": "near", "task_type": "all", "metric": f"pairs_jaccard_ge_{thr}_both_test", "value": int(((sel.split_i == "test") & (sel.split_j == "test")).sum())})
    for pol in ("EXACT", "P95", "P90"):
        sizes = ps.groupby(f"component_{pol}").size()
        comp_split = ps.groupby(f"component_{pol}").official_split.nunique()
        comp_task = ps.groupby(f"component_{pol}").task_type.nunique()
        rows += [
            {"section": f"components_{pol}", "task_type": "all", "metric": "components", "value": len(sizes)},
            {"section": f"components_{pol}", "task_type": "all", "metric": "multi_source_components", "value": int((sizes > 1).sum())},
            {"section": f"components_{pol}", "task_type": "all", "metric": "sources_in_multi_source_components", "value": int(sizes[sizes > 1].sum())},
            {"section": f"components_{pol}", "task_type": "all", "metric": "max_component_size", "value": int(sizes.max())},
            {"section": f"components_{pol}", "task_type": "all", "metric": "components_spanning_train_and_test", "value": int((comp_split > 1).sum())},
            {"section": f"components_{pol}", "task_type": "all", "metric": "components_spanning_tasks", "value": int((comp_task > 1).sum())},
        ]
    return pd.DataFrame(rows)
