"""Registered candidate predictors, resource measurement and the tune-log-loss selection rule."""
from __future__ import annotations

import hashlib
import threading
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from .features import FeatureBuilder
from .metrics import log_loss

SEED = 20261012
FAMILY_RANK = {"overall_prior": 0, "cell_prior": 1, "logistic_A": 2, "logistic_B": 3, "hgb": 4}


class ResourceMonitor:
    """Samples this process's RSS every `interval` seconds; reports peak increase over the starting RSS."""

    def __init__(self, interval: float = 0.02):
        self.interval = interval
        self.proc = psutil.Process()

    def __enter__(self):
        self.start_rss = self.proc.memory_info().rss
        self.peak = self.start_rss
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self.t0 = time.perf_counter()
        self.cpu0 = time.process_time()
        self._t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            self._stop.wait(self.interval)

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)
        self.wall_seconds = time.perf_counter() - self.t0
        self.cpu_seconds = time.process_time() - self.cpu0
        self.peak_extra_rss_mib = (self.peak - self.start_rss) / 2**20
        self.peak_rss_mib = self.peak / 2**20
        return False


@dataclass
class Candidate:
    config_id: str
    family: str
    params: dict
    include_generator: bool = True
    builder: FeatureBuilder | None = None
    model: object = None
    prior: dict = field(default_factory=dict)
    n_features: int = 0
    converged: bool | None = None
    n_iter: int | None = None
    warnings: list = field(default_factory=list)

    def fit(self, fv: pd.DataFrame, eng: pd.DataFrame, y: np.ndarray) -> "Candidate":
        y = np.asarray(y, dtype=np.int64)
        if self.family == "overall_prior":
            self.prior = {"overall": (y.sum() + 1.0) / (len(y) + 2.0), "n": int(len(y)), "pos": int(y.sum())}
            self.n_features = 0
        elif self.family == "cell_prior":
            overall = (y.sum() + 1.0) / (len(y) + 2.0)
            keys = fv.task_type + "|" + (fv.model if self.include_generator else "ALL")
            g = pd.DataFrame({"k": keys.to_numpy(), "y": y}).groupby("k").y.agg(["sum", "size"])
            self.prior = {"overall": overall, "cells": {k: (r["sum"] + 1.0) / (r["size"] + 2.0) for k, r in g.iterrows()}}
            self.n_features = len(g)
        else:
            kind = {"logistic_A": "A", "logistic_B": "B", "hgb": "HGB"}[self.family]
            self.builder = FeatureBuilder(kind, include_generator=self.include_generator).fit(fv, eng)
            X = self.builder.transform(fv, eng)
            self.n_features = X.shape[1]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                if self.family.startswith("logistic"):
                    self.model = LogisticRegression(C=self.params["C"], l1_ratio=0.0, solver="liblinear", max_iter=2000,
                                                    random_state=SEED).fit(X, y)
                    self.n_iter = int(np.max(self.model.n_iter_))
                    self.converged = self.n_iter < 2000
                else:
                    self.model = HistGradientBoostingClassifier(
                        learning_rate=0.05, max_iter=150, early_stopping=False, max_leaf_nodes=self.params["max_leaf_nodes"],
                        l2_regularization=self.params["l2_regularization"], categorical_features=self.builder.categorical_mask(),
                        random_state=SEED).fit(X, y)
                    self.n_iter = int(self.model.n_iter_)
                    self.converged = True  # fixed iteration count, no early stopping by design
            self.warnings = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
            if self.warnings:
                self.converged = False
        return self

    def predict_proba(self, fv: pd.DataFrame, eng: pd.DataFrame) -> np.ndarray:
        if self.family == "overall_prior":
            return np.full(len(fv), self.prior["overall"])
        if self.family == "cell_prior":
            keys = fv.task_type + "|" + (fv.model if self.include_generator else "ALL")
            return keys.map(self.prior["cells"]).fillna(self.prior["overall"]).to_numpy(dtype=np.float64)
        X = self.builder.transform(fv, eng)
        return self.model.predict_proba(X)[:, 1].astype(np.float64)

    def fingerprint(self) -> str:
        """Hash of fitted parameters (used to prove calibration never refits the base model)."""
        h = hashlib.sha256()
        if self.family in ("overall_prior", "cell_prior"):
            h.update(repr(sorted(self.prior.items(), key=lambda kv: kv[0])).encode())
        elif self.family.startswith("logistic"):
            h.update(self.model.coef_.tobytes())
            h.update(self.model.intercept_.tobytes())
            h.update(repr(sorted(self.builder.resp_vec.vocabulary_.items())).encode())
        else:
            h.update(repr([(p.tolist() if hasattr(p, "tolist") else p) for p in [self.model.n_iter_]]).encode())
            for preds in self.model._predictors:
                for tree in preds:
                    h.update(tree.nodes.tobytes())
        return h.hexdigest()

    def tie_key(self) -> tuple:
        p = self.params
        return (FAMILY_RANK[self.family], p.get("C", 0.0), p.get("max_leaf_nodes", 0), p.get("l2_regularization", 0.0))


def select(results: pd.DataFrame, tolerance: float = 1e-4) -> str:
    """Lowest tune log loss among successful configurations; within `tolerance` use the registered simplicity order."""
    ok = results[results.status == "success"].copy()
    best = ok.tune_log_loss.min()
    near = ok[ok.tune_log_loss <= best + tolerance]
    near = near.assign(_k=[tuple(k) for k in near.tie_key])
    return near.sort_values("_k").config_id.iloc[0]


def tune_loss(y, p) -> float:
    return log_loss(y, p)
