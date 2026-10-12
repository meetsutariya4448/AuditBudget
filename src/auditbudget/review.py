"""Review gateway: the only path from the evaluator's reference store to an estimator.

The evaluator builds a ReviewGateway around full reference arrays, registers the sampled source indices for one
repetition, and asks for a RevealedSample. Only labels of exactly the registered sampled sources are copied out
(read-only). Requests for any other source raise UnrevealedAccessError. Estimators accept RevealedSample objects and
reject raw arrays, DataFrames and gateway objects.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class UnrevealedAccessError(PermissionError):
    pass


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class RevealedSample:
    """Reference labels for the sampled sources only. labels_*: shape (n, 6) in the fixed generator order."""
    indices: np.ndarray
    N: int
    labels_primary: np.ndarray
    labels_nonimplicit: np.ndarray
    eligible_good: np.ndarray
    strata: np.ndarray | None = None
    design: str = "SRS"
    _issued_by_gateway: bool = field(default=False, repr=False)

    @property
    def n(self) -> int:
        return int(len(self.indices))

    @property
    def labels_revealed(self) -> int:
        return int(self.labels_primary.size)


class ReviewGateway:
    def __init__(self, labels_primary: np.ndarray, labels_nonimplicit: np.ndarray, eligible_good: np.ndarray, strata: np.ndarray | None = None):
        if labels_primary.shape != labels_nonimplicit.shape or labels_primary.shape != eligible_good.shape:
            raise ValueError("reference arrays must align")
        self.__primary = np.array(labels_primary, copy=True)
        self.__nonimplicit = np.array(labels_nonimplicit, copy=True)
        self.__eligible = np.array(eligible_good, copy=True)
        self.__strata = None if strata is None else np.array(strata, copy=True)
        self.N = int(labels_primary.shape[0])
        self.__registered: frozenset[int] | None = None
        self.labels_revealed_total = 0
        self.reveal_calls = 0

    def register_sample(self, indices) -> None:
        idx = np.asarray(indices, dtype=np.int64)
        if len(np.unique(idx)) != len(idx) or (len(idx) and (idx.min() < 0 or idx.max() >= self.N)):
            raise UnrevealedAccessError("invalid sample registration")
        self.__registered = frozenset(int(i) for i in idx)

    def reveal(self, indices, design: str = "SRS") -> RevealedSample:
        if self.__registered is None:
            raise UnrevealedAccessError("no sample registered for review")
        idx = np.asarray(indices, dtype=np.int64)
        outside = [int(i) for i in idx if int(i) not in self.__registered]
        if outside:
            raise UnrevealedAccessError(f"{len(outside)} requested sources were not sampled; their labels stay unrevealed")
        self.reveal_calls += 1
        self.labels_revealed_total += int(idx.size * self.__primary.shape[1])
        return RevealedSample(indices=_ro(idx), N=self.N, labels_primary=_ro(self.__primary[idx]),
                              labels_nonimplicit=_ro(self.__nonimplicit[idx]), eligible_good=_ro(self.__eligible[idx]),
                              strata=None if self.__strata is None else _ro(self.__strata[idx]), design=design, _issued_by_gateway=True)

    def eligibility_frame(self) -> np.ndarray:
        """Full-frame quality eligibility (reference-side metadata, no grounding labels).

        Exposed only for the registered good-only weighted sensitivity, which requires known full-frame weights
        (protocol decision D06; an operationally unavailable assumption that is disclosed)."""
        return _ro(self.__eligible)
