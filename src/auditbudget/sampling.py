"""Registered probability-sampling designs over source groups.

SRS: n distinct sources without replacement, inclusion probability n/N.
STRAT: independent SRS within task strata with fixed allocation n_h, inclusion probability n_h/N_h.
RNG: NumPy PCG64 seeded by SeedSequence(entropy=master seed, spawn_key=(design_code, budget, repetition)).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .utils import MASTER_SEED

DESIGN_CODES = {"SRS": 1, "STRAT": 2}
BUDGETS = (16, 32, 64, 128, 256)
REGISTERED_ALLOCATIONS = {16: (6, 5, 5), 32: (11, 11, 10), 64: (22, 21, 21), 128: (43, 43, 42), 256: (86, 85, 85), 450: (150, 150, 150)}


class DesignError(ValueError):
    pass


def rng_for(design: str, budget: int, repetition: int, master: int = MASTER_SEED) -> np.random.Generator:
    ss = np.random.SeedSequence(entropy=master, spawn_key=(DESIGN_CODES[design], int(budget), int(repetition)))
    return np.random.Generator(np.random.PCG64(ss))


def proportional_allocation(n: int, N_h: tuple[int, ...]) -> tuple[int, ...]:
    """Largest-remainder proportional allocation; remainder ties broken in stratum order (alphabetical tasks)."""
    N = sum(N_h)
    raw = [n * Nh / N for Nh in N_h]
    base = [int(np.floor(x)) for x in raw]
    order = sorted(range(len(raw)), key=lambda k: (-(raw[k] - base[k]), k))
    for k in order[: n - sum(base)]:
        base[k] += 1
    return tuple(base)


@dataclass(frozen=True)
class SRSDesign:
    N: int
    n: int

    def __post_init__(self):
        if not (isinstance(self.N, (int, np.integer)) and isinstance(self.n, (int, np.integer))):
            raise DesignError("N and n must be integers")
        if self.n > self.N:
            raise DesignError(f"n={self.n} exceeds N={self.N}")
        if self.n < 2 and self.n != self.N:
            raise DesignError("noncensus SRS needs n >= 2 for the variance estimator")

    @property
    def census(self) -> bool:
        return self.n == self.N

    def inclusion_probability(self) -> np.ndarray:
        return np.full(self.N, self.n / self.N)

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        if self.census:
            return np.arange(self.N)
        return np.sort(rng.choice(self.N, size=self.n, replace=False))


@dataclass(frozen=True)
class StratifiedDesign:
    strata: tuple  # tuple of index arrays (as tuples) partitioning 0..N-1
    n_h: tuple[int, ...]

    def __post_init__(self):
        if len(self.strata) != len(self.n_h):
            raise DesignError("one allocation per stratum required")
        allidx = np.concatenate([np.asarray(s) for s in self.strata])
        if len(np.unique(allidx)) != len(allidx):
            raise DesignError("strata overlap")
        for s, nh in zip(self.strata, self.n_h):
            if nh > len(s):
                raise DesignError(f"n_h={nh} exceeds N_h={len(s)}")
            if nh < 2 and nh != len(s):
                raise DesignError("noncensus strata need n_h >= 2")

    @property
    def N_h(self) -> tuple[int, ...]:
        return tuple(len(s) for s in self.strata)

    @property
    def N(self) -> int:
        return int(sum(self.N_h))

    @property
    def n(self) -> int:
        return int(sum(self.n_h))

    @property
    def census(self) -> bool:
        return all(nh == Nh for nh, Nh in zip(self.n_h, self.N_h))

    def inclusion_probability(self) -> np.ndarray:
        p = np.empty(self.N)
        for s, nh in zip(self.strata, self.n_h):
            p[np.asarray(s)] = nh / len(s)
        return p

    def draw(self, rng: np.random.Generator) -> list[np.ndarray]:
        out = []
        for s, nh in zip(self.strata, self.n_h):
            s = np.asarray(s)
            out.append(np.sort(s) if nh == len(s) else np.sort(rng.choice(s, size=nh, replace=False)))
        return out


def validate_sample(indices: np.ndarray, N: int) -> None:
    idx = np.asarray(indices)
    if idx.ndim != 1 or len(np.unique(idx)) != len(idx):
        raise DesignError("sampled source indices must be distinct")
    if len(idx) and (idx.min() < 0 or idx.max() >= N):
        raise DesignError("sampled index outside the frame")
