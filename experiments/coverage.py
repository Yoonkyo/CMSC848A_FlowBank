"""Exact, vectorised re-implementation of CuraFlow's size-k oracle-coverage selection.

Semantics match CuraFlow/k_coverage_selection.py exactly (verified against it in
P2 by `verify_against_curaflow`):
  * Coverage(S) = mean_q max_{w in S} score[w][q]
  * combinations are enumerated in itertools (lexicographic) order of the pool labels;
    the first combo reaching the best coverage is kept, and a later tied combo replaces
    it only if its mean pairwise Pearson correlation is lower by > 1e-12
  * correlation = np.corrcoef over the (possibly perturbed / resampled) score matrix, NaN -> 0
  * k* = smallest k whose float coverage >= tau * float pool ceiling (Eq. 5)

Scores in the MATH pool are multiples of 1/3 (ScoreFlow averages 3 runs), so coverage is
computed exactly in integer "thirds" (U = 3*S); the float coverage of the *chosen* combo
is then recomputed exactly the way CuraFlow does, so k* uses identical float comparisons.
"""
from __future__ import annotations

import itertools
from functools import lru_cache
from math import comb

import numpy as np

UNITS = 3  # scores are multiples of 1/UNITS


def to_units(S: np.ndarray) -> np.ndarray:
    U = S * UNITS
    if not np.allclose(U, np.round(U)):
        raise ValueError("scores are not multiples of 1/3; generalise UNITS")
    return np.round(U).astype(np.uint8)


@lru_cache(maxsize=None)
def combos_array(n: int, k: int) -> np.ndarray:
    """All size-k combinations of range(n) in itertools order, as (C(n,k), k) int16."""
    cnt = comb(n, k)
    flat = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(n), k)),
                       dtype=np.int16, count=cnt * k)
    arr = flat.reshape(cnt, k)
    arr.setflags(write=False)
    return arr


def maxvecs(U: np.ndarray, combos: np.ndarray, start=0, stop=None) -> np.ndarray:
    """Per-combo per-query max (uint8) for combos[start:stop]."""
    c = combos[start:stop]
    m = U[c[:, 0]].copy()
    for j in range(1, c.shape[1]):
        np.maximum(m, U[c[:, j]], out=m)
    return m


def all_coverages(U: np.ndarray, k: int, chunk: int = 200_000) -> np.ndarray:
    """Integer coverage (in thirds) of every size-k combo of the pool (int32)."""
    combos = combos_array(U.shape[0], k)
    out = np.empty(len(combos), dtype=np.int32)
    for s in range(0, len(combos), chunk):
        out[s:s + chunk] = maxvecs(U, combos, s, s + chunk).sum(1, dtype=np.int32)
    return out


def corr_matrix(S: np.ndarray) -> np.ndarray:
    if S.shape[0] < 2:
        return np.ones((1, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(S)
    return np.where(np.isnan(C), 0.0, C)


def mean_pair_corr(corr: np.ndarray, combo) -> float:
    k = len(combo)
    if k < 2:
        return 0.0
    idx = np.asarray(combo)
    block = corr[np.ix_(idx, idx)]
    return float(block[np.triu_indices(k, k=1)].mean())


def tie_break(tied_combos: np.ndarray, corr: np.ndarray):
    """CuraFlow's update rule over tied combos given in lexicographic order."""
    chosen, best_corr = None, np.inf
    for i, c in enumerate(tied_combos):
        ac = mean_pair_corr(corr, c)
        if chosen is None:
            chosen, best_corr = i, ac
        elif ac < best_corr - 1e-12:
            chosen, best_corr = i, ac
    return chosen, best_corr


def float_coverage(S: np.ndarray, combo) -> float:
    return float(S[list(combo)].max(axis=0).mean())


def pool_ceiling(S: np.ndarray) -> float:
    return float(S.max(axis=0).mean())


class Selection:
    """Per-k best combo (+ ties) for one score matrix, with optional workflow exclusions."""

    def __init__(self, S: np.ndarray, labels, ks, covs=None, exclude=(), corr=None):
        self.S, self.labels = S, list(labels)
        self.U = to_units(S)
        n = S.shape[0]
        self.corr = corr if corr is not None else corr_matrix(S)
        keep = np.ones(n, bool)
        keep[list(exclude)] = False
        self.keep = keep
        self.ceiling = pool_ceiling(S[keep])
        self.per_k = {}
        for k in ks:
            if k > keep.sum():
                break
            cov = covs[k] if covs is not None else all_coverages(self.U, k)
            combos = combos_array(n, k)
            elig = np.ones(len(combos), bool)
            for w in exclude:
                elig &= ~(combos == w).any(1)
            best = cov[elig].max()
            tied = np.nonzero(elig & (cov == best))[0]
            ci, bc = tie_break(combos[tied], self.corr)
            combo = tuple(int(x) for x in combos[tied[ci]])
            self.per_k[k] = dict(
                k=k, units=int(best), coverage=float_coverage(S, combo), combo=combo,
                members=[self.labels[i] for i in combo], n_ties=len(tied) - 1,
                tie_corr=bc if k >= 2 else 0.0,
                tied_combos=[tuple(int(x) for x in combos[t]) for t in tied])

    def k_star(self, tau: float):
        target = tau * self.ceiling
        for k in sorted(self.per_k):
            if self.per_k[k]["coverage"] >= target:
                return k
        return None  # not reached within computed ks


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)
