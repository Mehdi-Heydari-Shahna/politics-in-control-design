"""Election-preservation certificate (Theorem 3 in the Supplementary Information).

Given the election held by the exact teacher bank at one history and per-seat
bounds eps_i on the distance between each student's quantised command and its
teacher's, decide whether the student bank is *guaranteed* to elect the same
candidate.  The certificate only uses the teacher election and eps; it never
looks at the student commands, so it can be evaluated before deployment.

Assumptions (checked separately by ``same_structure``): the same seats are
valid, the same candidates are admitted with the same sponsor sets, the
weights and the previously applied command are the same in both banks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .election import ElectionResult


@dataclass
class Certificate:
    certified: bool
    winner: Optional[int]
    margins: Dict[int, float]          # S_W - S_R per rival R (teacher bank)
    bounds: Dict[int, float]           # B_R: worst-case erosion of that margin
    fragile: int                       # number of non-robust comparisons
    comparisons: int                   # total comparisons (i; j, k), j < k


def candidate_eps(result: ElectionResult, eps: Dict[int, float]) -> List[float]:
    """delta_j: bound on the movement of candidate j (min over its sponsors)."""
    return [min(eps[s] for s in c.sponsors) for c in result.candidates]


def distance_shift_bounds(result: ElectionResult, eps: Dict[int, float]) -> Dict[int, np.ndarray]:
    """delta_ij = 0 if voter i sponsors j, else eps_i + delta_j (Lemma 1)."""
    dc = candidate_eps(result, eps)
    out = {}
    for i in result.voters:
        out[i] = np.array([0.0 if i in c.sponsors else eps[i] + dc[j]
                           for j, c in enumerate(result.candidates)])
    return out


def comparison_robust(gap: float, shift: float, tol: float) -> bool:
    """True if s_tol(gap + x) is constant for all |x| <= shift (Lemma 2)."""
    lo, hi = gap - shift, gap + shift
    return (lo > tol) or (hi < -tol) or (lo >= -tol and hi <= tol)


def election_certificate(result: ElectionResult, eps: Dict[int, float], tie_tol: float,
                         weights: Optional[Dict[int, float]] = None) -> Certificate:
    """Score-margin certificate: certified iff S_W - S_R > B_R for every rival R."""
    m = len(result.candidates)
    W = result.winner
    if W is None or m == 0:
        return Certificate(False, W, {}, {}, 0, 0)
    w = {i: 1.0 for i in result.voters} if weights is None else weights
    shift = distance_shift_bounds(result, eps)

    robust: Dict[tuple, bool] = {}
    n_frag = 0
    n_cmp = 0
    for i in result.voters:
        d = result.distances[i]
        for j in range(m):
            for k in range(j + 1, m):
                r = comparison_robust(d[k] - d[j], shift[i][j] + shift[i][k], tie_tol)
                robust[(i, j, k)] = robust[(i, k, j)] = r
                n_cmp += 1
                n_frag += (not r)

    margins, bounds = {}, {}
    ok = True
    for R in range(m):
        if R == W:
            continue
        B = 0.0
        for i in result.voters:
            if not robust[(i, W, R)]:
                B += 2.0 * w[i]
            for k in range(m):
                if k in (W, R):
                    continue
                if not robust[(i, W, k)]:
                    B += w[i]
                if not robust[(i, R, k)]:
                    B += w[i]
        margins[R] = float(result.scores[W] - result.scores[R])
        bounds[R] = B
        if not margins[R] > B:
            ok = False
    return Certificate(ok, W, margins, bounds, n_frag, n_cmp)


def eligibility_certified(result: ElectionResult, eps: Dict[int, float]) -> List[bool]:
    """Admission is preserved for candidate j if its margin exceeds delta_j."""
    dc = candidate_eps(result, eps)
    return [abs(c.margin) > dc[j] for j, c in enumerate(result.candidates)]


def same_structure(a: ElectionResult, b: ElectionResult) -> bool:
    """Same voters and the same admitted candidates with the same sponsor sets."""
    if a.voters != b.voters:
        return False
    sa = sorted(tuple(c.sponsors) for c in a.candidates)
    sb = sorted(tuple(c.sponsors) for c in b.candidates)
    return sa == sb


def winner_sponsors(result: ElectionResult) -> Optional[tuple]:
    if result.winner is None:
        return None
    return tuple(result.candidates[result.winner].sponsors)
