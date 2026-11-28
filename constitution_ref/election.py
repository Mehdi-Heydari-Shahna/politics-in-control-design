"""Provisional election: an executable specification.

One deployed sample, as specified in Methods ("Election rule"):

1. A nomination is *valid* if it is finite and current (age <= max_age samples).
   Invalid or missing nominations abstain: that seat neither nominates nor votes.
2. Valid nominations are quantised to the actuator resolution. The quantised
   vector is the canonical command; identical canonical vectors merge into one
   candidate whose sponsor set lists every nominating seat.
3. Each candidate is admitted or rejected *whole* by the common admissibility
   check. Rejected nominations are not candidates, but their seats still vote.
4. Each valid voter ranks the admitted candidates by distance from its own
   canonical command in the frozen actuator-scaled metric
   d(a, b) = || (a - b) / scale ||_2.
5. Rank scores: voter i gives candidate j one point for every other candidate k
   it places strictly farther away, half a point for every tie. With m distinct
   candidates and no ties this awards m-1, ..., 0 points; tied ranks receive the
   average of the points they span.  Two distances count as tied when they
   differ by at most ``tie_tol``.
6. The candidate with the highest weighted score wins.  Ties are broken by
   proximity to the previously applied command, then by ascending
   lexicographic order of the quantised physical coordinates.
7. With no admitted candidate the election returns ``None`` and the caller
   must apply the certified backup.

The module has no dependencies beyond numpy so that the same file can be
audited, unit-tested and timed on the target processor.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------
# Configuration and inputs
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ElectionConfig:
    """Frozen parameters of the election (fixed before any test data are seen)."""

    scale: np.ndarray            # actuator scaling for the metric (same units as u)
    resolution: np.ndarray       # actuator command resolution used for quantisation
    tie_tol: float = 0.0         # distance tie tolerance tau (metric units)
    score_tol: float = 1e-9      # score tie tolerance (points)
    max_age: int = 0             # nominations older than this many samples are stale

    def __post_init__(self) -> None:
        if np.any(np.asarray(self.scale) <= 0):
            raise ValueError("scale must be positive")
        if np.any(np.asarray(self.resolution) <= 0):
            raise ValueError("resolution must be positive")
        if self.tie_tol < 0 or self.score_tol < 0:
            raise ValueError("tolerances must be non-negative")


@dataclass(frozen=True)
class Nomination:
    seat: int                          # seat index 0..n-1
    command: Optional[np.ndarray]      # proposed actuator vector, or None if missing
    stamp: int                         # sample index at which it was computed


# admit(u) -> (admitted?, signed admissibility margin in metric units)
AdmitFn = Callable[[np.ndarray], Tuple[bool, float]]


@dataclass
class Candidate:
    key: Tuple[int, ...]               # quantised integer grid coordinates
    vector: np.ndarray                 # canonical command (key * resolution)
    sponsors: List[int]                # seats that nominated this vector
    admitted: bool
    margin: float                      # admissibility margin (metric units)


@dataclass
class ElectionResult:
    winner: Optional[int]                      # index into ``candidates`` (admitted list)
    candidates: List[Candidate]                # admitted candidates only, in canonical order
    rejected: List[Candidate]                  # valid but inadmissible nominations
    voters: List[int]                          # valid seats (all vote)
    abstainers: List[int]                      # invalid or missing seats
    preferences: Dict[int, np.ndarray]         # canonical command of each voter
    scores: np.ndarray                         # weighted rank score per admitted candidate
    points: Dict[int, np.ndarray]              # per-voter points per admitted candidate
    first_choice: Dict[int, int]               # voter -> index of its top-ranked candidate
    tie_break: str                             # 'none' | 'proximity' | 'lexicographic'
    distances: Dict[int, np.ndarray] = field(default_factory=dict)

    @property
    def winner_vector(self) -> Optional[np.ndarray]:
        return None if self.winner is None else self.candidates[self.winner].vector


# --------------------------------------------------------------------------
# Elementary operations
# --------------------------------------------------------------------------
def metric(a: np.ndarray, b: np.ndarray, scale: np.ndarray) -> float:
    """Frozen actuator-scaled distance d(a, b) = ||(a - b) / scale||_2."""
    return float(np.linalg.norm((np.asarray(a, float) - np.asarray(b, float)) / scale))


def quantise(u: np.ndarray, resolution: np.ndarray) -> Tuple[Tuple[int, ...], np.ndarray]:
    """Canonical form of a command on the actuator resolution grid."""
    key = tuple(int(v) for v in np.round(np.asarray(u, float) / resolution))
    return key, np.asarray(key, float) * resolution


def tie_indicator(x: float, tol: float) -> float:
    """s_tau(x): 1 if x > tol, 1/2 if |x| <= tol, 0 if x < -tol."""
    if x > tol:
        return 1.0
    if x < -tol:
        return 0.0
    return 0.5


def is_valid(nom: Nomination, now: int, max_age: int) -> bool:
    if nom.command is None:
        return False
    u = np.asarray(nom.command, float)
    if not np.all(np.isfinite(u)):
        return False
    age = now - nom.stamp
    return 0 <= age <= max_age


# --------------------------------------------------------------------------
# The election
# --------------------------------------------------------------------------
def elect(
    nominations: Sequence[Nomination],
    admit: AdmitFn,
    cfg: ElectionConfig,
    now: int,
    u_prev: Optional[np.ndarray] = None,
    weights: Optional[Dict[int, float]] = None,
) -> ElectionResult:
    """Run one provisional election.  See the module docstring for the rule."""
    scale = np.asarray(cfg.scale, float)
    res = np.asarray(cfg.resolution, float)

    seats = sorted({n.seat for n in nominations})
    if len(seats) != len(nominations):
        raise ValueError("each seat may submit at most one nomination per sample")

    voters: List[int] = []
    abstainers: List[int] = []
    prefs: Dict[int, np.ndarray] = {}
    by_key: Dict[Tuple[int, ...], List[int]] = {}
    key_vec: Dict[Tuple[int, ...], np.ndarray] = {}

    for nom in sorted(nominations, key=lambda n: n.seat):
        if not is_valid(nom, now, cfg.max_age):
            abstainers.append(nom.seat)
            continue
        key, vec = quantise(nom.command, res)
        voters.append(nom.seat)
        prefs[nom.seat] = vec
        by_key.setdefault(key, []).append(nom.seat)
        key_vec[key] = vec

    admitted: List[Candidate] = []
    rejected: List[Candidate] = []
    for key in sorted(by_key):                       # canonical (lexicographic) order
        vec = key_vec[key]
        ok, margin = admit(vec)
        cand = Candidate(key=key, vector=vec, sponsors=sorted(by_key[key]),
                         admitted=bool(ok), margin=float(margin))
        (admitted if ok else rejected).append(cand)

    m = len(admitted)
    w = {i: 1.0 for i in voters} if weights is None else {i: float(weights.get(i, 0.0)) for i in voters}
    if any(v < 0 for v in w.values()):
        raise ValueError("voting weights must be non-negative")

    points: Dict[int, np.ndarray] = {}
    dists: Dict[int, np.ndarray] = {}
    first: Dict[int, int] = {}
    scores = np.zeros(m)

    if m == 0:
        return ElectionResult(None, admitted, rejected, voters, abstainers, prefs,
                              scores, points, first, "none", dists)

    for i in voters:
        d = np.array([metric(prefs[i], c.vector, scale) for c in admitted])
        dists[i] = d
        pts = np.zeros(m)
        for j in range(m):
            for k in range(m):
                if k != j:
                    pts[j] += tie_indicator(d[k] - d[j], cfg.tie_tol)
        points[i] = pts
        scores += w[i] * pts
        # first choice: nearest admitted candidate, ties by canonical order
        first[i] = int(np.argmin(d))

    best = float(np.max(scores))
    tied = [j for j in range(m) if scores[j] >= best - cfg.score_tol]
    tie_break = "none"
    if len(tied) > 1 and u_prev is not None:
        prox = np.array([metric(admitted[j].vector, u_prev, scale) for j in tied])
        near = float(np.min(prox))
        tied = [j for j, p in zip(tied, prox) if p <= near + cfg.tie_tol]
        tie_break = "proximity"
    if len(tied) > 1:
        tied = [min(tied, key=lambda j: admitted[j].key)]
        tie_break = "lexicographic"
    winner = tied[0]
    return ElectionResult(winner, admitted, rejected, voters, abstainers, prefs,
                          scores, points, first, tie_break, dists)


# --------------------------------------------------------------------------
# Analysis helper: the frozen "4-to-1 split" rule (not part of the controller)
# --------------------------------------------------------------------------
def four_to_one_split(commands: Dict[int, np.ndarray], scale: np.ndarray,
                      bloc_radius: float, separation: float) -> Optional[Tuple[List[int], int]]:
    """Return (bloc, dissenter) if the nominations form a 4-to-1 split.

    Single-linkage clusters at ``bloc_radius``; a split exists when one cluster
    holds four seats, the fifth seat is alone, and the dissenter lies farther
    than ``separation`` from every bloc member.  Ballot verification is done
    separately (see ``bloc_ballots_agree``).
    """
    seats = sorted(commands)
    if len(seats) != 5:
        return None
    parent = {s: s for s in seats}

    def find(s: int) -> int:
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    for a in seats:
        for b in seats:
            if a < b and metric(commands[a], commands[b], scale) <= bloc_radius:
                parent[find(a)] = find(b)
    groups: Dict[int, List[int]] = {}
    for s in seats:
        groups.setdefault(find(s), []).append(s)
    sizes = sorted(len(g) for g in groups.values())
    if sizes != [1, 4]:
        return None
    bloc = next(g for g in groups.values() if len(g) == 4)
    dissenter = next(g for g in groups.values() if len(g) == 1)[0]
    if min(metric(commands[dissenter], commands[b], scale) for b in bloc) <= separation:
        return None
    return sorted(bloc), dissenter


def bloc_ballots_agree(result: ElectionResult, bloc: Sequence[int], dissenter: int) -> bool:
    """True if every bloc voter ranks every bloc candidate above the dissenter's."""
    idx_of = {}
    for j, c in enumerate(result.candidates):
        for s in c.sponsors:
            idx_of[s] = j
    if dissenter not in idx_of:
        return False
    jd = idx_of[dissenter]
    for i in bloc:
        d = result.distances[i]
        for b in bloc:
            if b in idx_of and not d[idx_of[b]] < d[jd]:
                return False
    return True
