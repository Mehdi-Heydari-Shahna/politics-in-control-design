"""Minority right of appeal and deadline protocol: an executable specification.

After the provisional election (``election.elect``) the incumbent is the
equal-vote winner.  For one deployed sample:

* Petitions.  Any valid voter whose first choice among the admitted candidates
  lost may petition for that candidate.  Duplicate petitions merge.  The vote
  tally does not gate a petition: the least-supported admitted candidate can be
  heard.
* Trigger.  A frozen causal predictor scores each petition with the predicted
  cost advantage A(c) ~ J(w) - J(c).  The highest-scoring petition is heard if
  A(c) > trigger and the remaining time covers the audit budget.  Ties are
  resolved by the election's tie-break chain.
* Audit.  The audit returns a valid upper bound U(c) on the challenger's
  worst-case H-step cost and a valid lower bound L(w) on the incumbent's.  The
  challenger takes authority for this sample only if U(c) + margin <= L(w),
  which implies J(c) <= J(w) - margin (Proposition 2).
* Audits that are not upheld, overrun their slot or return non-finite bounds
  keep the incumbent.  With no admissible incumbent the certified backup is
  applied.  (The caller applies the backup if no command is committed by the
  actuation deadline.)  Whether a non-upheld appeal was *rejected* or merely
  *inconclusive* is decided offline by ``classify_not_upheld``.

Every deployed sample produces a ``SampleLog`` with the fields required by the
brief: winner, votes, whether a challenger was heard, audit result,
admissibility margin and elapsed time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .election import ElectionConfig, ElectionResult, Nomination, AdmitFn, elect, metric


@dataclass(frozen=True)
class AppealConfig:
    trigger: float          # kappa: minimum predicted advantage to grant a hearing
    margin: float           # eta > 0: burden of proof carried by the challenger
    audit_time: float       # time reserved for one audit (s)
    backup_time: float      # time reserved for applying the backup (s)

    def __post_init__(self) -> None:
        if self.margin <= 0:
            raise ValueError("the override margin eta must be positive")


class AuditTimeout(Exception):
    """Raised by an audit implementation that cannot finish in its budget."""


# predictor(candidate_vector, incumbent_vector) -> predicted advantage J(w) - J(c)
PredictorFn = Callable[[np.ndarray, np.ndarray], float]
# bound(vector, side) -> valid bound on worst-case H-step cost; side in {"lower", "upper"}
BoundFn = Callable[[np.ndarray, str], float]


@dataclass
class SampleLog:
    applied: np.ndarray
    source: str                     # 'incumbent' | 'challenger' | 'backup'
    winner_sponsors: List[int]
    scores: List[float]
    heard: bool
    audit: str                      # 'upheld' | 'not_upheld' | 'timeout' | 'not_triggered'
                                    # | 'no_petition' | 'no_time' | 'no_incumbent'
    challenger_sponsors: List[int] = field(default_factory=list)
    bounds: Dict[str, float] = field(default_factory=dict)
    margin_applied: float = float("nan")
    elapsed: float = 0.0
    tie_break: str = "none"


def petitions(result: ElectionResult) -> List[int]:
    """Indices of admitted candidates that are some valid voter's losing first choice."""
    if result.winner is None:
        return []
    return sorted({j for j in result.first_choice.values() if j != result.winner})


def _order_key(result: ElectionResult, j: int, u_prev: Optional[np.ndarray], scale: np.ndarray):
    prox = 0.0 if u_prev is None else metric(result.candidates[j].vector, u_prev, scale)
    return (prox, result.candidates[j].key)


def govern(
    nominations: Sequence[Nomination],
    admit: AdmitFn,
    cfg: ElectionConfig,
    acfg: AppealConfig,
    now: int,
    backup: Callable[[], np.ndarray],
    predictor: Optional[PredictorFn],
    bound: Optional[BoundFn],
    time_left: Callable[[], float],
    u_prev: Optional[np.ndarray] = None,
    weights: Optional[Dict[int, float]] = None,
    appeal_enabled: bool = True,
) -> SampleLog:
    """Constitutional democracy with a minority right of appeal (one sample).

    ``time_left`` returns seconds until the actuation deadline.  The backup's
    reserved slot is never spent on elections or audits.
    """
    scale = np.asarray(cfg.scale, float)
    res = elect(nominations, admit, cfg, now, u_prev=u_prev, weights=weights)

    if res.winner is None:
        u_b = backup()
        return SampleLog(u_b, "backup", [], [], False, "no_incumbent",
                         margin_applied=float("nan"), tie_break=res.tie_break)

    inc = res.candidates[res.winner]
    log = SampleLog(inc.vector, "incumbent", inc.sponsors, res.scores.tolist(), False,
                    "no_petition", margin_applied=inc.margin, tie_break=res.tie_break)

    if not appeal_enabled:
        log.audit = "not_triggered"
        return log
    pet = petitions(res)
    if not pet or predictor is None or bound is None:
        return log

    adv = {j: float(predictor(res.candidates[j].vector, inc.vector)) for j in pet}
    best = max(adv.values())
    top = [j for j in pet if adv[j] == best]
    j_star = min(top, key=lambda j: _order_key(res, j, u_prev, scale))
    if best <= acfg.trigger:
        log.audit = "not_triggered"
        return log
    if time_left() < acfg.audit_time + acfg.backup_time:
        log.audit = "no_time"
        return log

    ch = res.candidates[j_star]
    log.heard = True
    log.challenger_sponsors = ch.sponsors
    try:
        U_c = float(bound(ch.vector, "upper"))
        L_w = float(bound(inc.vector, "lower"))
    except AuditTimeout:
        log.audit = "timeout"
        return log
    if time_left() < acfg.backup_time:
        # the audit overran its slot: keep the incumbent
        log.audit = "timeout"
        return log
    log.bounds = {"U_challenger": U_c, "L_incumbent": L_w}
    if not (np.isfinite(U_c) and np.isfinite(L_w)):
        log.audit = "timeout"
        return log
    if U_c + acfg.margin <= L_w:
        log.applied = ch.vector
        log.source = "challenger"
        log.audit = "upheld"
        log.margin_applied = ch.margin
    else:
        log.audit = "not_upheld"
    return log


def classify_not_upheld(bound: BoundFn, challenger: np.ndarray, incumbent: np.ndarray,
                        margin: float) -> str:
    """Offline classification of an appeal that was not upheld.

    'rejected'     : the bounds prove J(c) > J(w) - margin   (L(c) + margin > U(w))
    'inconclusive' : the bounds overlap; neither conclusion is certified.

    The runtime decision needs only U(c) and L(w); the two extra bounds used
    here are computed offline so that they cost no deadline time.
    """
    L_c = float(bound(challenger, "lower"))
    U_w = float(bound(incumbent, "upper"))
    return "rejected" if L_c + margin > U_w else "inconclusive"
