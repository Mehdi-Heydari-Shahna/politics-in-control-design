"""Tests added in revision v4.7 (run: python3 -m pytest -q tests). They test frozen code and change none of it.

* Property 2 of "Voting on Continuous Commands" under its assumptions (equal weights, every other seat ranks the
  nomination uniquely last), its weighted form, and a case with the first-study weights in which it does not hold.
* The two situations documented with Figure 7: disqualification that would remove every admitted command, and an
  empty intersection of the predicted state box with the box of the raw measurements.
"""
import sys, os, json
import numpy as np
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
from sim.core import P, Estimator, elect_batch
import sim.confirm as CF

NS = 5
W_FIRST = np.array(json.load(open(os.path.join(_PKG, 'results', 'gov_seed0.json')))['weights'])   # first-study weights (replicate 0)


def _uniquely_last(cmd, valid, adm):
    """(B, n): nomination j has a single sponsor and is farther than every other admitted value from the nomination of
    every other valid seat; at least two distinct values are admitted."""
    B, n = cmd.shape; cand = valid & adm
    d = np.abs(cmd[:, :, None] - cmd[:, None, :])
    single = (cmd[:, :, None] == cmd[:, None, :]).sum(2) == 1
    m = np.array([len(np.unique(c[a])) for c, a in zip(cmd, cand)])
    out = np.zeros((B, n), bool)
    for j in range(n):
        ok = cand[:, j] & single[:, j] & (m >= 2)
        others = cand & (cmd != cmd[:, [j]])
        for i in range(n):
            if i != j:
                ok &= ~valid[:, i] | (d[:, i, j] > np.where(others, d[:, i, :], -1).max(1))
        out[:, j] = ok
    return out, m


def _random_ballots(B, seed):
    rng = np.random.default_rng(seed)
    cmd = rng.integers(-40, 41, (B, NS)).astype(float)
    return rng, cmd, rng.random((B, NS)) < 0.95, rng.random((B, NS)) < 0.9


def test_property2_equal_weights():
    rng, cmd, valid, adm = _random_ballots(40000, 0)
    valid[:, :3] = True                                       # at least three voting seats
    U, _ = _uniquely_last(cmd, valid, adm)
    win, _, _, _ = elect_batch(cmd, valid, adm, np.zeros(len(cmd)))
    ar = np.arange(len(cmd))
    assert U.sum() > 5000
    assert not ((win >= 0) & U[ar, np.maximum(win, 0)]).any()


def test_property2_weighted_condition():
    """With weights, the count of the sidebar excludes the nomination only if the weight of its seat is below
    m / (2 (m - 1)) times the sum of the other weights."""
    rng, cmd, valid, adm = _random_ballots(40000, 1)
    valid[:] = True
    w = rng.uniform(0.05, 3.0, (len(cmd), NS))
    U, m = _uniquely_last(cmd, valid, adm)
    win, _, _, _ = elect_batch(cmd, valid, adm, np.zeros(len(cmd)), w)
    ar = np.arange(len(cmd)); j = np.maximum(win, 0)
    hit = (win >= 0) & U[ar, j]
    cond = w[ar, j] * 2 * (np.maximum(m, 2) - 1) < m * (w.sum(1) - w[ar, j])
    assert hit.any()                                          # with unequal weights the property can fail ...
    assert not (hit & cond).any()                             # ... but never when the condition holds


def test_property2_fails_with_first_study_weights():
    cmd = np.array([[34.0, -29.0, -32.0, -4.0, -29.0]]); ones = np.ones((1, NS), bool)
    U, _ = _uniquely_last(cmd, ones, ones)
    assert U[0, 0]                                            # every other seat ranks the nomination of seat 0 uniquely last
    win_eq, _, _, _ = elect_batch(cmd, ones, ones, np.zeros(1))
    win_w, _, _, _ = elect_batch(cmd, ones, ones, np.zeros(1), W_FIRST[None])
    assert win_eq[0] != 0 and win_w[0] == 0


def test_disqualification_suspended_when_it_would_remove_every_admitted_command():
    valid = np.ones((3, NS), bool)
    adm = np.array([[1, 1, 0, 0, 0], [0, 0, 0, 0, 1], [1, 1, 1, 1, 1]], bool)
    flag = np.array([[1, 1, 0, 0, 0], [0, 0, 0, 0, 0], [1, 1, 1, 1, 0]], bool)
    saved = CF.residual_flags
    CF.residual_flags = lambda rule, c: (np.zeros((3, NS)), flag)
    try:
        out = CF.screen_apply(None, dict(adm=adm), valid)
    finally:
        CF.residual_flags = saved
    assert (out[0] == valid[0]).all()                         # every admitted seat flagged: no seat is disqualified
    assert (out[1] == valid[1]).all()                         # nothing flagged
    assert (out[2] == (valid[2] & ~flag[2])).all()            # one admitted seat unflagged: the flagged seats are removed


def test_information_set_reset_when_intersection_is_empty():
    e = Estimator(2, P)
    e.update(np.zeros(2), np.zeros(2), np.zeros(2))
    jump = 2 * P.T * P.A_S + 4 * P.NV_BAR                     # larger than any change the declared model allows
    yq, yv = np.zeros(2), np.array([0.0, jump])
    e.update(yq, yv, np.zeros(2))
    assert e.incons.tolist() == [0, 1]
    assert (e.q_lo[1], e.q_hi[1], e.v_lo[1], e.v_hi[1]) == (yq[1] - P.NQ_BAR, yq[1] + P.NQ_BAR, yv[1] - P.NV_BAR, yv[1] + P.NV_BAR)
    assert e.v_lo[0] >= -P.NV_BAR and e.v_hi[0] <= P.NV_BAR   # consistent row: the box is the intersection
