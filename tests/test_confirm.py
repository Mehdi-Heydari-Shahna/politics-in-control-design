"""Checks added for the second study (written after its freeze; they test frozen code and change none of it).
usage: python3 tests/test_confirm.py   (or pytest)"""
import sys, numpy as np
import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
from scipy.integrate import solve_ivp
from sim.core import P, make_scenarios
from sim.confirm import add_flex, evidence_init, evidence_ok, EV_WINS, scenarios, FAULTS
from sim.sim import Rule


def test_evidence_sound():
    """Proposition (evidence test): with measurement errors at 99.9 % of their declared bounds, chosen adversarially
    (blocks of constant sign, fresh random signs, alternation), the test never fires on the declared plant.
    (Errors exactly on the bound make the inequality an equality, which floating-point rounding can tip.)"""
    rng = np.random.default_rng(1); B, N, p = 400, 1500, P
    J = rng.uniform(p.J_LO, p.J_HI, B); q = rng.uniform(-1, 1, B); v = np.zeros(B)
    rule = Rule('vote', appeal=dict(gate='evidence')); rule.st = {}; evidence_init(rule, B)
    blk = rng.integers(1, 64, B); sq = np.ones(B); sv = np.ones(B); fired = 0
    for k in range(N):
        flip = (k % blk) == 0
        sq = np.where(flip, rng.choice([-1.0, 1.0], B), sq); sv = np.where(flip, rng.choice([-1.0, 1.0], B), sv)
        mode = np.arange(B) % 3                      # 0: block-constant signs, 1: fresh random signs, 2: full-bound alternation
        eq = np.where(mode == 0, sq, np.where(mode == 1, rng.choice([-1.0, 1.0], B), (-1.0)**k)) * p.NQ_BAR * 0.999
        ev = np.where(mode == 0, sv, np.where(mode == 1, rng.choice([-1.0, 1.0], B), -(-1.0)**k)) * p.NV_BAR * 0.999
        ok = evidence_ok(rule, dict(o=dict(yq=q + eq, yv=v + ev)))
        fired += int((~ok).sum())
        a = (rng.uniform(-p.U_BAR, p.U_BAR, B) - rng.uniform(-p.L_BAR, p.L_BAR, B)) / J
        a = np.where(np.abs(v) > p.V_BAR, -np.sign(v) * np.abs(a), a)      # keep the velocity in range without breaking the identity
        q = q + p.T * v + 0.5 * p.T**2 * a; v = v + p.T * a
    assert fired == 0, fired


def test_evidence_detects():
    """A velocity offset of 1.5 times the bound, on top of ordinary noise, is detected within 8 samples."""
    rng = np.random.default_rng(2); B, p = 200, P
    rule = Rule('vote', appeal=dict(gate='evidence')); rule.st = {}; evidence_init(rule, B)
    q = np.zeros(B); v = rng.uniform(-2, 2, B); first = np.full(B, -1)
    for k in range(120):
        off = 1.5 * p.NV_BAR if k >= 60 else 0.0
        ok = evidence_ok(rule, dict(o=dict(yq=q + rng.uniform(-0.5, 0.5, B) * p.NQ_BAR, yv=v + rng.normal(0, p.NV_SIG, B) + off)))
        first = np.where((first < 0) & ~ok, k, first)
        a = rng.uniform(-200, 200, B); q = q + p.T * v + 0.5 * p.T**2 * a; v = v + p.T * a
    assert (first >= 60).all() and (first <= 68).all(), (first.min(), first.max())


def test_flex_discretisation():
    """Exact zero-order-hold step of the two-mass drive against a high-accuracy ODE solution."""
    sc = make_scenarios(5, 4, profile='typical'); add_flex(sc, 5)
    for i in range(4):
        Jm, Jl, k, c, bl = sc['flex_par'][i]; b = sc['b'][i]; w = np.array([0.7, -0.3]); x0 = np.array([0.1, 1.0, 0.09, 0.5])
        f = lambda t, x: [x[1], (w[0] - b * x[1] - k * (x[0] - x[2]) - c * (x[1] - x[3])) / Jm, x[3], (k * (x[0] - x[2]) + c * (x[1] - x[3]) - bl * x[3] - w[1]) / Jl]
        ref = solve_ivp(f, [0, P.T], x0, rtol=1e-12, atol=1e-14).y[:, -1]
        got = sc['flex_Ad'][i] @ x0 + sc['flex_Bd'][i] @ w
        assert np.max(np.abs(ref - got)) < 1e-9, np.max(np.abs(ref - got))


def test_fixed_incumbent_shares_audit():
    """The fixed-incumbent rule and the audited vote use the same number of audit evaluations per sample."""
    from sim.confirm import run_rule, load_tuned
    from sim.gov import load_gov
    sc = scenarios(31, 8, plant='servo', **FAULTS['seat']); G = load_gov(0); T = load_tuned()['servo']
    a = run_rule('weighted_audit_ev', sc, G, T); b = run_rule('fixedev0', sc, G, T)
    assert np.allclose(a['n_eval'], 2 * a['heard']) and np.allclose(b['n_eval'], 2 * b['heard'])
    assert abs(a['n_eval'].mean() - b['n_eval'].mean()) < 0.02, (a['n_eval'].mean(), b['n_eval'].mean())


if __name__ == '__main__':
    for t in (test_evidence_sound, test_evidence_detects, test_flex_discretisation, test_fixed_incumbent_shares_audit):
        t(); print(t.__name__, 'PASS')
