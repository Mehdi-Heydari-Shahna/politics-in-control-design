"""Verification tests for the benchmark (run: python3 -m pytest -q tests)."""
import sys, json
import numpy as np
import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
from sim.core import *
from sim.teachers import *
from sim.sim import Sim, TeacherBank, Rule, decide
from constitution_ref.election import elect, Nomination, ElectionConfig


def test_election_matches_reference():
    rng = np.random.default_rng(0); n_checked = 0
    cfg = ElectionConfig(scale=np.array([1.0]), resolution=np.array([1.0]), tie_tol=0.0, max_age=0)
    for trial in range(3000):
        cmd = rng.integers(-6, 7, 5).astype(float)
        valid = rng.random(5) < 0.9; adm = rng.random(5) < 0.85
        w = None if trial % 2 == 0 else rng.uniform(0.1, 2.0, 5)
        up = float(rng.integers(-6, 7))
        # admission must be a function of the command value
        admv = {c: a for c, a in zip(cmd, adm)}
        adm = np.array([admv[c] for c in cmd])
        win, sc, rep, _ = elect_batch(cmd[None], valid[None], adm[None], np.array([up]), None if w is None else w[None])
        noms = [Nomination(i, np.array([cmd[i]]) if valid[i] else None, 0) for i in range(5)]
        res = elect(noms, lambda u: (admv[float(u[0])], 0.0), cfg, 0, u_prev=np.array([up]),
                    weights=None if w is None else {i: w[i] for i in range(5)})
        if res.winner is None:
            assert win[0] == -1
        else:
            assert win[0] >= 0 and cmd[win[0]] == res.winner_vector[0], (cmd, valid, adm, win, res.winner_vector)
            n_checked += 1
    assert n_checked > 2000


def _brute_audit(aud, est, a, r0, rv0, ra, b, npts, rng, vertices):
    """Direct simulation of the audit model for row b."""
    p = aud.p; T = p.T; kp, kd = p.WC**2, 2 * p.ZC * p.WC
    l_lo, l_hi = est.load_hull(); lc = 0.5 * (l_lo[b] + l_hi[b]); best = -np.inf
    for m in range(p.NCELL):
        if not est.alive[b, m]:
            continue
        th = 1.0 / aud.Jmid[m]
        if vertices:
            pts = [(q, v, l) for q in (est.q_lo[b], est.q_hi[b]) for v in (est.v_lo[b], est.v_hi[b])
                   for l in (est.l_lo[b, m], est.l_hi[b, m])]
        else:
            pts = [(rng.uniform(est.q_lo[b], est.q_hi[b]), rng.uniform(est.v_lo[b], est.v_hi[b]),
                    rng.uniform(est.l_lo[b, m], est.l_hi[b, m])) for _ in range(npts)]
        for q, v, l in pts:
            eq, ev = q - r0, v - rv0; cost = 0.0
            for j in range(aud.H):
                u = a if j == 0 else p.J0 * (ra[j] - kp * eq - kd * ev) + lc
                f = th * (u - l) - ra[j]
                eq, ev = eq + T * ev + 0.5 * T * T * f, ev + T * f
                cost += eq**2 + (p.WV * ev)**2
            best = max(best, cost)
    return best


def test_audit_is_exact():
    rng = np.random.default_rng(1)
    sc = make_scenarios(5, 6)
    s = Sim(sc, TeacherBank(6), Rule('median'))
    s.run(300)
    aud = s.audit; est = s.est; k = s.k
    a = rng.uniform(-2, 2, (6, 4))
    J = aud.cost(est, a, sc['r'][:, k - 1], sc['rv'][:, k - 1], sc['ra'][:, k - 1:k - 1 + aud.H])
    for b in range(6):
        for c in range(4):
            Jv = _brute_audit(aud, est, a[b, c], sc['r'][b, k - 1], sc['rv'][b, k - 1], sc['ra'][b, k - 1:k - 1 + aud.H], b, 0, rng, True)
            Ji = _brute_audit(aud, est, a[b, c], sc['r'][b, k - 1], sc['rv'][b, k - 1], sc['ra'][b, k - 1:k - 1 + aud.H], b, 200, rng, False)
            assert abs(J[b, c] - Jv) <= 1e-9 * max(1, abs(Jv)), (J[b, c], Jv)
            assert Ji <= J[b, c] * (1 + 1e-9) + 1e-15          # interior points never exceed the vertex maximum


def test_backup_admissible_on_certified_family():
    """Assumption 2: for every information box in C (widths up to the measurement box), the backup is admitted."""
    p = P; rng = np.random.default_rng(2); n = 400000
    q = rng.uniform(-p.Q_BAR, p.Q_BAR, n); v = rng.uniform(-p.V_BAR, p.V_BAR, n)
    # concentrate half of the samples near the boundary of the envelope
    half = n // 2
    v[:half] = rng.uniform(-p.V_BAR, p.V_BAR, half)
    edge = p.Q_BAR - (p.T * np.abs(v[:half]) + v[:half]**2 / (2 * p.A_B))
    q[:half] = np.sign(v[:half]) * (edge - np.abs(rng.normal(0, 0.02, half)))
    wq = rng.uniform(0, 2 * p.NQ_BAR, n); wv = rng.uniform(0, 2 * p.NV_BAR, n)
    box = (q - wq, q, v - wv, v)
    box2 = (q, q + wq, v, v + wv)
    tot = 0
    for bx in (box, box2):
        inC = in_family(*bx, p)
        ub = backup(bx, p)
        ok, m = admit(bx, ub, p)
        assert np.all(ok[inC]), (np.sum(~ok & inC))
        tot += inC.sum()
    assert tot > 300000


def test_envelope_parameter_conditions():
    c = envelope_conditions()
    assert c['P1'] and c['P2'] and c['P3'], c


def test_admitted_commands_keep_family():
    """Definition of admission: successor information sets of admitted commands stay in C (random plants)."""
    p = P; rng = np.random.default_rng(3); n = 200000
    q = rng.uniform(-p.Q_BAR, p.Q_BAR, n); v = rng.uniform(-p.V_BAR, p.V_BAR, n)
    wq = rng.uniform(0, 2 * p.NQ_BAR, n); wv = rng.uniform(0, 2 * p.NV_BAR, n)
    box = (q, q + wq, v, v + wv)
    u = rng.uniform(-p.U_BAR, p.U_BAR, n)
    ok, _ = admit(box, u, p)
    th = rng.uniform(p.TH_LO, p.TH_HI, n); l = rng.uniform(-p.L_BAR, p.L_BAR, n)
    for corner in range(4):
        q0 = box[corner % 2]; v0 = box[2 + corner // 2]
        a = th * (u - l)
        q1 = q0 + p.T * v0 + 0.5 * p.T**2 * a; v1 = v0 + p.T * a
        good = (h_plus(q1, v1) <= p.Q_BAR + 1e-12) & (h_minus(q1, v1) >= -p.Q_BAR - 1e-12) & (np.abs(v1) <= p.V_BAR + 1e-12)
        assert np.all(good[ok & in_family(*box, p)])


def test_release_hinf():
    cfg = json.load(open(_PKG + '/results/teacher_tuning.json'))['Hinf']['best']['cfg']
    h = Hinf(1, cfg)
    nrm = hinf_norm(h.syn)
    assert nrm < h.gamma and nrm > 0.5 * h.gopt
    # gamma -> infinity: central controller tends to the H2 (LQG) controller
    A, B1, B2, C1, C2 = hinf_plant(cfg)
    X2 = sla.solve_continuous_are(A, B2, C1.T @ C1, np.eye(1)); Y2 = sla.solve_continuous_are(A.T, C2.T, B1 @ B1.T, np.eye(2))
    s = hinf_synth(cfg, 1e5)
    assert np.allclose(s['F'], -B2.T @ X2, rtol=1e-5, atol=1e-7) and np.allclose(s['ZL'], -Y2 @ C2.T, rtol=1e-5, atol=1e-7)


def test_release_smc_dob_adaptive_mpc():
    p = P
    # DOB: nominal plant, step disturbance d0 -> estimate d0 (1 - exp(-g t))
    d = DOB(1); g = d.cfg['g']; d0 = 0.3; v = 0.0; est = []
    for k in range(200):
        o = dict(yv=np.array([v]))
        est.append(d.lhat(o)[0]); u = 0.1
        d.update(o, np.array([u]))
        v = v + p.T * (u - p.b0 * v - d0) / p.J0
    t = np.arange(200) * p.T
    assert np.max(np.abs(np.array(est) - d0 * (1 - np.exp(-g * t)))) < 1e-9
    # Adaptive: zero adaptation gains, exact parameters -> feedforward + PD
    a = Adaptive(1, dict(lam=50.0, kd=0.1, gJ=0.0, gb=0.0, gt=0.0))
    o = dict(yq=np.array([0.01]), yv=np.array([0.2]), r=np.array([0.0]), rv=np.array([0.1]), ra=np.array([5.0]))
    e, ed = 0.01, 0.1; s = ed + 50 * e
    assert np.isclose(a.command(o)[0], p.J0 * (5.0 - 50 * ed) + p.b0 * (0.1 - 50 * e) - 0.1 * s)
    # SMC: inside the boundary layer the switching term is linear; outside it saturates at k
    sm = SMC(1, dict(lam=60.0, k=1.0, phi=1.5, integral=0.0))
    o1 = dict(yq=np.array([1.0]), yv=np.array([0.0]), r=np.array([0.0]), rv=np.array([0.0]), ra=np.array([0.0]))
    assert np.isclose(sm.command(o1)[0], -1.0)
    # Tube MPC: the tube is robustly invariant under the ancillary law for |d| <= dbar
    m = TubeMPC(1); rng = np.random.default_rng(0)
    z = rng.uniform(-1, 1, (20000, 2)) * m.zeta; x = z @ m.V.T
    dd = rng.uniform(-1, 1, 20000) * m.cfg['dbar']
    x1 = x @ (m.A + np.outer(m.Bn, m.K)).T + np.outer(dd, m.Bn)
    assert np.all(np.abs(x1 @ m.Vi.T) <= m.zeta * (1 + 1e-9))
    # scalar release check: x+ = a x + w  ->  minimal invariant interval wbar / (1 - |a|)
    assert np.allclose(m.zeta, np.abs(m.Vi @ m.Bn) * m.cfg['dbar'] / (1 - np.abs(m.lam)))


def test_mpc_qp_accuracy():
    """Warm-started 40-iteration ADMM: first move within one actuator count of the converged QP solution
    in at least 99.5% of sampled feasible problems."""
    sc = make_scenarios(11, 16)
    cf = json.load(open(_PKG + '/results/teacher_tuning.json'))
    cfgs = [cf[s]['best']['cfg'] for s in SEATS]
    s = Sim(sc, TeacherBank(16, cfgs), Rule('solo', seat=4))
    errs = []
    def hook(sim, d):
        if sim.k % 25 == 0:
            m = sim.bank.seats[2]; o = d['o']
            ok = m._ok.copy()
            e, uff, lo, hi = m.bounds(o); lo = np.minimum(lo, hi)
            x40 = m.x.copy(); keep = (m.x.copy(), m.z.copy(), m.y.copy(), m.res.copy())
            m.solve(lo, hi, 20000)
            errs.append(np.abs(m.x[:, 2] - x40[:, 2])[ok & (m.res < 1e-6)])
            m.x, m.z, m.y, m.res = keep
    s.run(1500, hook=hook)
    e = np.concatenate(errs)
    assert len(e) > 500 and np.mean(e <= P.U_RES) >= 0.995, np.mean(e <= P.U_RES)
