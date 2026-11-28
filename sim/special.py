"""Special analyses: student fidelity, election agreement and certificate, timing,
the matched pair of Fig. 1 and the natural frequency of lone dissent.

usage: python3 sim/special.py <fidelity|timing|pair|natural> [train_seed]
"""
import numpy as np, json, sys, time, pickle
import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
from sim.core import make_scenarios, P, SEATS, elect_batch, admit, Estimator, Audit, backup, quantise
from sim.sim import Sim, StudentBank, TeacherBank, Rule, NS, stack_rec
from sim.students import load_bank, teacher_cfgs
from sim.gov import load_gov, branch_labels
import sim.gov as gov
from sim.experiments import make_rule
from constitution_ref.election import elect, Nomination, ElectionConfig
from constitution_ref.certificates import election_certificate, same_structure

RES = _PKG + '/results/'
import os
DRY = bool(os.environ.get('DRY')); OFF = -2000 if DRY else 0; SUF = '_dry' if DRY else ''     # dry runs never touch locked seeds
BLOC_R, BLOC_SEP = 0.01, 0.03       # frozen 4-to-1 rule, in units of U_BAR


def four_one(cmd_q):
    """Frozen 4-to-1 rule on one axis: four seats within BLOC_R of their neighbours (single linkage),
    the fifth farther than BLOC_SEP from all of them.  Returns dissenter index or -1."""
    u = cmd_q * P.U_RES / P.U_BAR
    order = np.argsort(u, 1); us = np.take_along_axis(u, order, 1)
    gaps = np.diff(us, axis=1)
    lowd = (gaps[:, 0] > BLOC_SEP) & np.all(gaps[:, 1:] <= BLOC_R, 1)
    highd = (gaps[:, 3] > BLOC_SEP) & np.all(gaps[:, :3] <= BLOC_R, 1)
    return np.where(lowd, order[:, 0], np.where(highd, order[:, 4], -1))


def fidelity(ts):
    W = load_bank(RES + f'students_seed{ts}.npz'); cf = teacher_cfgs(); out = {}
    B = 100
    for cname, kw in [('typical', dict(profile='typical')), ('envelope', dict(profile='envelope'))]:
        sc = make_scenarios((9600 + OFF) + (cname == 'envelope'), B, **kw)
        # shared histories: the student bank governs by equal vote, teachers shadow
        rec = []
        Sim(sc, StudentBank(B, W), Rule('vote'), shadow=TeacherBank(B, cf)).run(rec=rec)
        R = stack_rec(rec, ['cmd', 'shadow', 'shadow_valid', 'adm', 'valid', 'u', 'q', 'v'])
        err = (R['cmd'] - R['shadow']) / P.U_BAR                         # (B, N, 5)
        sat = np.abs(R['shadow']) >= P.U_BAR - 1e-9
        k = np.arange(P.N)[None, :]
        post_load = np.zeros((B, P.N), bool); post_gl = np.zeros((B, P.N), bool)
        for i in range(B):
            for e in sc['ev_load'][i]:
                post_load[i, e:e + 50] = True
            for e in sc['ev_glitch'][i]:
                post_gl[i, e:e + 20] = True
        strata = {'all': np.ones((B, P.N), bool), 'post_load': post_load, 'glitch': post_gl,
                  'quiet': ~post_load & ~post_gl}
        st = {}
        for sn, m in strata.items():
            a = np.abs(err[m])                                           # (n, 5)
            st[sn] = dict(median=np.median(a, 0).tolist(), p99=np.quantile(a, 0.99, 0).tolist(), max=a.max(0).tolist(),
                          n=int(m.sum()))
        st['saturated_share'] = sat.mean((0, 1)).tolist()
        e2 = err.reshape(-1, NS)
        st['err_corr'] = np.corrcoef(e2.T).tolist()
        st['err_rms'] = np.sqrt((e2**2).mean(0)).tolist()
        # elections on shared histories
        cq = np.round(R['cmd'] / P.U_RES).reshape(-1, NS); tq = np.round(R['shadow'] / P.U_RES).reshape(-1, NS)
        n = len(cq)
        # rebuild admission for the teacher commands from the recorded state is not possible without the box;
        # the envelope is far from binding in these runs, so admission is checked equal by construction below
        adm_s = R['adm'].reshape(-1, NS); val_s = R['valid'].reshape(-1, NS); val_t = R['shadow_valid'].reshape(-1, NS)
        up = np.round(np.concatenate([np.zeros((B, 1)), R['u'][:, :-1]], 1) / P.U_RES).reshape(-1)
        ws, ss, reps, _ = elect_batch(cq, val_s, adm_s, up)
        wt, st_, rept, _ = elect_batch(tq, val_t, adm_s, up)
        us = cq[np.arange(n), np.maximum(ws, 0)]; ut = tq[np.arange(n), np.maximum(wt, 0)]
        spon_s = (cq == us[:, None]) & val_s; spon_t = (tq == ut[:, None]) & val_t
        agree = (spon_s & spon_t).any(1)                 # the two winners share at least one sponsoring seat
        srt = np.sort(np.where(rept, st_, -np.inf), 1)
        margin = srt[:, -1] - np.where(np.isfinite(srt[:, -2]), srt[:, -2], 0.0)
        bins = [0, 0.5, 1, 2, 3, 4, 6, 8, 21]
        ag = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (margin >= lo) & (margin < hi)
            ag.append(dict(lo=lo, hi=hi, n=int(m.sum()), agree=int(agree[m].sum())))
        st['agree_by_margin'] = ag; st['agree_all'] = float(agree.mean())
        st['elected_disc'] = dict(median=float(np.median(np.abs(us - ut)) * P.U_RES / P.U_BAR),
                                  p99=float(np.quantile(np.abs(us - ut), 0.99) * P.U_RES / P.U_BAR),
                                  max=float(np.max(np.abs(us - ut)) * P.U_RES / P.U_BAR))
        # certificate (Theorem 2) with per-history epsilon on a random subsample, reference implementation
        rng = np.random.default_rng(ts); idx = rng.choice(n, 20000, replace=False)
        cfg = ElectionConfig(scale=np.array([1.0]), resolution=np.array([1.0]), tie_tol=0.0, max_age=0)
        ncert = nsame = nbad = 0
        for i in idx:
            if not (val_t[i].all() and val_s[i].all() and adm_s[i].all()):
                continue
            nt = [Nomination(j, np.array([tq[i, j]]), 0) for j in range(NS)]
            ns_ = [Nomination(j, np.array([cq[i, j]]), 0) for j in range(NS)]
            rt = elect(nt, lambda u: (True, 1e9), cfg, 0, u_prev=np.array([up[i]]))
            rs = elect(ns_, lambda u: (True, 1e9), cfg, 0, u_prev=np.array([up[i]]))
            if not same_structure(rt, rs):
                continue
            nsame += 1
            eps = {j: abs(cq[i, j] - tq[i, j]) for j in range(NS)}
            c = election_certificate(rt, eps, 0.0)
            if c.certified:
                ncert += 1
                if tuple(rt.candidates[rt.winner].sponsors) != tuple(rs.candidates[rs.winner].sponsors):
                    nbad += 1
        st['certificate'] = dict(sampled=20000, same_structure=nsame, certified=ncert, certified_disagree=nbad)
        # lone dissent frequency on these ordinary histories
        d = four_one(cq)
        st['four_one_share'] = float((d >= 0).mean()); st['four_one_by_seat'] = np.bincount(d[d >= 0], minlength=NS).tolist()
        out[cname] = st
        # closed-loop equivalence: each student against its teacher as sole ruler
        eq = []
        for i in range(NS):
            a = Sim(sc, StudentBank(B, W), Rule('solo', seat=i)).run().summary()
            b = Sim(sc, TeacherBank(B, cf), Rule('solo', seat=i)).run().summary()
            eq.append(dict(logratio=(np.log(a['ebar']) - np.log(b['ebar'])).tolist(),
                           effort_ratio=(a['effort'] / b['effort']).tolist(), tv_s=float(a['tv'].mean()), tv_t=float(b['tv'].mean())))
        out[cname + '_equiv'] = eq
        print(cname, 'agree', st['agree_all'], 'cert', st['certificate'], 'p99', np.round(st['all']['p99'], 4), flush=True)
    json.dump(out, open(RES + f'fidelity{SUF}_seed{ts}.json', 'w'))


def timing(ts=0):
    """Batch-size-one time of each part of the control cycle (NumPy reference implementation, this machine)."""
    import platform
    W = load_bank(RES + f'students_seed{ts}.npz'); G = load_gov(ts); cf = teacher_cfgs()
    sc = make_scenarios((9700 + OFF), 1, profile='typical', fault_rate=1.0, fault_common=0.3)
    out = {'machine': platform.processor() or platform.machine(), 'python': platform.python_version(), 'numpy': np.__version__}
    def cyc(bank, rule, n=2000):
        s = Sim(sc, bank, rule); ts_ = []
        for _ in range(n):
            t = time.perf_counter(); s.step(); ts_.append(time.perf_counter() - t)
        a = np.array(ts_[50:]) * 1e6
        return dict(median=float(np.median(a)), p99=float(np.quantile(a, 0.99)), max=float(a.max()))
    out['cycle_vote_students'] = cyc(StudentBank(1, W), make_rule('vote', G))
    out['cycle_appeal_students'] = cyc(StudentBank(1, W), make_rule('appeal', G))
    out['cycle_always_students'] = cyc(StudentBank(1, W), make_rule('always', G))
    out['cycle_lookahead_all_students'] = cyc(StudentBank(1, W), make_rule('lookahead_all', G))
    out['cycle_minimax_students'] = cyc(StudentBank(1, W), make_rule('minimax', G))
    out['cycle_vote_teachers'] = cyc(TeacherBank(1, cf), make_rule('vote', G))
    # components
    s = Sim(sc, TeacherBank(1, cf), Rule('vote'), shadow=StudentBank(1, W)); s.run(200)
    o = s.obs(); x_in = s.student_input(o)
    def tm(f, n=3000):
        a = []
        for _ in range(n):
            t = time.perf_counter(); f(); a.append(time.perf_counter() - t)
        a = np.array(a) * 1e6
        return dict(median=float(np.median(a)), p99=float(np.quantile(a, 0.99)), max=float(a.max()))
    for i, seat in enumerate(s.bank.seats):
        out['teacher_' + SEATS[i]] = tm(lambda seat=seat: seat.command(o))
    out['student_bank'] = tm(lambda: s.shadow.commands(o, x_in))
    est = s.est; box = (est.q_lo, est.q_hi, est.v_lo, est.v_hi)
    cmd = np.array([[0.1, 0.2, 0.3, 0.4, 0.5]])
    out['estimator'] = tm(lambda: est.copy_rows(np.array([0])).update(o['yq'], o['yv'], s.u_prev))
    out['admission5'] = tm(lambda: admit(tuple(b[:, None] for b in box), cmd))
    out['backup'] = tm(lambda: backup(box))
    out['election'] = tm(lambda: elect_batch(np.round(cmd / P.U_RES), np.ones((1, 5), bool), np.ones((1, 5), bool), np.zeros(1)))
    out['audit2'] = tm(lambda: s.audit.cost(est, cmd[:, :2], o['r'], o['rv'], o['ra_pre'][:, :P.H]))
    out['audit5'] = tm(lambda: s.audit.cost(est, cmd, o['r'], o['rv'], o['ra_pre'][:, :P.H]))
    json.dump(out, open(RES + f'timing{SUF}.json', 'w'), indent=1)
    for k, v in out.items():
        print(k, v)


def pair(ts=0):
    """Fig. 1: the same episodes and the same instant, two causes, the same ballot geometry.
    A: a common-mode fault biases four seats by +b (the fifth, healthy seat dissents and is right).
    B: a single fault biases the fifth seat by -b (it dissents and is wrong).
    All rules are branched from one cloned state at the fault onset (the history before it is the equal vote's)."""
    W = load_bank(RES + f'students_seed{ts}.npz'); G = load_gov(ts)
    b, n, t0, d, nb = 0.4, 60, 900, 4, 32
    out = {}
    base = make_scenarios((9800 + OFF), nb, profile='typical', glitch_rate=0.0, load_rate=0.3)
    for case in 'AB':
        sc = dict(base); f = np.zeros((nb, P.N, NS))
        if case == 'A':
            f[:, t0:t0 + n, [j for j in range(NS) if j != d]] = b
        else:
            f[:, t0:t0 + n, d] = -b
        sc['fault'] = f
        pre = []
        s0 = Sim(sc, StudentBank(nb, W), make_rule('vote', G)); s0.run(t0 - 60); s0.run(60, rec=pre)
        Rp = stack_rec(pre, ['e', 'u', 'cmd'])
        for rname in ['vote', 'appeal', 'dictator', 'republic', 'republic_appeal', 'switch_matched', 'runnerup_review', 'lookahead_all']:
            c = s0.clone(np.arange(nb)); c.rule = make_rule(rname, G); c.rule.init(nb, np.random.default_rng(1))
            c.log_J = rname == 'vote'
            rec = []; c.run(140, rec=rec)
            keys = ['e', 'u', 'cmd', 'win', 'heard', 'upheld', 'chal', 'src'] + (['J5'] if rname == 'vote' else [])
            R = stack_rec(rec, keys)
            for k in ('e', 'u', 'cmd'):
                R[k] = np.concatenate([Rp[k], R[k]], 1)
            out[f'{case}_{rname}'] = R
    out['meta'] = dict(b=b, n=n, t0=t0, dissenter=d, T=P.T, nb=nb)
    pickle.dump(out, open(RES + f'pair{SUF}.pkl', 'wb'))
    for case in 'AB':
        V = out[f'{case}_vote']; Ap = out[f'{case}_appeal']
        J = V['J5'][:, 0]; w = V['win'][:, 0]; ar = np.arange(nb)
        print(case, 'cmd at t*', np.round(V['cmd'][0, 60], 3), 'J5', J[0], 'winner', w[0],
              'share of episodes with J(dissenter) < J(winner):', np.mean(J[:, d] < J[ar, w]),
              'cost over 200 ms: vote', (V['e'][:, 60:160]**2).sum(1).mean(), 'appeal', (Ap['e'][:, 60:160]**2).sum(1).mean(),
              'appeal overturn share while fault active', Ap['upheld'][:, :n].mean())


def natural(ts=0):
    """How often does a lone seat dissent in ordinary operation, and how often is it right?
    Right = applying its nominations for 10 ms and voting afterwards costs less than the vote's own branch."""
    W = load_bank(RES + f'students_seed{ts}.npz'); out = {}
    for cname, kw in [('typical', dict(profile='typical')), ('envelope', dict(profile='envelope')),
                      ('typical_faults', dict(profile='typical', fault_rate=1.0, fault_common=0.3))]:
        gov.DEV = kw
        D = [branch_labels((9900 + OFF) + i, 64, W) for i in range(2)]
        D = {k: np.concatenate([x[k] for x in D]) for k in D[0]}
        d = four_one(D['cmd']); ar = np.arange(len(d)); m = (d >= 0) & (D['win'] >= 0)
        cd = D['cost'][ar, np.maximum(d, 0)]; cw = D['cost'][ar, np.maximum(D['win'], 0)]
        ok = m & np.isfinite(cd) & np.isfinite(cw)
        out[cname] = dict(points=int(len(d)), four_one=int(m.sum()), usable=int(ok.sum()), dissenter_right=int((cd[ok] < cw[ok]).sum()),
                          by_seat=np.bincount(d[ok], minlength=NS).tolist(),
                          right_by_seat=np.bincount(d[ok][cd[ok] < cw[ok]], minlength=NS).tolist())
        print(cname, out[cname], flush=True)
    json.dump(out, open(RES + f'natural{SUF}_seed{ts}.json', 'w'))


def envelope(ts=0):
    """Theorem 1 in action (added after freezing; descriptive): all five seats nominate adversarial commands,
    so every constitution is driven at the certified envelope.  Records limit violations, backup use and traces."""
    out = {}
    B = 100
    for mode in ['full torque, one direction', 'full torque, random direction per 0.1-1 s', 'uniformly random every sample']:
        sc = make_scenarios((9950 + OFF), B, profile='envelope')
        rng = np.random.default_rng([(9950 + OFF), 3]); sb = np.zeros((B, P.N, NS))
        for i in range(B):
            if mode.startswith('full torque, one'):
                sb[i] = rng.choice([-1, 1])
            elif mode.startswith('full torque, random'):
                k = 0
                while k < P.N:
                    n = int(rng.integers(50, 500)); sb[i, k:k + n] = rng.choice([-1, 1]); k += n
            else:
                sb[i] = rng.uniform(-1, 1, (P.N, 1))
        sb[sb == 0] = 1e-9
        sc['sabot'] = sb
        qmax = np.zeros(B); vmax = np.zeros(B); tr = []
        sim = Sim(sc, StudentBank(B, load_bank(RES + f'students_seed{ts}.npz')), Rule('vote'))
        def hook(s_, d):
            np.maximum(qmax, np.abs(s_.q), out=qmax); np.maximum(vmax, np.abs(s_.v), out=vmax)
            tr.append((s_.q[:6].copy(), s_.v[:6].copy()))
        sim.run(hook=hook); S_ = sim.summary()
        out[mode] = dict(viol=float(S_['viol'].sum()), unsound=float(S_['unsound'].sum()), out_family=float(S_['out_family'].sum()),
                         backup=float(S_['backup'].mean()), rejected=float(S_['rej'].mean() / NS), noadm=float(S_['noadm'].mean()),
                         qmax=float(qmax.max()), vmax=float(vmax.max()), n=int(B * P.N),
                         q=np.stack([t[0] for t in tr], 1).tolist(), v=np.stack([t[1] for t in tr], 1).tolist())
        print(mode, {k: v for k, v in out[mode].items() if k not in ('q', 'v')}, flush=True)
    json.dump(out, open(RES + f'envelope_test{SUF}.json', 'w'))


if __name__ == '__main__':
    what = sys.argv[1]; ts = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    dict(fidelity=fidelity, timing=timing, pair=pair, natural=natural, envelope=envelope)[what](ts)
