"""Gate-1 study (third study, simulation only): can a redesigned audited vote beat the best truly standalone
controller inside every fault class?

New elements (everything else is the second study's, unchanged):
  * velocity repair: the mean error of the velocity measurement over the last n samples is identified from the
    encoder record through the kinematic identity and subtracted (sim/sim.py, Sim(repair=dict(n=...))).  The
    repaired measurement goes to every seat and to the audit; admission and backup keep the raw measurements.
  * standing: an appeal is heard only if the two commands in dispute differ by at least 2 * kappa * eps, where
    eps is the current uncertainty of the repaired velocity and kappa (N m per rad/s) is the sensitivity of the
    audit's preferred command to a velocity error.  This is the trust boundary derived in plan/gate1_plan.md.
  * R3 = velocity repair + residual disqualification + fixed-weight vote + audit (weights retuned on development
    data).  The standing rule was dropped from R3 after development runs showed that it costs error; it is kept as a variant.
  * comparators: every original controller as a truly standalone controller (no back-calculation, memory driven
    by its own command), with raw and with repaired velocity.

usage: python3 sim/gate1.py kappa|dev|tune|boundary_dev|locked|boundary_locked [nproc]
"""
import numpy as np, json, sys, os, time
from multiprocessing import Pool
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
import sim.teachers as TCH
from sim.core import P, quantise, Estimator, Audit
from sim.sim import Sim, TeacherBank, Rule, NS
from sim.students import teacher_cfgs
from sim.gov import load_gov
from sim.confirm import scenarios, cell_seed, CELLS, FAULTS, FAULTED, PLANTS, load_tuned, conf_rule, RES

RUNS = RES + 'gate1/'
os.makedirs(RUNS, exist_ok=True)
DEV, LOCKED = 18000, 30000           # seed bases (development; locked, simulated once after the freeze)
REPAIR = dict(n=16)
KFILE = RES + 'gate1_kappa.json'
TFILE = RES + 'gate1_tuned.json'


class SelfFedBank(TeacherBank):
    """Truly standalone use of a seat: its memory is driven by its own clipped, quantised command."""
    def commands(self, o, x_in=None):
        u, valid = super().commands(o, x_in)
        self.own = quantise(u, self.p) * self.p.U_RES
        return u, valid

    def update(self, o, u):
        for i, s in enumerate(self.seats):
            s.update(o, self.own[:, i])


def kappa():
    """Sensitivity of the audit's preferred command to a velocity error (median over 64 development states)."""
    sc = scenarios(DEV + 900, 64, plant='servo', seat=False)
    S = Sim(sc, TeacherBank(64, teacher_cfgs()), Rule('vote')); S.run(600)
    o = S.obs(); A = S.audit; ks = []
    for dv in (0.05, 0.1, 0.2):
        e0 = S.est.copy_rows(np.arange(64)); e1 = S.est.copy_rows(np.arange(64)); e1.v_lo = e1.v_lo + dv; e1.v_hi = e1.v_hi + dv
        a0 = A.best_command(e0, o['r'], o['rv'], o['ra_pre'][:, :A.H], n_grid=801); a1 = A.best_command(e1, o['r'], o['rv'], o['ra_pre'][:, :A.H], n_grid=801)
        ok = (np.abs(a0) < 0.9 * P.U_BAR) & (np.abs(a1) < 0.9 * P.U_BAR)
        ks.append(float(np.median(np.abs(a1 - a0)[ok]) / dv))
    k = float(np.median(ks)); json.dump(dict(kappa=k, by_dv=ks), open(KFILE, 'w')); print('kappa', k, ks)
    return k


def make(name, G, C, over_w=None):
    """Returns (rule, bank class, repair, back-calculation off)."""
    ap = dict(trigger='pred', challenger='pred', kappa=G['kappa'], eta=G['eta'])
    K = json.load(open(KFILE))['kappa'] if os.path.exists(KFILE) else 0.0
    if name.startswith('sar'):
        return Rule('solo', seat=int(name[3:])), SelfFedBank, REPAIR, True
    if name.startswith('sa'):
        return Rule('solo', seat=int(name[2:])), SelfFedBank, None, True
    if name == 'R2':
        return conf_rule('weighted_audit_ev', G, C), TeacherBank, None, False
    if name == 'residual':
        return conf_rule('residual', G, C), TeacherBank, None, False
    if name == 'residual_r':
        return conf_rule('residual', G, C), TeacherBank, REPAIR, False
    if name.startswith('R3'):
        # R3: repair + residual disqualification + fixed-weight vote + audit; weights retuned on development data.
        # Variants: _w0 frozen first-study weights; _standing adds the derived standing rule (frozen weights);
        # _noscreen, _noaudit ablations; _fixedN: seat N as fixed incumbent under the same audit.
        Wt = json.load(open(TFILE))[C['plant']]['weights'] if os.path.exists(TFILE) and name not in ('R3_w0', 'R3_standing') else G['weights']
        Wt = over_w if over_w is not None else Wt
        a = dict(ap)
        if name == 'R3_standing':
            a['standing'] = 2 * K
        r = Rule('vote', weights=Wt, appeal=None if name == 'R3_noaudit' else a, pred=G['pred'], cfg=C['residual'],
                 incumbent=int(name[8:]) if name.startswith('R3_fixed') else None)
        if name != 'R3_noscreen':
            r.screen = 'residual'
        return r, TeacherBank, REPAIR, False
    raise KeyError(name)


def run(name, sc, G, C, seed=0, hook=None, over_w=None):
    rule, Bank, rep, nobc = make(name, G, C, over_w); B = len(sc['J'])
    TCH.TAU_AW = 1e12 if nobc else 0.02
    S = Sim(sc, Bank(B, teacher_cfgs()), rule, seed=seed, diag=True, repair=rep)
    S.run(hook=hook); TCH.TAU_AW = 0.02
    return S.summary()


STANDALONE = [f'sa{s}' for s in range(NS)] + [f'sar{s}' for s in range(NS)]
RULES = ['R3', 'R3_w0', 'R3_standing', 'R3_noscreen', 'R3_noaudit', 'R3_fixed4', 'R2', 'residual', 'residual_r'] + STANDALONE


def job(a):
    prefix, base, plant, fault, n, name = a
    path = RUNS + f'{prefix}_{plant}_{fault}_{name}.npz'
    if os.path.exists(path):
        return path
    G = load_gov(0); C = dict(load_tuned()[plant], plant=plant); out = {}
    for i0 in range(0, n, 100):
        m = min(100, n - i0); seed = cell_seed(base, plant, fault) + 1000 * (i0 // 100)
        S = run(name, scenarios(seed, m, plant=plant, **FAULTS[fault]), G, C, seed=seed)
        for k, v in S.items():
            out.setdefault(k, []).append(v)
    np.savez(path, **{k: np.concatenate(v) for k, v in out.items()})
    return path


def _tune_job(a):
    plant, w = a; G = load_gov(0); C = dict(load_tuned()[plant], plant=plant); v = []
    for f in FAULTS:                                   # all five fault settings of the plant, 24 development episodes each
        sc = scenarios(cell_seed(DEV + 300, plant, f), 24, plant=plant, **FAULTS[f])
        v.append(np.log(run('R3_w0', sc, G, C, over_w=w)['ebar']))
    return float(np.concatenate(v).mean())


def tune(nproc=2):
    """Weights of R3, per plant, at most 40 development evaluations (the allowance used for every tuned rule)."""
    G = load_gov(0); out = {}
    with Pool(nproc) as pool:
        for pi, plant in enumerate(PLANTS):
            rng = np.random.default_rng([11, pi]); cands = [np.asarray(G['weights']), np.ones(NS), np.array([1.0, 0.5, 0.5, 0.5, 2.5])]
            while len(cands) < 40:
                cands.append(rng.dirichlet(np.ones(NS) * rng.choice([0.3, 1.0, 3.0])) * NS)
            sc = pool.map(_tune_job, [(plant, w.tolist()) for w in cands])
            out[plant] = dict(weights=cands[int(np.argmin(sc))].tolist(), dev=float(min(sc)), dev_frozen=float(sc[0]), dev_equal=float(sc[1]))
            print(plant, np.round(out[plant]['weights'], 2), 'dev %.3f frozen %.3f equal %.3f' % (min(sc), sc[0], sc[1]), flush=True)
    json.dump(out, open(TFILE, 'w'), indent=1)


def boundary(prefix, base, B=48):
    """Trust boundary.  The frozen second-study rule without evidence test (raw evidence) is run under velocity-sensor
    faults; at every heard appeal the audit's verdict is compared with the verdict of the same audit fed fault-free
    measurements.  x = kappa * |velocity offset| / |dispute|.  Prediction: agreement is near 1 for x < 1/2 and falls
    towards chance beyond."""
    K = json.load(open(KFILE))['kappa']; G = load_gov(0); X, AG = [], []
    for plant in PLANTS:
        for fault in ('vout', 'vin'):
            seed = cell_seed(base, plant, fault) + 500
            sc = scenarios(seed, B, plant=plant, **FAULTS[fault]); C = dict(load_tuned()[plant], plant=plant)
            S = Sim(sc, TeacherBank(B, teacher_cfgs()), conf_rule('republic_appeal', G, C), seed=seed, diag=True)
            orc = Estimator(B, P); ar = np.arange(B)

            def hook(s, d):
                k = s.k - 1; o = d['o']
                orc.update(o['yq'] - s.sc['sens_q'][:, k], o['yv'] - s.sc['sens_v'][:, k], d['u_prev'])
                ch = d['chal']; w = d['win']; m = d['heard'] & (ch >= 0) & (w >= 0) & (s.sc['sens_v'][:, k] != 0)
                if m.any():
                    cm = d['cmd_q'] * P.U_RES
                    Jo = s.audit.cost(orc, cm, o['r'], o['rv'], o['ra_pre'][:, :s.audit.H])
                    chc = np.maximum(ch, 0); wc = np.maximum(w, 0)
                    v_or = Jo[ar, chc] <= Jo[ar, wc]; v_ac = d['upheld']
                    sep = np.abs(cm[ar, chc] - cm[ar, wc])
                    ok = m & (sep > 0)
                    X.append((K * np.abs(s.sc['sens_v'][:, k]) / np.where(sep > 0, sep, 1))[ok]); AG.append((v_or == v_ac)[ok])
            up = [np.zeros(B)]

            def hook2(s, d):
                d['u_prev'] = up[0]; hook(s, d); up[0] = d['u'].copy()
            S.run(hook=hook2)
    X = np.concatenate(X); AG = np.concatenate(AG)
    edges = [0, 0.125, 0.25, 0.5, 1, 2, 4, 1e9]; out = dict(kappa=K, n=int(len(X)), bins=[])
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (X >= lo) & (X < hi)
        out['bins'].append(dict(lo=lo, hi=min(hi, 99), n=int(m.sum()), agree=float(AG[m].mean()) if m.any() else None))
    out['agree_below_quarter'] = float(AG[X < 0.25].mean()); out['agree_above_one'] = float(AG[X > 1].mean())
    json.dump(out, open(RES + f'gate1_boundary_{prefix}.json', 'w'), indent=1)
    print(json.dumps(out['bins'])); print('below 0.25:', out['agree_below_quarter'], 'above 1:', out['agree_above_one'])


if __name__ == '__main__':
    stage = sys.argv[1]; nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    if stage == 'kappa':
        kappa()
    elif stage == 'tune':
        tune(nproc)
    elif stage.startswith('boundary'):
        boundary('dev', DEV) if stage.endswith('dev') else boundary('locked', LOCKED, B=200)
    else:
        if stage == 'locked':
            assert os.path.exists(_PKG + '/plan/gate1_manifest.json'), 'freeze the plan first'
        J = [(stage, DEV if stage == 'dev' else LOCKED, p, f, 48 if stage == 'dev' else 400, r) for p, f in CELLS for r in RULES]
        t0 = time.time()
        with Pool(nproc) as pool:
            for i, r in enumerate(pool.imap_unordered(job, J)):
                if i % 30 == 0:
                    print(i, len(J), round(time.time() - t0), flush=True)
        print('done', round(time.time() - t0), flush=True)
