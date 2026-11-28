"""Confirmatory study (second study): scenarios, comparators and job driver.

Everything here was added after the first study was complete.  The first-study modules are
used unchanged except for backward-compatible hooks in sim/sim.py (the stored first-study runs
reproduce bit-for-bit; see tests/test_regression.py).

New elements
  * plant 'flex': a two-mass flexible drive (motor - compliant shaft - load), simulated with an exact
    zero-order-hold discretisation.  The controllers, the information set and the audit keep the rigid
    one-inertia model of the first study, so the audit's plant model is wrong on this plant.
  * shared sensor faults: bursts in which the velocity measurement carries an offset larger than the
    declared noise bound.  The same corrupted measurement feeds every seat, the information set, the
    audit and the residual supervisor.
  * an evidence test (kinematic consistency of the two measurements) that bars appeals while it fires.
  * comparators: standalone controllers without back-calculation; a residual-based fault-detection
    supervisor; a fixed incumbent with the same challenger selection, audit and margin as the audited vote.

usage: python3 sim/confirm.py dev|tune|pilot|locked [nproc]
"""
import numpy as np, json, sys, os, time
from multiprocessing import Pool
from scipy.linalg import expm
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
import sim.teachers as TCH
import sim.sim as SIM
from sim.core import make_scenarios, P, SEATS, elect_batch
from sim.sim import Sim, StudentBank, TeacherBank, Rule, NS
from sim.students import load_bank, teacher_cfgs
from sim.gov import load_gov
from sim.experiments import make_rule

RES = _PKG + '/results/'
RUNS = RES + 'confirm/'
os.makedirs(RUNS, exist_ok=True)

# ----------------------------------------------------------------------------
# Scenarios
# ----------------------------------------------------------------------------
FLEX = dict(Jm=(1.5e-3, 2.0e-3), Jl=(0.3e-3, 0.7e-3), fa=(15.0, 80.0), zeta=(0.02, 0.06), bl=(0.2e-3, 1.0e-3),
            tau_scale=0.5 / 0.7)
SENS = dict(rate=1.0, amp=(1.5, 4.0), dur=(25, 250))      # velocity offset in units of NV_BAR; duration in samples


def add_flex(sc, seed, p=P, F=FLEX):
    """Two-mass drive.  x = [q, v, q_l, v_l]; inputs (u - d) on the motor, tau on the load.
        J_m dv   = u - d - b v - k (q - q_l) - c (v - v_l)
        J_l dv_l =             k (q - q_l) + c (v - v_l) - b_l v_l - tau
    The measured and tracked coordinate is the motor angle q, as in the first study."""
    B = len(sc['J']); T = p.T
    Ad = np.zeros((B, 4, 4)); Bd = np.zeros((B, 4, 2)); par = np.zeros((B, 5))
    for i in range(B):
        rng = np.random.default_rng([seed, i, 55])
        Jm = rng.uniform(*F['Jm']); Jl = rng.uniform(*F['Jl']); fa = np.exp(rng.uniform(np.log(F['fa'][0]), np.log(F['fa'][1])))
        k = Jl * (2 * np.pi * fa)**2; c = 2 * rng.uniform(*F['zeta']) * np.sqrt(k * Jl); bl = rng.uniform(*F['bl'])
        b = sc['b'][i]
        A = np.array([[0, 1, 0, 0], [-k / Jm, -(b + c) / Jm, k / Jm, c / Jm],
                      [0, 0, 0, 1], [k / Jl, c / Jl, -k / Jl, -(c + bl) / Jl]])
        Bc = np.array([[0, 0], [1 / Jm, 0], [0, 0], [0, -1 / Jl]])
        M = np.zeros((6, 6)); M[:4, :4] = A; M[:4, 4:] = Bc
        E = expm(M * T); Ad[i] = E[:4, :4]; Bd[i] = E[:4, 4:]
        sc['J'][i] = Jm; par[i] = (Jm, Jl, k, c, bl)
    sc['tau'] = sc['tau'] * F['tau_scale']
    sc['flex_Ad'], sc['flex_Bd'], sc['flex_par'] = Ad, Bd, par
    return sc


def add_sensor_faults(sc, seed, kind='vout', p=P, S=SENS):
    """Shared sensor faults (bursts, rate 1/s, 25-250 samples).
      vout : velocity offset of 1.5-4 times the declared bound NV_BAR (violates the declared sensor model)
      vin  : velocity offset of 0.5-0.95 NV_BAR minus the ordinary noise (inside the declared model)
      qstep: position (encoder) offset of 1-5 mrad (violates the declared bound NQ_BAR = 0.2 mrad)"""
    B, N = sc['tau'].shape
    sv = np.zeros((B, N)); sq = np.zeros((B, N)); ev = []
    for i in range(B):
        rng = np.random.default_rng([seed, i, 66]); e = []
        k = int(rng.exponential(1.0 / S['rate']) / p.T) + 50
        while k < N - 10:
            n = int(rng.integers(S['dur'][0], S['dur'][1] + 1)); sg = rng.choice([-1, 1]); a = rng.uniform(0, 1)
            if kind == 'vout':
                off = sg * (S['amp'][0] + a * (S['amp'][1] - S['amp'][0])) * p.NV_BAR; sv[i, k:k + n] = off
            elif kind == 'vin':
                off = sg * (0.5 + a * 0.45) * p.NV_BAR; sv[i, k:k + n] = off
            else:
                off = sg * (1.0 + a * 4.0) * 1e-3; sq[i, k:k + n] = off
            e.append((k, n, off))
            k += n + int(rng.exponential(1.0 / S['rate']) / p.T) + 50
        ev.append(e)
    if kind == 'vin':                       # keep the total velocity error inside the declared bound
        tot = np.clip(sc['nv'] + sv, -p.NV_BAR, p.NV_BAR); sv = tot - sc['nv']
    sc['sens_v'] = sv; sc['sens_q'] = sq; sc['sens_mask'] = (sv != 0) | (sq != 0); sc['ev_sens'] = ev
    return sc


def scenarios(seed, B, plant='servo', seat=True, sensor=False, profile=None, **kw):
    cond = dict(profile=profile or ('typical' if plant == 'flex' else 'envelope'))
    if seat:
        cond.update(fault_rate=1.0, fault_common=0.3)
    cond.update(kw)
    sc = make_scenarios(seed, B, **cond)
    if plant == 'flex':
        add_flex(sc, seed)
    if sensor:
        add_sensor_faults(sc, seed, 'vout' if sensor is True else sensor)
    return sc


# ----------------------------------------------------------------------------
# Evidence test: kinematic consistency of the two measurements
# ----------------------------------------------------------------------------
EV_WINS = (1, 2, 4, 8, 16, 32)
EV_HOLD = 16


def evidence_init(rule, B):
    W = max(EV_WINS)
    rule.st['ev_q'] = np.zeros((B, W + 1)); rule.st['ev_v'] = np.zeros((B, W + 1))
    rule.st['ev_n'] = np.zeros(B, int); rule.st['ev_hold'] = np.zeros(B, int)


def evidence_ok(rule, c, gamma=None, hold=EV_HOLD):
    """Sound test of the declared sensor model.  Between samples the acceleration is constant, so
    q_k - q_{k-n} = T * sum of (v_j + v_{j+1})/2 exactly; with |position error| <= NQ_BAR and
    |velocity error| <= NV_BAR the measured quantities satisfy
        | (yq_k - yq_{k-n}) - T * sum (yv_j + yv_{j+1})/2 |  <=  2 NQ_BAR + n T NV_BAR      for every window n.
    A violation proves that a measurement left its declared bound; under the declared model the test never
    fires.  After a violation the evidence stays inadmissible for `hold` samples.  gamma (rad/s) replaces
    NV_BAR by a tighter tolerance (the test is then no longer sound).  Evaluated once per sample and rule."""
    if '_ev_ok' in c:
        return c['_ev_ok']
    st = rule.st; o = c['o']; p = P
    hq = np.roll(st['ev_q'], 1, 1); hq[:, 0] = o['yq']; hv = np.roll(st['ev_v'], 1, 1); hv[:, 0] = o['yv']
    st['ev_q'], st['ev_v'] = hq, hv
    st['ev_n'] = st['ev_n'] + 1
    ct = np.cumsum(0.5 * (hv[:, :-1] + hv[:, 1:]) * p.T, 1)       # ct[:, n-1]: trapezoid sum over the last n samples
    bad = np.zeros(len(hq), bool)
    for n in EV_WINS:
        D = (hq[:, 0] - hq[:, n]) - ct[:, n - 1]
        bad |= (st['ev_n'] > n) & (np.abs(D) > 2 * p.NQ_BAR + n * p.T * (p.NV_BAR if gamma is None else gamma))
    st['ev_hold'] = np.where(bad, hold, np.maximum(st['ev_hold'] - 1, 0))
    c['_ev_ok'] = st['ev_hold'] == 0
    return c['_ev_ok']


SIM.GATES['evidence'] = (evidence_init, lambda rule, c: evidence_ok(rule, c, rule.appeal.get('ev_gamma')))


# ----------------------------------------------------------------------------
# Residual-based fault detection: a supervisor (comparator) and a disqualification screen
# ----------------------------------------------------------------------------
def residual_init(rule, B):
    rule.st['m'] = np.zeros((B, NS)); rule.st['flag'] = np.zeros((B, NS), bool)
    if rule.cfg.get('gate') and 'ev_q' not in rule.st:
        evidence_init(rule, B)


def residual_flags(rule, c):
    """For every seat, the residual is the difference between its nomination and a model-based reference
    command (inverse rigid-body model with a PD error term and the midpoint of the load interval of the
    information set).  An exponentially weighted mean of the residual is compared with a threshold; a flagged
    seat is cleared when the mean falls below half the threshold.  With gate=True the memory and the flags are
    frozen while the evidence test reports that the two measurements disagree.
    Settings (tuned on development episodes): alpha, thr, omega, gate."""
    g = rule.cfg; p = P; o = c['o']; st = rule.st
    l_lo, l_hi = c['est'].load_hull()
    e = o['yq'] - o['r']; ev = o['yv'] - o['rv']; w = g['omega']
    u_ref = np.clip(p.J0 * (o['ra'] - 2 * w * ev - w * w * e) + 0.5 * (l_lo + l_hi), -p.U_BAR, p.U_BAR)
    rho = c['cmd_q'] * p.U_RES - u_ref[:, None]
    m = (1 - g['alpha']) * st['m'] + g['alpha'] * rho
    flag = np.where(st['flag'], np.abs(m) > 0.5 * g['thr'], np.abs(m) > g['thr'])
    if g.get('gate'):
        fr = ~evidence_ok(rule, c, None if rule.appeal is None else rule.appeal.get('ev_gamma'))
        m = np.where(fr[:, None], st['m'], m); flag = np.where(fr[:, None], st['flag'], flag)
    st['m'] = m; st['flag'] = flag
    return m, flag


def residual_decide(rule, c, out, from_seat):
    """Residual-based supervisor (no audit).  It applies the highest-priority admitted seat that is not
    flagged ('priority'), or holds a fixed-weight election among the seats that are not flagged ('vote').
    If every admitted seat is flagged it falls back on the seat with the smallest residual."""
    g = rule.cfg
    cmd_q, valid, adm = c['cmd_q'], c['valid'], c['adm']
    B = cmd_q.shape[0]
    m, flag = residual_flags(rule, c)
    cand = valid & adm
    ok = cand & ~flag
    none = ~ok.any(1)
    if none.any():
        best = np.where(cand, np.abs(m), np.inf).argmin(1)
        ok[none, best[none]] = cand[none, best[none]]
    if g['policy'] == 'priority':
        j = np.full(B, -1)
        for s in g['order'][::-1]:
            j = np.where(ok[:, s], s, j)
    else:
        j, _, _, _ = elect_batch(cmd_q, ok, adm, c['uprev_q'], np.broadcast_to(np.asarray(g['weights'], float), (B, NS)))
    out['win'] = j
    return from_seat(j)


def screen_apply(rule, c, valid):
    """Disqualification: a flagged seat neither votes nor stands, unless that would leave no admitted seat."""
    m, flag = residual_flags(rule, c)
    ok = valid & ~flag
    none = ~(ok & c['adm']).any(1)
    return np.where(none[:, None], valid, ok)


SIM.EXT['residual'] = (residual_init, residual_decide)
SIM.SCREENS['residual'] = (residual_init, screen_apply)


# ----------------------------------------------------------------------------
# Rules of the confirmatory study
# ----------------------------------------------------------------------------
def conf_rule(name, G, C=None, **over):
    """G: tuned components of the first study (frozen).  C: components tuned for this study."""
    ap = dict(trigger='pred', challenger='pred', kappa=G['kappa'], eta=G['eta'])
    ap.update(over)
    if name.startswith('nobc'):                     # standalone seat without back-calculation
        return Rule('solo', seat=int(name[4:]))
    if name.startswith('fixedaudit'):               # fixed incumbent, same challenger selection, audit and margin
        return Rule('vote', weights=G['weights'], appeal=ap, pred=G['pred'], incumbent=int(name[10:]))
    if name == 'weighted_audit_ev':                 # weighted vote + audit, appeals barred while evidence is inadmissible
        return Rule('vote', weights=G['weights'], appeal=dict(ap, gate='evidence'), pred=G['pred'])
    if name == 'equal_audit_ev':
        return Rule('vote', appeal=dict(ap, gate='evidence'), pred=G['pred'])
    if name.startswith('fixedev'):
        return Rule('vote', weights=G['weights'], appeal=dict(ap, gate='evidence'), pred=G['pred'], incumbent=int(name[7:]))
    if name == 'residual':
        return Rule('residual', cfg=C['residual'])
    if name in ('full', 'full_noaudit', 'full_notest'):  # disqualification + weighted vote (+ audit) (+ evidence test)
        a2 = None if name == 'full_noaudit' else (dict(ap) if name == 'full_notest' else dict(ap, gate='evidence'))
        r = Rule('vote', weights=G['weights'], appeal=a2, pred=G['pred'], cfg=C['residual'])
        r.screen = 'residual'
        return r
    if name == 'weighted_audit_ev_rt':              # as weighted_audit_ev, weights retuned for this study
        return Rule('vote', weights=C['weights'], appeal=dict(ap, gate='evidence'), pred=G['pred'])
    return make_rule(name, G)


def run_rule(name, sc, G, C=None, bank='teacher', W=None, seed=0, **over):
    B = len(sc['J'])
    TCH.TAU_AW = 1e12 if name.startswith('nobc') else 0.02
    b = StudentBank(B, W) if bank == 'student' else TeacherBank(B, teacher_cfgs())
    S = Sim(sc, b, conf_rule(name, G, C, **over), seed=seed, diag=True).run().summary()
    TCH.TAU_AW = 0.02
    return S


# ----------------------------------------------------------------------------
# Conditions
# ----------------------------------------------------------------------------
PLANTS = ['servo', 'flex']
FAULTS = {'none': dict(seat=False, sensor=False), 'seat': dict(seat=True, sensor=False),
          'vout': dict(seat=True, sensor='vout'), 'vin': dict(seat=True, sensor='vin'),
          'qstep': dict(seat=True, sensor='qstep')}
FAULTED = ['seat', 'vout', 'vin', 'qstep']
CELLS = [(p, f) for p in PLANTS for f in FAULTS]
DEV_TUNE, DEV_PILOT, LOCKED = 15100, 16000, 20000     # seed bases; locked seeds are used once, after the freeze
PRIMARY = ('flex', 'vout')


def cell_seed(base, plant, fault):
    return base + 10 * PLANTS.index(plant) + list(FAULTS).index(fault) + 1


def dev_eval(name, plant, G, C=None, B=24, base=DEV_TUNE, **over):
    """Mean log endpoint over the four fault cells of one plant (development seeds)."""
    v = []
    for f in FAULTED:
        sc = scenarios(cell_seed(base, plant, f), B, plant=plant, **FAULTS[f])
        v.append(np.log(run_rule(name, sc, G, C, **over)['ebar']))
    return float(np.concatenate(v).mean())


def _tune_job(a):
    kind, plant, arg = a
    G = load_gov(0)
    if kind == 'rule':
        return dev_eval(arg, plant, G)
    if kind == 'residual':
        return dev_eval('residual', plant, G, dict(residual=arg))
    if kind == 'weights':
        return dev_eval('weighted_audit_ev_rt', plant, G, dict(weights=arg))


def tune(nproc=2):
    """Development-only selection.  One allowance for every tuned comparator: at most 40 evaluations per plant."""
    t0 = time.time(); G = load_gov(0); out = {}
    with Pool(nproc) as pool:
        for plant in PLANTS:
            o = {}
            nobc = pool.map(_tune_job, [('rule', plant, f'nobc{s}') for s in range(NS)])
            o['nobc_dev'] = nobc; o['best_nobc'] = int(np.argmin(nobc))
            fx = pool.map(_tune_job, [('rule', plant, f'fixedev{s}') for s in range(NS)])
            o['fixedev_dev'] = fx; o['incumbent'] = int(np.argmin(fx))
            order = [int(i) for i in np.argsort(nobc)]
            rng = np.random.default_rng([7, PLANTS.index(plant)]); cfgs = []
            while len(cfgs) < 40:
                cfgs.append(dict(alpha=float(rng.choice([0.05, 0.1, 0.2, 0.5, 1.0])),
                                 thr=float(rng.choice([0.05, 0.08, 0.12, 0.18, 0.25, 0.35])),
                                 omega=float(rng.choice([30.0, 60.0, 120.0])),
                                 policy=str(rng.choice(['priority', 'vote'])), gate=bool(rng.integers(0, 2)),
                                 order=order, weights=G['weights']))
            rs = pool.map(_tune_job, [('residual', plant, cf) for cf in cfgs])
            o['residual'] = cfgs[int(np.argmin(rs))]; o['residual_dev'] = float(min(rs)); o['residual_grid'] = [(r, cf) for r, cf in zip(rs, cfgs)]
            rng = np.random.default_rng([8, PLANTS.index(plant)]); cands = [np.asarray(G['weights']), np.ones(NS)]
            inv = np.exp(-(np.array(nobc) - min(nobc))); cands.append(inv / inv.mean())
            while len(cands) < 40:
                cands.append(rng.dirichlet(np.ones(NS) * rng.choice([0.3, 1.0, 3.0])) * NS)
            ws = pool.map(_tune_job, [('weights', plant, w.tolist()) for w in cands])
            o['weights'] = cands[int(np.argmin(ws))].tolist(); o['weights_dev'] = float(min(ws)); o['weights_frozen_dev'] = float(ws[0])
            out[plant] = o
            print(plant, 'best standalone', o['best_nobc'], np.round(nobc, 3), '| incumbent', o['incumbent'], np.round(fx, 3),
                  '| residual %.3f' % o['residual_dev'], {k: v for k, v in o['residual'].items() if k not in ('order', 'weights')},
                  '| weights %.3f (frozen %.3f)' % (o['weights_dev'], ws[0]), np.round(o['weights'], 2), 'time', round(time.time() - t0), flush=True)
    json.dump(out, open(RES + 'confirm_tuned.json', 'w'), indent=1)


def load_tuned():
    return json.load(open(RES + 'confirm_tuned.json'))


# ----------------------------------------------------------------------------
# Jobs (pilot on development seeds; locked test on fresh seeds)
# ----------------------------------------------------------------------------
TEACHER_RULES = ([f'nobc{s}' for s in range(NS)] + ['solo0', 'vote', 'republic', 'appeal', 'republic_appeal',
                 'weighted_audit_ev', 'weighted_audit_ev@g1',
                 'weighted_audit_ev@g2', 'equal_audit_ev', 'weighted_audit_ev@tol0.15', 'weighted_audit_ev@tol0.08',
                 'weighted_audit_ev_rt', 'residual', 'full', 'full_noaudit', 'switch_matched', 'lookahead_all']
                 + ['fixedaudit0'] + [f'fixedev{s}' for s in range(NS)])
STUDENT_RULES = ['vote', 'appeal', 'republic_appeal', 'weighted_audit_ev', 'fixedaudit0', 'fixedev0']


def job(a):
    tag, base, plant, fault, n, bank, tseed, rname = a
    path = RUNS + tag + '.npz'
    if os.path.exists(path):
        return tag
    name, _, opt = rname.partition('@')
    gs, over = tseed, {}
    if opt.startswith('g'):
        gs = int(opt[1:])
    elif opt.startswith('tol'):
        over = dict(ev_gamma=float(opt[3:]))
    G = load_gov(gs); C = load_tuned()[plant]
    W = load_bank(RES + f'students_seed{tseed}.npz') if bank == 'student' else None
    out = {}
    for i0 in range(0, n, 100):
        m = min(100, n - i0); seed = cell_seed(base, plant, fault) + 1000 * (i0 // 100)
        sc = scenarios(seed, m, plant=plant, **FAULTS[fault])
        S = run_rule(name, sc, G, C, bank=bank, W=W, seed=seed, **over)
        for k, v in S.items():
            out.setdefault(k, []).append(v)
    np.savez(path, **{k: np.concatenate(v) for k, v in out.items()})
    return tag


def jobs(prefix, base, n, n_student, cells=CELLS):
    J = []
    for plant, fault in cells:
        for r in TEACHER_RULES:
            J.append((f'{prefix}_{plant}_{fault}_teacher_{r}', base, plant, fault, n, 'teacher', 0, r))
    for plant, fault in cells:
        for ts in (0, 1, 2):
            for r in STUDENT_RULES:
                J.append((f'{prefix}_{plant}_{fault}_student{ts}_{r}', base, plant, fault, n_student, 'student', ts, r))
    return J


if __name__ == '__main__':
    stage = sys.argv[1]; nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    if stage == 'tune':
        tune(nproc)
    else:
        if stage == 'locked':
            assert os.path.exists(_PKG + '/plan/confirm_manifest.json'), 'freeze the plan first'
        J = jobs('pilot', DEV_PILOT, 40, 20) if stage == 'pilot' else jobs('locked', LOCKED, 400, 200)
        t0 = time.time()
        with Pool(nproc) as pool:
            for i, tag in enumerate(pool.imap_unordered(job, J)):
                if i % 20 == 0:
                    print(i, len(J), tag, round(time.time() - t0), flush=True)
        print('done', round(time.time() - t0), flush=True)
