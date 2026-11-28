"""Analysis of the confirmatory study.  Reads results/confirm/<prefix>_*.npz, writes
results/confirm_summary[_pilot].json and results/source/confirm_*.csv.

usage: python3 sim/confirm_analysis.py locked|pilot

Endpoint, contrasts and bootstrap are those of the first study: per-episode normalised mean squared
tracking error; paired mean log ratio between two rules on the same episodes; percentile bootstrap over
episodes (10,000 resamples, fixed seed).  Hypotheses are those of plan/confirm_plan.md.
"""
import numpy as np, json, sys, os, csv
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
from sim.confirm import (RUNS, RES, CELLS, PLANTS, FAULTS, FAULTED, PRIMARY, TEACHER_RULES, STUDENT_RULES,
                         load_tuned, NS)
from sim.core import P, SEATS

PREFIX = sys.argv[1] if len(sys.argv) > 1 else 'locked'
NB = 10000
MARGIN = np.log(0.95)
rng = np.random.default_rng(20261123)
TUNED = load_tuned()
_cache = {}


def run(plant, fault, rule, bank='teacher'):
    k = f'{PREFIX}_{plant}_{fault}_{bank}_{rule}'
    if k not in _cache:
        _cache[k] = dict(np.load(RUNS + k + '.npz'))
    return _cache[k]


def logE(plant, fault, rule, bank='teacher'):
    if bank == 'student':               # mean over the three replicate banks, as in the first study
        return np.mean([np.log(run(plant, fault, rule, f'student{s}')['ebar']) for s in range(3)], 0)
    return np.log(run(plant, fault, rule, bank)['ebar'])


def boot(d):
    d = np.asarray(d); n = len(d); m = d[rng.integers(0, n, (NB, n))].mean(1)
    p2 = 2 * min((m >= 0).mean(), (m <= 0).mean())
    return dict(ratio=float(np.exp(d.mean())), lo=float(np.exp(np.quantile(m, 0.025))), hi=float(np.exp(np.quantile(m, 0.975))),
                p=float(max(p2, 1.0 / NB)), n=int(n), sd=float(d.std(ddof=1)))


def holm(ps):
    ps = np.asarray(ps); order = np.argsort(ps); m = len(ps); adj = np.zeros(m); mx = 0
    for r, i in enumerate(order):
        mx = max(mx, (m - r) * ps[i]); adj[i] = min(1.0, mx)
    return adj


def comparators(plant):
    T = TUNED[plant]
    assert T['incumbent'] == 0          # the frozen rule R1 is compared with the same incumbent seat (fixedaudit0)
    return dict(standalone=f"nobc{T['best_nobc']}", residual='residual', fixed_R1='fixedaudit0', fixed_R2=f"fixedev{T['incumbent']}")


R1, R2 = 'republic_appeal', 'weighted_audit_ev'
OUT = dict(prefix=PREFIX, tuned={p: {k: v for k, v in TUNED[p].items() if k != 'residual_grid'} for p in PLANTS},
           cells={}, seats=SEATS)

for plant, fault in CELLS:
    cm = comparators(plant); c = {}
    gm = {r: float(np.exp(logE(plant, fault, r).mean())) for r in TEACHER_RULES}
    c['n'] = int(len(logE(plant, fault, R1)))
    c['gm'] = gm
    c['rms_mrad'] = {r: float(1e3 * np.sqrt((run(plant, fault, r)['rms']**2).mean())) for r in TEACHER_RULES}
    c['rms_load_mrad'] = {r: float(1e3 * np.sqrt((run(plant, fault, r)['rms_load']**2).mean())) for r in TEACHER_RULES}
    hind = min((f'nobc{s}' for s in range(NS)), key=lambda r: gm[r])
    hind_fx = {'R1': 'fixedaudit0', 'R2': min((f'fixedev{s}' for s in range(NS)), key=lambda r: gm[r])}
    c['hindsight_standalone'] = hind; c['hindsight_fixed'] = hind_fx
    vs = {}
    for tag, rule in (('R1', R1), ('R2', R2), ('FULL', 'full')):
        a = logE(plant, fault, rule)
        comp = dict(standalone=cm['standalone'], residual='residual', fixed=cm['fixed_R1' if tag == 'R1' else 'fixed_R2'], hindsight_standalone=hind,
                    hindsight_fixed=hind_fx['R1' if tag == 'R1' else 'R2'], standalone_bc='solo0', vote='vote', weighted_vote='republic',
                    equal_audit='appeal', rotation='switch_matched', all_audit='lookahead_all',
                    fixed_hinf=('fixedaudit0' if tag == 'R1' else 'fixedev0'), standalone_hinf='nobc0')
        if tag == 'FULL':
            comp.update(R2=R2, noaudit='full_noaudit')
        if tag == 'R2':
            comp.update(R1=R1, equal_audit_ev='equal_audit_ev', retuned='weighted_audit_ev_rt', tol015='weighted_audit_ev@tol0.15',
                        tol008='weighted_audit_ev@tol0.08')
        vs[tag] = {k: dict(boot(a - logE(plant, fault, r)), rule=r) for k, r in comp.items()}
    # replicate components (weights and challenger predictor of replicates 1, 2) against the standalone comparator
    for g in (1, 2):
        vs['R2'][f'g{g}_standalone'] = boot(logE(plant, fault, f'{R2}@g{g}') - logE(plant, fault, cm['standalone']))
    c['vs'] = vs
    # guards and diagnostics
    G = {}
    for r in TEACHER_RULES:
        S = run(plant, fault, r); N = P.N; n = len(S['ebar'])
        g = dict(viol=int(S['viol'].sum()), backup=float(S['backup'].mean()), unsound=float(S['unsound'].mean() / N),
                 incons=float(S['incons'].mean() / N), lviol=float(S['lviol'].mean()), rviol=float(S['rviol'].mean()),
                 emax_mrad=float(1e3 * S['emax'].max()), heard=float(S['heard'].mean()), upheld=float(S['upheld'].mean()),
                 barred=float(S['barred'].mean()), n_eval=float(S['n_eval'].mean()), src=S['src'].mean(0).tolist(),
                 effort=float(S['effort'].mean()), tv=float(S['tv'].mean()))
        if S['n_sens'].sum() > 0:
            se = (S['rms']**2 * N).sum()
            g['rms_in_mrad'] = float(1e3 * np.sqrt(S['se_sens'].sum() / S['n_sens'].sum()))
            g['rms_out_mrad'] = float(1e3 * np.sqrt((se - S['se_sens'].sum()) / (N * n - S['n_sens'].sum())))
            g['sens_share'] = float(S['n_sens'].sum() / (N * n))
        if S['n_seat'].sum() > 0:
            g['seat_share'] = float(S['n_seat'].sum() / (N * n))
        G[r] = g
    c['guards'] = G
    # learned seats (three replicate banks): frozen rules only
    st = {}
    try:
        for tag, rule, fx in (('R1', R1, 'fixedaudit0'), ('R2', R2, 'fixedev0')):
            a = logE(plant, fault, rule, 'student')
            st[tag] = dict(fixed_hinf=boot(a - logE(plant, fault, fx, 'student')), vote=boot(a - logE(plant, fault, 'vote', 'student')),
                           equal_audit=boot(a - logE(plant, fault, 'appeal', 'student')),
                           standalone=boot(a[:len(a)] - logE(plant, fault, cm['standalone'])[:len(a)]))
        st['R2']['R1'] = boot(logE(plant, fault, R2, 'student') - logE(plant, fault, R1, 'student'))
        st['viol'] = int(sum(run(plant, fault, r, f'student{s}')['viol'].sum() for r in STUDENT_RULES for s in range(3)))
        st['gm'] = {r: float(np.exp(logE(plant, fault, r, 'student').mean())) for r in STUDENT_RULES}
    except FileNotFoundError:
        st = None
    c['student'] = st
    OUT['cells'][f'{plant}/{fault}'] = c

# ---------------------------------------------------------------- pooled contrasts
def pooled(cells, a, bsel):
    return boot(np.concatenate([logE(p, f, a) - logE(p, f, bsel(p)) for p, f in cells]))


POOLS = {'servo_faulted': [('servo', f) for f in FAULTED], 'flex_faulted': [('flex', f) for f in FAULTED],
         'all_faulted': [(p, f) for p in PLANTS for f in FAULTED], 'seat_only': [(p, 'seat') for p in PLANTS],
         'sensor': [(p, f) for p in PLANTS for f in ('vout', 'vin', 'qstep')], 'fault_free': [(p, 'none') for p in PLANTS]}
OUT['pooled'] = {}
for name, cells in POOLS.items():
    o = {}
    for tag, rule in (('R1', R1), ('R2', R2), ('FULL', 'full')):
        o[tag] = dict(standalone=pooled(cells, rule, lambda p: comparators(p)['standalone']),
                      residual=pooled(cells, rule, lambda p: 'residual'),
                      fixed=pooled(cells, rule, lambda p: comparators(p)['fixed_R1' if tag == 'R1' else 'fixed_R2']),
                      fixed_hinf=pooled(cells, rule, lambda p: 'fixedaudit0' if tag == 'R1' else 'fixedev0'),
                      vote=pooled(cells, rule, lambda p: 'vote'), equal_audit=pooled(cells, rule, lambda p: 'appeal'),
                      rotation=pooled(cells, rule, lambda p: 'switch_matched'))
    o['R2']['R1'] = pooled(cells, R2, lambda p: R1); o['FULL']['R2'] = pooled(cells, 'full', lambda p: R2)
    o['R2']['tol015'] = pooled(cells, R2, lambda p: 'weighted_audit_ev@tol0.15')
    o['R2']['retuned'] = pooled(cells, R2, lambda p: 'weighted_audit_ev_rt')
    OUT['pooled'][name] = o

# ---------------------------------------------------------------- hypotheses (plan/confirm_plan.md, section 6)
def sup(b):          # superiority by the 5 % margin: upper 95 % bound of the ratio below 0.95
    return bool(b['hi'] < 0.95)


def verdict(b):
    if b['hi'] < 1.0:
        return 'better'
    if b['lo'] > 1.0:
        return 'worse'
    if b['lo'] > 0.95 and b['hi'] < 1 / 0.95:
        return 'equivalent'
    return 'inconclusive'


pk = f'{PRIMARY[0]}/{PRIMARY[1]}'; C = OUT['cells']
H = {}
H['C1'] = {k: dict(C[k]['vs']['R1']['standalone'], pass_=sup(C[k]['vs']['R1']['standalone'])) for k in ('servo/seat', 'flex/seat', pk)}
H['C1']['confirmed_seat'] = bool(H['C1']['servo/seat']['pass_'] and H['C1']['flex/seat']['pass_'])
H['C1']['confirmed_primary'] = bool(H['C1'][pk]['pass_'])
H['C2'] = dict(standalone=C[pk]['vs']['R2']['standalone'], residual=C[pk]['vs']['R2']['residual'])
H['C2']['pass_'] = bool(sup(H['C2']['standalone']) and sup(H['C2']['residual']))
H['C3'] = dict(C[pk]['vs']['R2']['fixed'], verdict=verdict(C[pk]['vs']['R2']['fixed']))
# secondary family: the three comparisons of R2 in the nine other cells, Holm-adjusted
fam = [(k, comp) for k in C if k != pk for comp in ('standalone', 'residual', 'fixed')]
adj = holm([C[k]['vs']['R2'][comp]['p'] for k, comp in fam])
for (k, comp), a in zip(fam, adj):
    C[k]['vs']['R2'][comp]['p_holm'] = float(a)
    C[k]['vs']['R2'][comp]['verdict'] = verdict(C[k]['vs']['R2'][comp]) if a < 0.05 or verdict(C[k]['vs']['R2'][comp]) == 'equivalent' else 'inconclusive'
H['secondary_counts'] = {comp: {v: int(sum(C[k]['vs']['R2'][comp]['verdict'] == v for k, cc in fam if cc == comp))
                                for v in ('better', 'worse', 'equivalent', 'inconclusive')} for comp in ('standalone', 'residual', 'fixed')}
OUT['hyp'] = H
OUT['n_viol_total'] = int(sum(C[k]['guards'][r]['viol'] for k in C for r in TEACHER_RULES))
OUT['n_episode_runs'] = int(sum(C[k]['n'] for k in C) * len(TEACHER_RULES))

json.dump(OUT, open(RES + ('confirm_summary.json' if PREFIX == 'locked' else f'confirm_summary_{PREFIX}.json'), 'w'), indent=1)

# ---------------------------------------------------------------- source data
if PREFIX == 'locked':
    os.makedirs(RES + 'source', exist_ok=True)
    with open(RES + 'source/confirm_contrasts.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['plant', 'faults', 'rule', 'comparator', 'comparator_rule', 'ratio', 'ci_lo', 'ci_hi', 'p', 'n'])
        for k, c in C.items():
            for tag in ('R1', 'R2', 'FULL'):
                for comp, b in c['vs'][tag].items():
                    w.writerow(k.split('/') + [tag, comp, b.get('rule', ''), b['ratio'], b['lo'], b['hi'], b['p'], b['n']])
    with open(RES + 'source/confirm_rules.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['plant', 'faults', 'rule', 'gm_ebar', 'rms_mrad', 'limit_violations', 'backup_share', 'unsound_share',
                                       'heard', 'upheld', 'barred', 'rms_in_sensor_fault_mrad', 'rms_outside_mrad'])
        for k, c in C.items():
            for r in TEACHER_RULES:
                g = c['guards'][r]
                w.writerow(k.split('/') + [r, c['gm'][r], c['rms_mrad'][r], g['viol'], g['backup'], g['unsound'], g['heard'], g['upheld'],
                                           g['barred'], g.get('rms_in_mrad', ''), g.get('rms_out_mrad', '')])

# ---------------------------------------------------------------- console report
print('tuned:', {p: (TUNED[p]['best_nobc'], TUNED[p]['incumbent']) for p in PLANTS})
for k, c in C.items():
    f = lambda b: '%.2f (%.2f-%.2f)' % (b['ratio'], b['lo'], b['hi'])
    print('%-12s n=%d R1: standalone %s residual %s fixed %s | R2: standalone %s residual %s fixed %s | R2/R1 %s' % (
        k, c['n'], f(c['vs']['R1']['standalone']), f(c['vs']['R1']['residual']), f(c['vs']['R1']['fixed']),
        f(c['vs']['R2']['standalone']), f(c['vs']['R2']['residual']), f(c['vs']['R2']['fixed']), f(c['vs']['R2']['R1'])))
print('C1', {k: (round(v['ratio'], 3), v['pass_']) for k, v in H['C1'].items() if isinstance(v, dict)})
print('C2', round(H['C2']['standalone']['ratio'], 3), round(H['C2']['residual']['ratio'], 3), H['C2']['pass_'])
print('C3', round(H['C3']['ratio'], 3), H['C3']['verdict'])
print('secondary', H['secondary_counts'], 'violations', OUT['n_viol_total'])
