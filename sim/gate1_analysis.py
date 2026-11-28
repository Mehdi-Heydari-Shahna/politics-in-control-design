"""Analysis of the gate-1 study.  usage: python3 sim/gate1_analysis.py locked|dev
Gate (plan/gate1_plan.md): in each of the eight cells with faults the upper bound of the 95 % interval of
R3's error relative to the best truly standalone controller of that cell (chosen in hindsight among five
controllers x raw/repaired velocity) is below 0.95, and in the two fault-free cells it is below 1.05."""
import numpy as np, json, sys
import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
from sim.gate1 import RUNS, RULES, STANDALONE, RES
from sim.confirm import CELLS, PLANTS, FAULTS, FAULTED
from sim.core import P
PRE = sys.argv[1] if len(sys.argv) > 1 else 'locked'
rng = np.random.default_rng(20261125); NB = 10000
D = lambda p, f, r: np.load(RUNS + f'{PRE}_{p}_{f}_{r}.npz')
L = lambda p, f, r: np.log(D(p, f, r)['ebar'])


def boot(d):
    d = np.asarray(d); m = d[rng.integers(0, len(d), (NB, len(d)))].mean(1)
    return dict(ratio=float(np.exp(d.mean())), lo=float(np.exp(np.quantile(m, 0.025))), hi=float(np.exp(np.quantile(m, 0.975))), n=int(len(d)),
                wins=int((d < 0).sum()), median=float(np.exp(np.median(d))))


OUT = dict(prefix=PRE, cells={}); ok = True
for p, f in CELLS:
    gm = {r: float(np.exp(L(p, f, r).mean())) for r in RULES}
    bs = min(STANDALONE, key=lambda r: gm[r]); b = boot(L(p, f, 'R3') - L(p, f, bs))
    thr = 1.05 if f == 'none' else 0.95; passed = bool(b['hi'] < thr); ok &= passed
    c = dict(gm=gm, best_standalone=bs, gate=dict(b, threshold=thr, passed=passed), n=b['n'],
             verdict='better' if b['hi'] < 1 else ('worse' if b['lo'] > 1 else 'undecided'))
    c['vs'] = {k: boot(L(p, f, 'R3') - L(p, f, r)) for k, r in (('residual_r', 'residual_r'), ('residual', 'residual'), ('R2', 'R2'), ('fixed', 'R3_fixed4'),
               ('noscreen', 'R3_noscreen'), ('noaudit', 'R3_noaudit'), ('w0', 'R3_w0'), ('standing', 'R3_standing'), ('sa0', 'sa0'), ('sar0', 'sar0'), ('sa4', 'sa4'), ('sar4', 'sar4'))}
    c['w0_gate'] = boot(L(p, f, 'R3_w0') - L(p, f, bs)); c['residual_r_vs_best'] = boot(L(p, f, 'residual_r') - L(p, f, bs))
    S = D(p, f, 'R3'); N = P.N
    c['guards'] = dict(viol=int(sum(D(p, f, r)['viol'].sum() for r in RULES)), backup=float(S['backup'].mean()), upheld=float(S['upheld'].mean()),
                       unsound=float(S['unsound'].mean() / N), rviol=float(S['rviol'].mean()), rms_mrad=float(1e3 * np.sqrt((S['rms']**2).mean())),
                       rms_load_mrad=float(1e3 * np.sqrt((S['rms_load']**2).mean())))
    OUT['cells'][f'{p}/{f}'] = c
OUT['gate_passed'] = bool(ok)
OUT['n_pass'] = int(sum(c['gate']['passed'] for c in OUT['cells'].values()))
OUT['n_better'] = int(sum(c['verdict'] == 'better' for c in OUT['cells'].values())); OUT['n_worse'] = int(sum(c['verdict'] == 'worse' for c in OUT['cells'].values()))
pool = lambda cells, a, b: boot(np.concatenate([L(p, f, a) - L(p, f, b) for p, f in cells]))
FC = [(p, f) for p in PLANTS for f in FAULTED]
OUT['pooled'] = dict(vs_best=boot(np.concatenate([L(p, f, 'R3') - L(p, f, OUT['cells'][f'{p}/{f}']['best_standalone']) for p, f in FC])),
                     vs_best_all10=boot(np.concatenate([L(p, f, 'R3') - L(p, f, OUT['cells'][f'{p}/{f}']['best_standalone']) for p, f in CELLS])),
                     **{k: pool(FC, 'R3', r) for k, r in (('residual_r', 'residual_r'), ('residual', 'residual'), ('R2', 'R2'), ('fixed', 'R3_fixed4'), ('noscreen', 'R3_noscreen'),
                                                          ('noaudit', 'R3_noaudit'), ('w0', 'R3_w0'), ('standing', 'R3_standing'))},
                     **{f'single_{r}': pool(FC, 'R3', r) for r in STANDALONE})
json.dump(OUT, open(RES + ('gate1_summary.json' if PRE == 'locked' else f'gate1_summary_{PRE}.json'), 'w'), indent=1)
f3 = lambda b: '%.2f (%.2f-%.2f)' % (b['ratio'], b['lo'], b['hi'])
for k, c in OUT['cells'].items():
    print('%-12s R3 %.2f best %s %.2f | R3/best %s %s | vs residual_r %s fixed %s noscreen %s noaudit %s w0 %s R2 %s' % (k, c['gm']['R3'] * 1e6, c['best_standalone'], c['gm'][c['best_standalone']] * 1e6,
          f3(c['gate']), 'PASS' if c['gate']['passed'] else 'fail', f3(c['vs']['residual_r']), f3(c['vs']['fixed']), f3(c['vs']['noscreen']), f3(c['vs']['noaudit']), f3(c['vs']['w0']), f3(c['vs']['R2'])))
print('GATE PASSED' if ok else 'GATE FAILED', '| cells passing', OUT['n_pass'], '| better', OUT['n_better'], 'worse', OUT['n_worse'], '| pooled vs best standalone (8 fault cells)', f3(OUT['pooled']['vs_best']),
      '| all 10', f3(OUT['pooled']['vs_best_all10']), '| violations', sum(c['guards']['viol'] for c in OUT['cells'].values()))
print('pooled vs single standalone controllers:', {r: round(OUT['pooled'][f'single_{r}']['ratio'], 2) for r in STANDALONE})
