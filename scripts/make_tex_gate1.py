"""Numbers of the gate-1 study for the text: gen/numbers_gate1.tex (keys g1_*)."""
import json
import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = _PKG + '/results/'; GEN = _PKG + '/gen/'
S = json.load(open(RES + 'gate1_summary.json')); C = S['cells']; PO = S['pooled']
K = json.load(open(RES + 'gate1_kappa.json'))['kappa']; BD = json.load(open(RES + 'gate1_boundary_dev.json')); BL = json.load(open(RES + 'gate1_boundary_locked.json'))
T = json.load(open(RES + 'gate1_tuned.json')); V = {}
r3 = lambda b: f"{b['ratio']:.2f} ({b['lo']:.2f}--{b['hi']:.2f})"
def put(k, v): V['g1_' + k] = str(v)
for k, c in C.items():
    kk = k.replace('/', '_'); g = c['gate']
    put(f'gate_{kk}', r3(g)); put(f'r_{kk}', f"{g['ratio']:.2f}"); put(f'pct_{kk}', f"{abs(100 * (1 - g['ratio'])):.0f}")
    for comp, b in c['vs'].items():
        put(f'{comp}_{kk}', r3(b)); put(f'r_{comp}_{kk}', f"{b['ratio']:.2f}")
    put(f'rms_{kk}', f"{c['guards']['rms_mrad']:.2f}")
for k, b in PO.items():
    put(f'pool_{k}', r3(b)); put(f'r_pool_{k}', f"{b['ratio']:.2f}"); put(f'pct_pool_{k}', f"{abs(100 * (1 - b['ratio'])):.0f}")
sing = [PO[k]['ratio'] for k in PO if k.startswith('single_')]
put('single_range', f'{min(sing):.2f}--{max(sing):.2f}')
put('n_pass', S['n_pass']); put('n_better', S['n_better']); put('n_worse', S['n_worse']); put('n_tie', 10 - S['n_better'] - S['n_worse'])
put('kappa', f'{K:.2f}'); put('agree_lo', f"{BL['agree_below_quarter']:.2f}"); put('agree_hi', f"{BL['agree_above_one']:.2f}")
put('agree_lo_dev', f"{BD['agree_below_quarter']:.2f}"); put('agree_hi_dev', f"{BD['agree_above_one']:.2f}"); put('n_appeals', f"{BL['n']:,}".replace(',', '{,}'))
put('viol', sum(c['guards']['viol'] for c in C.values())); put('n_cell', C['servo/seat']['n'])
fl = [C[f'flex/{f}']['gate']['ratio'] for f in ('seat', 'vout', 'vin')]; sv = [C[f'servo/{f}']['gate']['ratio'] for f in ('seat', 'vout', 'vin')]
put('flex_gain', f'{100 * (1 - max(fl)):.0f}--{100 * (1 - min(fl)):.0f}'); put('servo_gain', f'{100 * (1 - max(sv)):.0f}--{100 * (1 - min(sv)):.0f}')
rr = [c['vs']['residual_r']['ratio'] for c in C.values()]; put('resr_n_better', sum(c['vs']['residual_r']['hi'] < 1 for c in C.values()))
with open(GEN + 'numbers_gate1.tex', 'w') as f:
    f.write('\\makeatletter\n')
    for k, v in V.items():
        f.write('\\expandafter\\def\\csname val@%s\\endcsname{%s}\n' % (k, v))
    f.write('\\makeatother\n')
json.dump(V, open(GEN + 'numbers_gate1.json', 'w'), indent=0)
print(len(V), 'keys', {k: V[k] for k in ['g1_single_range', 'g1_flex_gain', 'g1_servo_gain', 'g1_resr_n_better', 'g1_n_appeals', 'g1_pool_standing', 'g1_pct_pool_noscreen', 'g1_pct_pool_noaudit', 'g1_pct_pool_R2', 'g1_pct_pool_fixed', 'g1_pct_pool_residual_r']})
