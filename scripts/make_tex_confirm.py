"""Numbers and tables of the second (confirmatory) study, generated from results/confirm_summary*.json.
Output: gen/numbers_confirm.tex (adds keys c2_* to \\val) and gen/tab_c2_*.tex.
usage: python3 scripts/make_tex_confirm.py [pilot]
"""
import json, sys, os
import numpy as np
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
from sim.confirm import PLANTS, FAULTS, FAULTED, TEACHER_RULES, FLEX, SENS, EV_WINS, EV_HOLD, LOCKED, PRIMARY
from sim.core import SEATS, P

PRE = sys.argv[1] if len(sys.argv) > 1 else ''
RES = _PKG + '/results/'; GEN = _PKG + '/gen/'
S = json.load(open(RES + (f'confirm_summary_{PRE}.json' if PRE else 'confirm_summary.json')))
C = S['cells']; T = S['tuned']; V = {}
SEATN = [r'\Hinf', 'sliding-mode', 'tube MPC', 'adaptive', 'disturbance-observer']
SEATS_ = [r'\Hinf', 'Sliding mode', 'Tube MPC', 'Adaptive', 'Dist. observer']


FN = dict(none='none', seat='seat', vout='seat + velocity, beyond bound', vin='seat + velocity, inside bound', qstep='seat + encoder offset')
PN = dict(servo='Rigid servo', flex='Two-mass drive')


def put(k, v, f='{}'):
    V['c2_' + k] = f.format(v) if not isinstance(v, str) else v


def r3(b):
    return f"{b['ratio']:.2f} ({b['lo']:.2f}--{b['hi']:.2f})"


def pc(x, d=1):
    return f'{100 * x:.{d}f}'


for k, c in C.items():
    p, f = k.split('/'); kk = f'{p}_{f}'
    for tag in ('R1', 'R2', 'FULL'):
        for comp, b in c['vs'][tag].items():
            put(f'{tag}_{kk}_{comp}', r3(b)); put(f'r_{tag}_{kk}_{comp}', b['ratio'], '{:.2f}')
            put(f'pct_{tag}_{kk}_{comp}', abs(100 * (1 - b['ratio'])), '{:.0f}')
            put(f'fold_{tag}_{kk}_{comp}', max(b['ratio'], 1 / b['ratio']), '{:.1f}')
    put(f'n_{kk}', c['n'])
    for r in TEACHER_RULES:
        g = c['guards'][r]; rk = r.replace('@', '').replace('.', '').replace('_', '')
        put(f'gm_{kk}_{rk}', c['gm'][r] * 1e6, '{:.2f}'); put(f'rms_{kk}_{rk}', c['rms_mrad'][r], '{:.2f}')
        if 'rms_in_mrad' in g:
            put(f'rin_{kk}_{rk}', g['rms_in_mrad'], '{:.1f}'); put(f'rout_{kk}_{rk}', g['rms_out_mrad'], '{:.1f}')
    g = c['guards']['weighted_audit_ev']
    put(f'barred_{kk}', pc(g['barred'])); put(f'upheld_{kk}', pc(g['upheld'], 0)); put(f'unsound_{kk}', pc(g['unsound']))
    put(f'upheldR1_{kk}', pc(c['guards']['republic_appeal']['upheld'], 0))
    if 'sens_share' in g:
        put(f'sens_share_{kk}', pc(g['sens_share'], 0))
    put(f'hind_{kk}', SEATN[int(c['hindsight_standalone'][4:])])
    put(f'load_{kk}', c['rms_load_mrad']['weighted_audit_ev'], '{:.1f}')
    if c['student']:
        for tag in ('R1', 'R2'):
            for comp, b in c['student'][tag].items():
                put(f'st_{tag}_{kk}_{comp}', r3(b)); put(f'r_st_{tag}_{kk}_{comp}', b['ratio'], '{:.2f}')
for pool, o in S['pooled'].items():
    for tag in ('R1', 'R2', 'FULL'):
        for comp, b in o[tag].items():
            put(f'pool_{tag}_{pool}_{comp}', r3(b)); put(f'r_pool_{tag}_{pool}_{comp}', b['ratio'], '{:.2f}')
            put(f'pct_pool_{tag}_{pool}_{comp}', abs(100 * (1 - b['ratio'])), '{:.0f}')
for p in PLANTS:
    t = T[p]; r = t['residual']
    put(f'best_{p}', SEATN[t['best_nobc']]); put(f'inc_{p}', SEATN[t['incumbent']])
    put(f'res_alpha_{p}', r['alpha']); put(f'res_thr_{p}', r['thr']); put(f'res_omega_{p}', r['omega'], '{:.0f}')
    put(f'res_policy_{p}', 'priority order' if r['policy'] == 'priority' else 'fixed-weight election'); put(f'res_gate_{p}', 'yes' if r['gate'] else 'no')
    put(f'w_rt_{p}', ', '.join(f'{w:.2f}' for w in t['weights']))
H = S['hyp']
for k in ('servo/seat', 'flex/seat', 'flex/vout'):
    put('C1_' + k.replace('/', '_'), 'held' if H['C1'][k]['pass_'] else 'failed')
put('C2', 'held' if H['C2']['pass_'] else 'failed'); put('C3', H['C3']['verdict'])
for comp, d in H['secondary_counts'].items():
    for v, n in d.items():
        put(f'sec_{comp}_{v}', n)
put('n_viol', S['n_viol_total']); put('n_runs', f"{S['n_episode_runs']:,}".replace(',', '{,}')); put('n_cell', C['servo/seat']['n'])
put('n_rules', len(TEACHER_RULES)); put('n_cells', len(C))
put('n_student', C['servo/seat']['student']['R1']['vote']['n'] if C['servo/seat']['student'] else 0)
put('st_viol', sum(c['student']['viol'] for c in C.values() if c['student']))
put('flex_Jm', f"{FLEX['Jm'][0]*1e3:.1f}--{FLEX['Jm'][1]*1e3:.1f}"); put('flex_Jl', f"{FLEX['Jl'][0]*1e3:.1f}--{FLEX['Jl'][1]*1e3:.1f}")
put('flex_fa', f"{FLEX['fa'][0]:.0f}--{FLEX['fa'][1]:.0f}"); put('flex_zeta', f"{FLEX['zeta'][0]}--{FLEX['zeta'][1]}")
put('flex_tau', FLEX['tau_scale'], '{:.2f}'); put('sens_amp', f"{SENS['amp'][0]}--{SENS['amp'][1]}"); put('sens_dur', f"{SENS['dur'][0]}--{SENS['dur'][1]}")
put('ev_wins', ', '.join(str(w) for w in EV_WINS)); put('ev_hold', EV_HOLD); put('seed0', LOCKED)
# ranges used in the text
fl = [f'flex_{f}' for f in FAULTS]; sv = [f'servo_{f}' for f in FAULTS]
rng = lambda keys, tag, comp: (min(C[k.replace('_', '/')]['vs'][tag][comp]['ratio'] for k in keys), max(C[k.replace('_', '/')]['vs'][tag][comp]['ratio'] for k in keys))
for nm, keys in (('flex', fl), ('servo', sv)):
    for comp in ('standalone', 'residual', 'fixed', 'fixed_hinf', 'R1', 'tol015', 'retuned', 'vote', 'equal_audit'):
        lo, hi = rng(keys, 'R2', comp); put(f'rng_R2_{nm}_{comp}', f'{lo:.2f}--{hi:.2f}')
    lo, hi = rng(keys, 'R1', 'standalone'); put(f'rng_R1_{nm}_standalone', f'{lo:.2f}--{hi:.2f}')
ls = [C[k]['guards'][r]['lviol'] for k in C if k.startswith('flex') for r in TEACHER_RULES]
rs = [C[k]['guards'][r]['rviol'] for k in C if k.startswith('flex') for r in TEACHER_RULES]
put('flex_lviol_max', pc(max(ls))); put('flex_rviol_max', pc(max(rs)))
put('flex_rviol_R2', pc(max(C[k]['guards']['weighted_audit_ev']['rviol'] for k in C if k.startswith('flex')), 2))
put('flex_unsound_R2_seat', pc(C['flex/seat']['guards']['weighted_audit_ev']['unsound'], 2))
put('backup_max_R2', pc(max(C[k]['guards']['weighted_audit_ev']['backup'] for k in C), 3))
put('emax_R2', max(C[k]['guards']['weighted_audit_ev']['emax_mrad'] for k in C), '{:.0f}')

# ---- descriptive contrasts computed here from the per-episode files (not part of the frozen analysis; no hypothesis depends on them)
from sim.confirm import RUNS
_rng = np.random.default_rng(20261124)
PFX = PRE if PRE else 'locked'


def _L(p, f, r):
    return np.log(np.load(RUNS + f'{PFX}_{p}_{f}_teacher_{r}.npz')['ebar'])


def _boot(d):
    n = len(d); mm = d[_rng.integers(0, n, (10000, n))].mean(1)
    return dict(ratio=float(np.exp(d.mean())), lo=float(np.exp(np.quantile(mm, 0.025))), hi=float(np.exp(np.quantile(mm, 0.975))))


for p in PLANTS:
    sa = f"nobc{T[p]['best_nobc']}"
    for fa in FAULTS:
        kk = f'{p}_{fa}'
        for nm, a_, b_ in (('tol015_standalone', 'weighted_audit_ev@tol0.15', sa), ('tol015_residual', 'weighted_audit_ev@tol0.15', 'residual'),
                           ('tol015_R2', 'weighted_audit_ev@tol0.15', 'weighted_audit_ev'), ('tol008_standalone', 'weighted_audit_ev@tol0.08', sa),
                           ('residual_standalone', 'residual', sa), ('full_standalone', 'full', sa), ('full_residual', 'full', 'residual'),
                           ('fixedR2_standalone', f"fixedev{T[p]['incumbent']}", sa), ('g1_R2', 'weighted_audit_ev@g1', 'weighted_audit_ev'),
                           ('g2_R2', 'weighted_audit_ev@g2', 'weighted_audit_ev'), ('rt_standalone', 'weighted_audit_ev_rt', sa)):
            b = _boot(_L(p, fa, a_) - _L(p, fa, b_)); put(f'x_{nm}_{kk}', r3(b)); put(f'xr_{nm}_{kk}', b['ratio'], '{:.2f}')
        g = C[f'{p}/{fa}']['guards']
        put(f'barred015_{kk}', pc(g['weighted_audit_ev@tol0.15']['barred'])); put(f'rviol_solo0_{kk}', pc(g['nobc0']['rviol'], 0))
        put(f'unsound_solo0_{kk}', pc(g['nobc0']['unsound'], 0)); put(f'rviolR2_{kk}', pc(g['weighted_audit_ev']['rviol'], 2))
        put(f'upheldsamp_R1_{kk}', pc(g['republic_appeal']['upheld'], 0)); put(f'upheldsamp_R2_{kk}', pc(g['weighted_audit_ev']['upheld'], 0))
for p in PLANTS:
    put(f'tolcost_{p}', 100 * (1 / C[f'{p}/none']['vs']['R2']['tol015']['ratio'] - 1), '{:.0f}')
gx = [C[k]['vs']['R2'][f'g{g}_standalone']['ratio'] / C[k]['vs']['R2']['standalone']['ratio'] for k in C for g in (1, 2)]
put('g_range', f'{min(gx):.2f}--{max(gx):.2f}')

# ---- additions after the third round of internal review (descriptive; from per-episode files)
pp, pf = PRIMARY
_sa = f"nobc{T[pp]['best_nobc']}"; _fx = f"fixedev{T[pp]['incumbent']}"
for nm, r in (('g1', 'weighted_audit_ev@g1'), ('g2', 'weighted_audit_ev@g2'), ('rt', 'weighted_audit_ev_rt'), ('wv', 'republic')):
    for cn, cr in (('standalone', _sa), ('residual', 'residual'), ('fixed', _fx)):
        b = _boot(_L(pp, pf, r) - _L(pp, pf, cr)); put(f'prim_{nm}_{cn}', r3(b)); put(f'primr_{nm}_{cn}', b['ratio'], '{:.2f}')
for cn, cr in (('standalone', _sa), ('residual', 'residual'), ('fixed', _fx), ('wv', 'republic')):
    d = _L(pp, pf, 'weighted_audit_ev') - _L(pp, pf, cr)
    put(f'prim_win_{cn}', int((d < 0).sum())); put(f'prim_med_{cn}', float(np.exp(np.median(d))), '{:.2f}')
    lo, hi = int(0.1 * len(d)), int(0.9 * len(d)); put(f'prim_trim_{cn}', float(np.exp(np.sort(d)[lo:hi].mean())), '{:.2f}')
if not PRE:
    for p in PLANTS:
        for fa in FAULTS:
            st = []
            for s in range(3):
                a_ = np.log(np.load(RUNS + f'locked_{p}_{fa}_student{s}_weighted_audit_ev.npz')['ebar']); b_ = np.log(np.load(RUNS + f'locked_{p}_{fa}_student{s}_fixedev0.npz')['ebar'])
                st.append(float(np.exp((a_ - b_).mean())))
            put(f'st_banks_{p}_{fa}', ', '.join(f'{v:.2f}' for v in st))
    # first study, like-for-like cell (full envelope with seat faults, exact-teacher bank, 150 locked episodes)
    Z = json.load(open(RES + 'sens_backcalc.json'))
    d = np.log(np.load(RES + 'runs/test_envelope_faults_s0_teacher_republic_appeal.npz')['ebar']) - np.array(Z['nobc_envelope_faults_solo0'])
    put('first_like', r3(_boot(d))); put('first_like_n', len(d))
    # pilot table (development seeds, run before the freeze)
    SP = json.load(open(RES + 'confirm_summary_pilot.json'))
    with open(GEN + 'tab_c2_pilot.tex', 'w') as f:
        f.write('\\begin{table}[p]\\centering\\scriptsize\\setlength{\\tabcolsep}{4pt}\n')
        f.write("\\caption{Second study: the development pilot that was run before the freeze (development seeds, "
                f"{SP['cells']['servo/seat']['n']} episodes per cell, original controllers). Error ratio (95\\% interval) of the weighted audit with evidence test (R2) "
                "to each comparator. These results were known when the plan, its primary cell and its hypotheses were fixed. The primary cell is marked $\\ast$.}\n")
        f.write('\\label{tab:c2pilot}\n\\begin{tabular}{llccc}\\toprule\nPlant & Faults & standalone & residual sup. & fixed incumbent \\\\\\midrule\n')
        for p in PLANTS:
            for fa in FAULTS:
                c = SP['cells'][f'{p}/{fa}']['vs']['R2']
                f.write((PN[p] if fa == 'none' else '') + ' & ' + FN[fa] + ('$^\\ast$' if (p, fa) == tuple(PRIMARY) else '') + ' & ' + ' & '.join(r3(c[k]) for k in ('standalone', 'residual', 'fixed')) + ' \\\\\n')
            f.write('\\addlinespace[3pt]\n')
        f.write('\\bottomrule\\end{tabular}\\end{table}\n')
    put('pilot_n', SP['cells']['servo/seat']['n'])
    for k in ('standalone', 'residual', 'fixed'):
        put(f'pilot_prim_{k}', r3(SP['cells'][f'{pp}/{pf}']['vs']['R2'][k]))

# ---- post hoc sensitivity: truly standalone controllers (scripts/sens_selffed.py)
if not PRE and os.path.exists(RUNS + 'locked_flex_qstep_teacher_self4.npz'):
    R2n = 'weighted_audit_ev'; nb = nw = 0; rows = {}
    for p in PLANTS:
        for fa in FAULTS:
            kk = f'{p}_{fa}'
            gm = [float(np.exp(_L(p, fa, f'self{s}').mean())) for s in range(5)]
            bs = int(np.argmin(gm)); b = _boot(_L(p, fa, R2n) - _L(p, fa, f'self{bs}'))
            put(f'self_best_{kk}', r3(b)); put(f'selfr_best_{kk}', b['ratio'], '{:.2f}'); put(f'self_bestseat_{kk}', SEATN[bs])
            nb += b['hi'] < 1; nw += b['lo'] > 1
            for s in range(5):
                put(f'self_gm_{kk}_{s}', gm[s] * 1e6, '{:.2f}')
            rows[(p, fa)] = (gm, bs, b)
        for s in (0, 1, 4):
            b = _boot(np.concatenate([_L(p, fa, R2n) - _L(p, fa, f'self{s}') for fa in FAULTED])); put(f'self_pool_{p}_{s}', r3(b)); put(f'selfr_pool_{p}_{s}', b['ratio'], '{:.2f}')
            b = _boot(np.concatenate([_L(p, fa, 'residual') - _L(p, fa, f'self{s}') for fa in FAULTED])); put(f'self_poolres_{p}_{s}', r3(b))
    pall = []
    for s in range(5):
        b = _boot(np.concatenate([_L(p, fa, R2n) - _L(p, fa, f'self{s}') for p in PLANTS for fa in FAULTED])); put(f'self_pool_all_{s}', r3(b)); put(f'selfr_pool_all_{s}', b['ratio'], '{:.2f}')
        pall.append(b['ratio'])
    put('self_pool_all_range', f'{min(pall):.2f}--{max(pall):.2f}')
    pf_ = [_boot(np.concatenate([_L('flex', fa, R2n) - _L('flex', fa, f'self{s}') for fa in FAULTED]))['ratio'] for s in range(5)]
    ps_ = [_boot(np.concatenate([_L('servo', fa, R2n) - _L('servo', fa, f'self{s}') for fa in FAULTED]))['ratio'] for s in range(5)]
    put('self_pool_flex_range', f'{min(pf_):.2f}--{max(pf_):.2f}'); put('self_pool_servo_all', ', '.join(f'{v:.2f}' for v in ps_)); put('self_pool_flex_all', ', '.join(f'{v:.2f}' for v in pf_))
    wr = [C[k]['vs']['R2']['fixed']['ratio'] for k in ('servo/vout', 'servo/vin', 'flex/vin')]
    put('fixed_better_range', f'{100 * (min(wr) - 1):.0f}--{100 * (max(wr) - 1):.0f}')
    put('w_hinf_pct', 100 * json.load(open(RES + 'gov_seed0.json'))['weights'][0] / 5, '{:.0f}')
    put('self_n_R2better', int(nb)); put('self_n_R2worse', int(nw)); put('self_n_tie', 10 - int(nb) - int(nw))
    for kk, (p, fa) in (('servo_seat', ('servo', 'seat')), ('flex_seat', ('flex', 'seat'))):
        for s in (0, 1, 4):
            b = _boot(_L(p, fa, 'republic_appeal') - _L(p, fa, f'self{s}')); put(f'self_R1_{kk}_{s}', r3(b)); put(f'selfr_R1_{kk}_{s}', b['ratio'], '{:.2f}')
            put(f'selfpct_R1_{kk}_{s}', abs(100 * (1 - b['ratio'])), '{:.0f}')
    put('self_viol', int(sum(np.load(RUNS + f'locked_{p}_{fa}_teacher_self{s}.npz')['viol'].sum() for p in PLANTS for fa in FAULTS for s in range(5))))
    b = _boot(_L('servo', 'seat', 'self4') - _L('servo', 'seat', 'nobc4')); put('self_dob_gain_servo', b['ratio'], '{:.2f}')
    b = _boot(_L('flex', 'seat', 'self4') - _L('flex', 'seat', 'nobc4')); put('self_dob_gain_flex', b['ratio'], '{:.2f}')
    ld = [float(1e3 * np.sqrt((np.load(RUNS + f'locked_flex_{fa}_teacher_{r}.npz')['rms_load']**2).mean())) for fa in FAULTS for r in (R2n, 'residual', f"nobc{T['flex']['best_nobc']}", 'self4')]
    put('load_min', min(ld), '{:.0f}'); put('load_max', max(ld), '{:.0f}')
    with open(GEN + 'tab_c2_selffed.tex', 'w') as f:
        f.write('\\begin{table}[p]\\centering\\scriptsize\\setlength{\\tabcolsep}{4pt}\n')
        f.write("\\caption{Second study, post hoc sensitivity analysis: each original controller as a truly standalone controller (no back-calculation; memory driven by its own "
                "command, so that an output fault acts as an unknown disturbance), on the same 400 locked episodes per cell. Geometric-mean normalised squared tracking error "
                "($\\times10^{-6}$); the lowest standalone value in each row is in bold. Last column: error of the weighted audit with evidence test (R2) relative to that "
                "best standalone controller, chosen in hindsight for the cell (95\\% interval).}\n")
        f.write('\\label{tab:c2selffed}\n\\begin{tabular}{llrrrrrrc}\\toprule\nPlant & Faults & \\Hinf & Sliding & Tube & Adaptive & Dist. & R2 & R2 / best standalone \\\\\n & & & mode & MPC & & observer & & \\\\\\midrule\n')
        for p in PLANTS:
            for fa in FAULTS:
                gm, bs, b = rows[(p, fa)]
                f.write((PN[p] if fa == 'none' else '') + ' & ' + FN[fa] + ' & ' + ' & '.join(('\\textbf{%.2f}' if s == bs else '%.2f') % (gm[s] * 1e6) for s in range(5))
                        + f" & {C[p + '/' + fa]['gm'][R2n] * 1e6:.2f} & {r3(b)} \\\\\n")
            f.write('\\addlinespace[3pt]\n')
        f.write('\\bottomrule\\end{tabular}\\end{table}\n')

with open(GEN + 'numbers_confirm.tex', 'w') as f:
    f.write('\\makeatletter\n')
    for k, v in V.items():
        f.write('\\expandafter\\def\\csname val@%s\\endcsname{%s}\n' % (k, v))
    f.write('\\makeatother\n')
json.dump(V, open(GEN + 'numbers_confirm.json', 'w'), indent=0)

# ---------------------------------------------------------------- tables (Supplementary Information)
LAB = {'republic_appeal': 'Weighted audit (R1, frozen)', 'weighted_audit_ev': 'Weighted audit + evidence test (R2)',
       'residual': 'Residual supervisor', 'vote': 'Equal vote', 'republic': 'Fixed-weight vote', 'appeal': 'Equal vote + appeal',
       'equal_audit_ev': 'Equal vote + appeal + evidence test', 'switch_matched': 'Audited rotation', 'lookahead_all': 'All-candidate audit',
       'solo0': r'\Hinf{} standalone, with back-calculation', 'weighted_audit_ev_rt': 'R2, retuned weights',
       'weighted_audit_ev@tol0.15': 'R2, tolerance 0.15 rad/s', 'weighted_audit_ev@tol0.08': 'R2, tolerance 0.08 rad/s',
       'republic_appeal@g1': 'R1, components of replicate 1', 'republic_appeal@g2': 'R1, components of replicate 2',
       'weighted_audit_ev@g1': 'R2, components of replicate 1', 'weighted_audit_ev@g2': 'R2, components of replicate 2',
       'full': 'Disqualification + R2 (exploratory)', 'full_noaudit': 'Disqualification + fixed-weight vote (exploratory)'}
for s in range(5):
    LAB[f'nobc{s}'] = f'{SEATS_[s]} standalone, no back-calculation'
    LAB[f'fixedaudit{s}'] = f'Fixed incumbent {SEATS_[s]} + audit'
    LAB[f'fixedev{s}'] = f'Fixed incumbent {SEATS_[s]} + audit + evidence test'
ORDER = (['weighted_audit_ev', 'republic_appeal'] + [f'nobc{s}' for s in range(5)] + ['solo0', 'residual'] + [f'fixedev{s}' for s in range(5)]
         + ['fixedaudit0', 'vote', 'republic', 'appeal', 'equal_audit_ev', 'switch_matched', 'lookahead_all',
            'weighted_audit_ev_rt', 'weighted_audit_ev@tol0.15', 'weighted_audit_ev@tol0.08', 'weighted_audit_ev@g1', 'weighted_audit_ev@g2',
            'full', 'full_noaudit'])
assert set(ORDER) == set(TEACHER_RULES), set(TEACHER_RULES) ^ set(ORDER)
for p in PLANTS:
    with open(GEN + f'tab_c2_rules_{p}.tex', 'w') as f:
        f.write('\\begin{table}[p]\\centering\\scriptsize\\setlength{\\tabcolsep}{3.5pt}\n')
        f.write(f"\\caption{{Second study, {PN[p].lower()}: geometric-mean normalised squared tracking error ($\\times10^{{-6}}$) of every rule in every cell, "
                f"original controllers, {C[p + '/seat']['n']} locked episodes per cell. The lowest value in each column is in bold. "
                "The pre-specified comparators of this plant are marked $\\dagger$.}\n")
        f.write(f'\\label{{tab:c2rules{p}}}\n\\begin{{tabular}}{{lrrrrr}}\\toprule\nRule & No faults & Seat & + velocity, & + velocity, & + encoder \\\\\n & & & beyond bound & inside bound & offset \\\\\\midrule\n')
        best = {fa: min(C[f'{p}/{fa}']['gm'][r] for r in TEACHER_RULES) for fa in FAULTS}
        marks = {f"nobc{T[p]['best_nobc']}", 'residual', f"fixedev{T[p]['incumbent']}"}
        for r in ORDER:
            cells = []
            for fa in FAULTS:
                v = C[f'{p}/{fa}']['gm'][r]; s = f'{v * 1e6:.2f}'
                cells.append('\\textbf{' + s + '}' if v == best[fa] else s)
            f.write(LAB[r] + ('$^\\dagger$' if r in marks else '') + ' & ' + ' & '.join(cells) + ' \\\\\n')
            if r in ('republic_appeal', 'residual', 'fixedaudit0', 'lookahead_all', 'weighted_audit_ev@g2'):
                f.write('\\addlinespace[2pt]\n')
        f.write('\\bottomrule\\end{tabular}\\end{table}\n')
with open(GEN + 'tab_c2_contrasts.tex', 'w') as f:
    f.write('\\begin{table}[p]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n')
    f.write("\\caption{Second study: error ratio (95\\% interval) of the weighted audit to each pre-specified comparator in every cell, original controllers. "
            "R1, frozen first-study rule; R2, the same rule with the evidence test. Values below 1 favour the rule. The primary cell is marked $\\ast$. Each interval uses its own bootstrap draw, so identical contrasts can differ in the last digit.}\n")
    f.write('\\label{tab:c2contrasts}\n\\begin{tabular}{llcccccc}\\toprule\n & & \\multicolumn{3}{c}{R1 relative to} & \\multicolumn{3}{c}{R2 relative to} \\\\\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n')
    f.write('Plant & Faults & standalone & residual sup. & fixed incumbent & standalone & residual sup. & fixed incumbent \\\\\\midrule\n')
    for p in PLANTS:
        for fa in FAULTS:
            c = C[f'{p}/{fa}']['vs']
            f.write((PN[p] if fa == 'none' else '') + ' & ' + FN[fa] + ('$^\\ast$' if (p, fa) == tuple(PRIMARY) else '') + ' & '
                    + ' & '.join(r3(c[t][comp]) for t in ('R1', 'R2') for comp in ('standalone', 'residual', 'fixed')) + ' \\\\\n')
        f.write('\\addlinespace[3pt]\n')
    f.write('\\bottomrule\\end{tabular}\\end{table}\n')
with open(GEN + 'tab_c2_guards.tex', 'w') as f:
    f.write('\\begin{table}[p]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n')
    f.write("\\caption{Second study: guards and diagnostics of the weighted audit with evidence test (R2), original controllers. Limit violations are counted over all "
            "samples of the cell; the other columns are shares of samples in per cent. `Outside set': the true state or lumped load lay outside the information set. "
            "`Load bound' and `rate bound': the lumped load or its change per sample exceeded the declared bound. RMS errors in mrad.}\n")
    f.write('\\label{tab:c2guards}\n\\begin{tabular}{llrrrrrrrrrr}\\toprule\nPlant & Faults & Limit & Backup & Outside & Load & Rate & Appeals & Appeals & RMS & RMS in & RMS \\\\\n'
            ' & & viol. & & set & bound & bound & upheld & barred & & sensor fault & outside \\\\\\midrule\n')
    for p in PLANTS:
        for fa in FAULTS:
            k = f'{p}/{fa}'; g = C[k]['guards']['weighted_audit_ev']
            f.write((PN[p] if fa == 'none' else '') + ' & ' + FN[fa] + f" & {g['viol']} & {pc(g['backup'], 3)} & {pc(g['unsound'])} & {pc(g['lviol'], 2)} & {pc(g['rviol'], 2)} & "
                    f"{pc(g['upheld'], 0)} & {pc(g['barred'])} & {C[k]['rms_mrad']['weighted_audit_ev']:.2f} & " + (f"{g['rms_in_mrad']:.2f} & {g['rms_out_mrad']:.2f}" if 'rms_in_mrad' in g else '-- & --') + ' \\\\\n')
        f.write('\\addlinespace[3pt]\n')
    f.write('\\bottomrule\\end{tabular}\\end{table}\n')
with open(GEN + 'tab_c2_students.tex', 'w') as f:
    f.write('\\begin{table}[p]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n')
    n_st = C['servo/seat']['student']['R1']['vote']['n'] if C['servo/seat']['student'] else 0
    f.write(f"\\caption{{Second study, learned seats: error ratios (95\\% interval) with the three replicate student banks ({n_st} locked episodes per cell, "
            "per-episode mean over replicates). Each bank uses its own frozen weights and challenger predictor. The fixed incumbent is the \\Hinf{} student.}\n")
    f.write('\\label{tab:c2students}\n\\begin{tabular}{llcccc}\\toprule\nPlant & Faults & R2 / R1 & R2 / equal vote & R2 / fixed incumbent & R1 / fixed incumbent \\\\\\midrule\n')
    for p in PLANTS:
        for fa in FAULTS:
            st = C[f'{p}/{fa}']['student']
            if st:
                f.write((PN[p] if fa == 'none' else '') + ' & ' + FN[fa] + ' & ' + ' & '.join([r3(st['R2']['R1']), r3(st['R2']['vote']), r3(st['R2']['fixed_hinf']), r3(st['R1']['fixed_hinf'])]) + ' \\\\\n')
        f.write('\\addlinespace[3pt]\n')
    f.write('\\bottomrule\\end{tabular}\\end{table}\n')
print('confirm keys:', len(V))
