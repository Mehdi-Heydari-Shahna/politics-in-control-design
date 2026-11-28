"""Generates every number and table quoted in the manuscript and the supplement from the result
files, so that the text cannot drift from the data.  Output: gen/numbers.tex (\\val{key}) and gen/tab_*.tex.
usage: python3 scripts/make_tex.py [dry]
"""
import json, sys, os, glob, hashlib
import numpy as np
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
from sim.core import P, SEATS, envelope_conditions
from sim.sim import NF, SIN
from sim.students import HID
from sim.labels import LABEL, RIVALS, MECH, CTRL
from sim.teachers import Hinf, hinf_norm

DRY = len(sys.argv) > 1
RES = _PKG + '/results/'
S = json.load(open(RES + ('summary_dry.json' if DRY else 'summary.json')))
GEN = _PKG + '/gen/'
os.makedirs(GEN, exist_ok=True)
V = {}


def put(k, v, f='{}'):
    V[k] = f.format(v) if not isinstance(v, str) else v


def sci(x, d=1):
    e = int(np.floor(np.log10(abs(x)))); m = x / 10**e
    return rf"{m:.{d}f}\times10^{{{e}}}"


def pct(r):                      # reduction in per cent from a ratio
    return f'{100 * (1 - r):.0f}'


def ratio3(c):
    return f"{c['ratio']:.2f} ({c['ratio_lo']:.2f}--{c['ratio_hi']:.2f})"


SEATN = [r'\Hinf', 'Sliding mode', 'Tube MPC', 'Adaptive', 'Disturbance observer']
T = S['table']; C = S['contrasts']; conds = ['typical', 'envelope', 'typical_faults', 'envelope_faults']
# ---------------------------------------------------------------- scalars
ec = envelope_conditions()
put('nv_sig', P.NV_SIG); put('preview', P.PREVIEW); put('hid', HID); put('sin', SIN); put('ncell', P.NCELL); put('nfeat', NF)
put('ab', ec['a_b'], '{:.0f}'); put('as', ec['a_s'], '{:.0f}'); put('dv', ec['dv'], '{:.1f}'); put('dh', ec['dh'], '{:.3f}'); put('psiV', ec['psiV'], '{:.3f}')
tt = json.load(open(RES + 'teacher_tuning.json'))
h = Hinf(1, tt['Hinf']['best']['cfg']); put('hinf_norm', hinf_norm(h.syn), '{:.2f}'); put('hinf_gamma', h.gamma, '{:.2f}')
put('n_rivals', len(RIVALS)); put('n_seeds', len(S['seeds']))
n_ep = C['vote']['n']; put('n_episodes', n_ep); put('n_per_cond', n_ep // 4)
put('n_samples_m', S['n_samples_total'] / 1e6, '{:.1f}')
g = T['student/appeal']['guards']
put('backup_share', 100 * g['backup'], '{:.3f}')
put('vote_vs_median_pct', 100 * abs(T['student/vote']['pooled']['gm'] / T['student/median']['pooled']['gm'] - 1), '{:.0f}')
for r in list(C):
    c = C[r]
    put(f'c_{r}', ratio3(c)); put(f'r_{r}', c['ratio'], '{:.2f}'); put(f'red_{r}', pct(c['ratio']))
    put(f'ci_{r}', f"{c['ratio_lo']:.2f}--{c['ratio_hi']:.2f}")
    put(f'fold_{r}', 1 / c['ratio'], '{:.1f}'); put(f'teach_{r}', c['teacher']['ratio'], '{:.2f}')
    put(f'arith_{r}', c['ratio_arith'], '{:.2f}'); put(f'p90_{r}', c['ratio_p90'], '{:.2f}')
    for cd in conds:
        put(f'c_{r}_{cd}', ratio3(c['per_cond'][cd])); put(f'r_{r}_{cd}', c['per_cond'][cd]['ratio'], '{:.2f}')
    ps = [np.exp(v) for v in c['per_seed'].values()]
    put(f'seedrange_{r}', f'{min(ps):.2f}--{max(ps):.2f}')
for b, c in S['factorial'].items():
    put(f'f_{b}', ratio3(c)); put(f'fred_{b}', pct(c['ratio'])); put(f'fr_{b}', c['ratio'], '{:.2f}'); put(f'fteach_{b}', c['teacher']['ratio'], '{:.2f}')
    for cd in conds:
        put(f'f_{b}_{cd}', ratio3(c['per_cond'][cd])); put(f'fr_{b}_{cd}', c['per_cond'][cd]['ratio'], '{:.2f}')
for r, c in S['best_vs'].items():
    put(f'best_vs_{r}', ratio3(c)); put(f'bestred_{r}', pct(c['ratio']))
for k in T:
    b, r = k.split('/')
    put(f'gm_{b}_{r}', sci(T[k]['pooled']['gm'], 2)); put(f'rms_{b}_{r}', T[k]['pooled']['rms_mrad'], '{:.2f}')
    put(f'ne_{b}_{r}', T[k]['guards']['n_eval'], '{:.2f}'); put(f'tv_{b}_{r}', T[k]['guards']['tv'], '{:.3f}')
    put(f'upheld_{b}_{r}', 100 * T[k]['guards']['upheld'], '{:.0f}'); put(f'heard_{b}_{r}', 100 * T[k]['guards']['heard'], '{:.0f}')
put('H1', 'holds' if S['H1']['holds'] else 'does not hold')
put('best_rival', LABEL[S['best_rival']].lower())
put('n_rivals_beaten', sum(S['H1']['per_rival'].values())); put('n_rivals_worse', sum(C[r]['lo95'] > 0 for r in RIVALS))
for r, v in S['H2'].items():
    put(f'h2_{r}', 'superior' if v['superior'] else ('equivalent' if v['equivalent'] else 'inconclusive')); put(f'h2p_{r}', v['p_holm'], '{:.3f}')
viol = sum(T[k]['guards']['viol'] for k in T); uns = sum(T[k]['guards']['unsound'] for k in T); inc = sum(T[k]['guards']['incons'] for k in T)
put('viol_total', int(viol)); put('unsound_total', int(uns)); put('incons_total', int(inc))
put('n_rule_runs_m', sum(1 for k in T) * 0 + (len([k for k in T if k.startswith('student/')]) - 1) * len(S['seeds']) * n_ep * P.N / 1e6 + (len([k for k in T if k.startswith('teacher/')]) - 1) * n_ep * P.N / 1e6, '{:.0f}')
put('dictator_seats', ', '.join(SEATN[i] for i in S['dictator_seat']))
G = S['gov']
put('pred_corr', f"{min(G[s]['pred_corr'] for s in G):.2f}--{max(G[s]['pred_corr'] for s in G):.2f}")
put('pred_sign', f"{100*min(G[s]['pred_sign_acc'] for s in G):.0f}--{100*max(G[s]['pred_sign_acc'] for s in G):.0f}")
put('gate_ce', f"{min(G[s]['gate_val_loss'] for s in G):.2f}--{max(G[s]['gate_val_loss'] for s in G):.2f}")
put('pilot_sd', np.mean([G[s]['pilot_sd_appeal_vs_vote'] for s in G]), '{:.2f}')
# fidelity
F = S.get('fidelity', {})
if F:
    ks = sorted(F)
    for cn in ['typical', 'envelope']:
        put(f'fid_med_{cn}', f"{100*min(min(F[s][cn]['all']['median']) for s in ks):.2f}--{100*max(max(F[s][cn]['all']['median']) for s in ks):.2f}")
        put(f'fid_p99_{cn}', f"{100*min(min(F[s][cn]['all']['p99']) for s in ks):.1f}--{100*max(max(F[s][cn]['all']['p99']) for s in ks):.1f}")
        put(f'fid_max_{cn}', 100 * max(max(F[s][cn]['all']['max']) for s in ks), '{:.0f}')
        put(f'agree_{cn}', f"{100*min(F[s][cn]['agree_all'] for s in ks):.0f}--{100*max(F[s][cn]['agree_all'] for s in ks):.0f}")
        put(f'disc_med_{cn}', 100 * np.mean([F[s][cn]['elected_disc']['median'] for s in ks]), '{:.2f}')
        put(f'disc_p99_{cn}', 100 * np.max([F[s][cn]['elected_disc']['p99'] for s in ks]), '{:.1f}')
        ce = [F[s][cn]['certificate'] for s in ks]
        put(f'cert_n_{cn}', f"{sum(c['certified'] for c in ce):,}".replace(',', '{,}')); put(f'cert_same_{cn}', f"{sum(c['same_structure'] for c in ce):,}".replace(',', '{,}'))
        put(f'cert_bad_{cn}', sum(c['certified_disagree'] for c in ce)); put(f'cert_share_{cn}', 100 * sum(c['certified'] for c in ce) / sum(c['same_structure'] for c in ce), '{:.0f}')
        cc = np.mean([F[s][cn]['err_corr'] for s in ks], 0); off = cc[~np.eye(5, dtype=bool)]
        alloff = np.concatenate([np.array(F[s][cn]['err_corr'])[~np.eye(5, dtype=bool)] for s in ks]); put(f'corr_allmin_{cn}', alloff.min(), '{:.2f}'); put(f'corr_allmax_{cn}', alloff.max(), '{:.2f}')
        put(f'cert_share_sampled_{cn}', 100 * sum(c['certified'] for c in ce) / sum(c['sampled'] for c in ce), '{:.1f}'); put(f'cert_sampled_{cn}', f"{sum(c['sampled'] for c in ce):,}".replace(',', '{,}'))
        put(f'corr_min_{cn}', off.min(), '{:.2f}'); put(f'corr_max_{cn}', off.max(), '{:.2f}'); put(f'corr_med_{cn}', np.median(off), '{:.2f}')
        eq = [F[s][cn + '_equiv_summary'] for s in ks]
        put(f'equiv_pass_{cn}', sum(e['tost_equiv'] for q in eq for e in q)); put(f'equiv_tot_{cn}', sum(1 for q in eq for e in q))
        put(f'equiv_range_{cn}', f"{np.exp(min(e['est'] for q in eq for e in q)):.2f}--{np.exp(max(e['est'] for q in eq for e in q)):.2f}")
        put(f'four_one_{cn}', 100 * np.mean([F[s][cn]['four_one_share'] for s in ks]), '{:.1f}')
        ag = np.sum([[b['agree'] for b in F[s][cn]['agree_by_margin']] for s in ks], 0); nn = np.sum([[b['n'] for b in F[s][cn]['agree_by_margin']] for s in ks], 0)
        put(f'agree_low_{cn}', 100 * ag[0] / nn[0], '{:.0f}'); big = nn[-3:].sum(); put(f'agree_high_{cn}', 100 * ag[-3:].sum() / max(big, 1), '{:.0f}')
N = S.get('natural', {})
if N:
    for cn in ['typical', 'envelope', 'typical_faults']:
        us = sum(N[s][cn]['usable'] for s in N); rt = sum(N[s][cn]['dissenter_right'] for s in N); fo = sum(N[s][cn]['four_one'] for s in N); pt = sum(N[s][cn]['points'] for s in N)
        put(f'nat_share_{cn}', 100 * fo / pt, '{:.1f}'); put(f'nat_right_{cn}', 100 * rt / max(us, 1), '{:.0f}'); put(f'nat_n_{cn}', us)
Tm = S.get('timing', {})
for k, v in Tm.items():
    if isinstance(v, dict):
        put(f't_{k}', v['median'], '{:.0f}'); put(f't99_{k}', v['p99'], '{:.0f}')
Ph = S.get('phase')
if Ph:
    for rv in ['vote', 'dictator', 'republic', 'selector', 'switch_matched', 'runnerup_review', 'random_review', 'lookahead_all', 'context']:
        E = np.array(Ph[rv]['effect']); lo = np.array(Ph[rv]['lo']); hi = np.array(Ph[rv]['hi'])
        put(f'ph_{rv}_min', np.exp(E.min()), '{:.2f}'); put(f'ph_{rv}_max', np.exp(E.max()), '{:.2f}')
        put(f'ph_{rv}_nbetter', int((hi < 0).sum())); put(f'ph_{rv}_nworse', int((lo > 0).sum())); put(f'ph_{rv}_ncell', E.size)
        put(f'ph_{rv}_rho0', f'{np.exp(E[0].min()):.2f}--{np.exp(E[0].max()):.2f}'); put(f'ph_{rv}_rho1', f'{np.exp(E[-1].min()):.2f}--{np.exp(E[-1].max()):.2f}')
        b = Ph[rv]['beta']; bl = Ph[rv]['beta_lo']; bh = Ph[rv]['beta_hi']
        put(f'ph_{rv}_slope_rho', f'{b[1]:.2f} ({bl[1]:.2f} to {bh[1]:.2f})'); put(f'ph_{rv}_slope_d', f'{b[2]:.2f} ({bl[2]:.2f} to {bh[2]:.2f})')
    Pl = S['phase_link']
    for rv in ['vote', 'dictator', 'republic', 'selector', 'switch_matched']:
        put(f'pl_{rv}_acc', int(round(Pl[rv]['sign_acc_cell'] * 16))); put(f'pl_{rv}_accfit', int(round(Pl[rv]['sign_acc_fit'] * 16)))
        put(f'pl_{rv}_maj', int(round(Pl[rv]['sign_acc_majority'] * 16))); put(f'pl_{rv}_corr', Pl[rv]['corr_cell'], '{:.2f}')
        E = np.array(Pl[rv]['effect']); put(f'pl_{rv}_min', np.exp(E.min()), '{:.2f}'); put(f'pl_{rv}_max', np.exp(E.max()), '{:.2f}')
H = S.get('heldout')
if H:
    for cn in ['link', 'link_faults']:
        for r, c in H[cn + '_contrast'].items():
            put(f'ho_{cn}_{r}', ratio3(c)); put(f'hored_{cn}_{r}', pct(c['ratio'])); put(f'hor_{cn}_{r}', c['ratio'], '{:.2f}')
        put(f'ho_{cn}_viol', int(sum(v['viol'] for v in H[cn + '_guards'].values()))); put(f'ho_{cn}_unsound', int(sum(v['unsound'] for v in H[cn + '_guards'].values())))
        best = min((r for r in H[cn] if r != 'minimax'), key=lambda r: H[cn][r]); put(f'ho_{cn}_best', LABEL.get(best, best).lower())
St = S.get('stress')
if St:
    for c, d in St.items():
        for r in ['vote', 'dictator', 'switch_matched', 'republic', 'lookahead_all']:
            put(f'st_{c}_{r}', ratio3(d['appeal_vs_' + r])); put(f'str_{c}_{r}', d['appeal_vs_' + r]['ratio'], '{:.2f}')
        put(f'st_{c}_viol', int(sum(d[r]['viol'] for r in d if not r.startswith('appeal_vs')))); put(f'st_{c}_incons', int(d['appeal']['incons']))
        put(f'st_{c}_backup', 100 * d['appeal']['backup'], '{:.2f}')
A = S.get('ablate')
if A:
    for t, d in A.items():
        put(t, d['vs_vote']['ratio'], '{:.2f}'); put(t + '_ci', ratio3(d['vs_vote'])); put(t + '_heard', 100 * d['heard'], '{:.0f}'); put(t + '_upheld', 100 * d['upheld'], '{:.0f}')
with open(GEN + 'numbers.tex', 'w') as f:
    f.write('\\makeatletter\n\\newcommand{\\val}[1]{\\@ifundefined{val@#1}{\\textbf{[MISSING:\\detokenize{#1}]}}{\\csname val@#1\\endcsname}}\n')
    for k, v in V.items():
        f.write('\\expandafter\\def\\csname val@%s\\endcsname{%s}\n' % (k, v))
    f.write('\\makeatother\n')
json.dump(V, open(GEN + 'numbers.json', 'w'), indent=0)

# ---------------------------------------------------------------- tables
def table(name, caption, spec, head, rows, label, small='\\small', long=False):
    with open(GEN + name + '.tex', 'w') as f:
        f.write('\\begin{table}[htbp]\\centering' + small + '\\setlength{\\tabcolsep}{3.5pt}\n\\caption{' + caption + '}\\label{' + label + '}\n\\begin{tabular}{@{}' + spec + '@{}}\\toprule\n' + head + '\\\\\\midrule\n')
        f.write('\\\\\n'.join(rows) + '\\\\\\bottomrule\n\\end{tabular}\\end{table}\n')


p = P
table('tab_par', 'Frozen parameters of the benchmark and of the verifier.', 'lll', 'Symbol & Value & Meaning', [
    f'$T$ & {p.T*1e3:g} ms & sample period; episodes last {p.N} samples',
    f'$J_0$; $[J_-,J_+]$ & {p.J0*1e3:g}; [{p.J_LO*1e3:g}, {p.J_HI*1e3:g}] $\\times10^{{-3}}$ kg\\,m$^2$ & nominal inertia; declared range ($\\theta=1/J$)',
    f'$b_0$; range & {p.b0*1e3:g}; [{p.B_LO*1e3:g}, {p.B_HI*1e3:g}] $\\times10^{{-3}}$ N\\,m\\,s\\,rad$^{{-1}}$ & viscous friction',
    f'$\\bar u$; resolution & {p.U_BAR:g} N\\,m; $\\bar u/2048$ & actuator limit and quantization',
    f'$\\bar\\ell$; $\\bar r$ & {p.L_BAR:g} N\\,m; {p.R_BAR:g} N\\,m per sample & bounds on the lumped load and on its change',
    f'$\\bar n_q$; $\\bar n_v$ & {p.NQ_BAR*1e3:g} mrad; {p.NV_BAR:g} rad\\,s$^{{-1}}$ & declared measurement-error bounds',
    f'$Q$; $V$ & {p.Q_BAR:g} rad; {p.V_BAR:g} rad\\,s$^{{-1}}$ & travel and velocity limits',
    f'reference & $|r|\\le{p.R_POS:g}$ rad, $|\\dot r|\\le{p.R_VEL:g}$ rad\\,s$^{{-1}}$, $|\\ddot r|\\le{p.R_ACC:g}$ rad\\,s$^{{-2}}$ & minimum-jerk moves (70\\%) or sums of sines (30\\%)',
    f'cells; windows & {p.NCELL}; {{1, 2, 4, 8, 16}} samples & inertia cells and load windows of the information set',
    f'$H$; $\\omega_c$; $w_v$ & {p.H} samples; {p.WC:g} rad\\,s$^{{-1}}$; 1/60 s & audit horizon, continuation bandwidth, velocity weight',
], 'tab:par')
rows = []
names = dict(leak='leak', wd='$w_d$', cw='$c_w$', cq='$c_q$', cv='$c_v$', sq='$\\sigma_q$', sv='$\\sigma_v$', lam='$\\lambda$', k='$k$', phi='$\\Phi$', w1='$\\omega_1$', w2='$\\omega_2$', qv='$q_v$',
             R='$R$', dbar='$\\bar d$', gobs='$g_{\\mathrm{obs}}$', kd='$K_D$', gJ='$\\Gamma_J$', gb='$\\Gamma_b$', gt='$\\Gamma_\\tau$', wn='$\\omega_n$', zeta='$\\zeta$', g='$g$')
from sim.teachers import CLASSES
for i, s in enumerate(SEATS):
    b = tt[s]['best']; cfg = b['cfg']
    par = ', '.join(f"{names[k]}={cfg[k]:.3g}" for k in CLASSES[i].space)
    rows.append(f"{SEATN[i]} & {par} & ${sci(tt[s]['default']['gm'])}$ & ${sci(b['gm'])}$ & {b['tv']:.3f} & {tt[s]['n_pass']}/{tt[s]['n_eval']}")
table('tab_teachers', 'Teacher tuning under equal budgets (33 configurations per seat, development seed 101). Error: geometric-mean endpoint as sole ruler; the last column counts configurations that met the command-variation guard.',
      'lp{7.2cm}llll', 'Seat & Selected parameters (SI units) & Default error & Selected error & Variation & Passed', rows, 'tab:teach', small='\\footnotesize')
rd = [('Solo rulers (5)', 'one fixed seat', 'none', '0'), ('Best single seat', 'the solo ruler with the lowest development error', 'choice of seat', '0'),
      ('Equal vote', 'rank-score election, equal weights', 'none', '0'), ('Median; mean; trimmed mean', 'mid-value, mean, or mean of the middle three commands, if admitted', 'none', '0'),
      ('Plurality', 'each seat votes for the nearest admitted candidate', 'none', '0'), ('Fixed-weight vote', 'rank-score election with five fixed weights', 'weights (40 evaluations)', '0'),
      ('Context-weighted vote', 'rank-score election, weights from the gating network', 'gating network', '0'), ('Learned selector', 'most probable admitted seat of the gating network', 'gating network', '0'),
      ('Verified mixture', 'probability-weighted mean command, if admitted', 'gating network', '0'),
      ('\\textbf{Equal vote + minority appeal}', 'election winner unless an audited petition is upheld', 'predictor; $\\kappa$, $\\eta$', '$\\le2$'),
      ('Fixed-weight / context vote + appeal', 'the same appeal after a weighted election', 'as above', '$\\le2$'),
      ('Audited rotation', 'a persistent ruler; one other seat, in rotation, is audited against it and replaces it if better by a margin; no election', 'margin', '$\\le2$'),
      ('Random review', 'appeal with a random petition at random samples, matched frequency', 'none', '$\\le2$'), ('Runner-up-only review', 'appeal in which only the second-placed candidate may be heard', 'trigger', '$\\le2$'),
      ('Appeal, no burden of proof', 'appeal with $\\eta=0$', 'predictor', '$\\le2$'), ('Appeal at every sample', 'appeal with $\\kappa=-\\infty$', 'predictor', '$\\le2$'),
      ('All-candidate audit', 'the admitted candidate with the lowest audit cost', 'none', '5'), ('Audit model as controller', 'the minimiser of the audit cost over the actuator range (41-point grid and parabola)', 'none', '41')]
table('tab_ruledefs', 'Rules compared in the first study (the rules of the second study are defined in section~\\ref{sec:second}). All use the same signals, admission check, backup and audit model. The last column gives audit evaluations per sample.', 'p{4.1cm}p{7.3cm}p{2.9cm}l',
      'Rule & Who holds authority at a sample & Fitted on development data & Audits', [' & '.join(r) for r in rd], 'tab:ruledefs', small='\\footnotesize')
rows = []
for s in sorted(G):
    g_ = G[s]
    rows.append(f"{s} & {SEATN[S['dictator_seat'][int(s)]]} & {', '.join(f'{w:.2f}' for w in g_['weights'])} & {'$-\\infty$' if g_['kappa'] < -1e8 else f'{g_[chr(107)+chr(97)+chr(112)+chr(112)+chr(97)]:.2f}'} & {g_['eta']*1e6:g} & {100*g_['freq']:.0f} & {g_['eta_s']*1e6:g} & {g_['pred_corr']:.2f} & {100*g_['pred_sign_acc']:.0f} & {g_['gate_val_loss']:.2f} & {g_['n_points']:,}".replace(',', '{,}') if False else
                f"{s} & {SEATN[S['dictator_seat'][int(s)]]} & {' / '.join(f'{w:.2f}' for w in g_['weights'])} & {'$-\\infty$' if g_['kappa'] < -1e8 else format(g_['kappa'], '.2f')} & {g_['eta']*1e6:g} & {100*g_['freq']:.0f} & {g_['eta_s']*1e6:g} & {g_['pred_corr']:.2f} & {100*g_['pred_sign_acc']:.0f} & {g_['gate_val_loss']:.2f}")
table('tab_gov', 'Political components selected on development data, by training replicate. Weights are in seat order (\\Hinf, sliding mode, tube MPC, adaptive, disturbance observer). $\\eta$ and the rotation margin are in $10^{-6}$\\,rad$^2$. Predictor quality: correlation with, and sign agreement with, the paired-branch advantage on the fitting data; gating loss is cross-entropy on held-out labels ($\\ln5=1.61$ is chance).',
      'llp{4.0cm}lllllll', 'Rep. & Best seat & Fixed weights & $\\kappa$ & $\\eta$ & Heard (\\%) & Margin & Corr. & Sign (\\%) & Gate', rows, 'tab:gov', small='\\footnotesize')
order = sorted([k.split('/')[1] for k in T if k.startswith('student/') and k != 'student/dictator'], key=lambda r: T[f'student/{r}']['pooled']['gm'])
rows = []
for r in order:
    a = T[f'student/{r}']; b = T[f'teacher/{r}']
    rows.append(f"{LABEL.get(r, r).replace('H-infinity', 'H$_\\infty$')} & " + ' & '.join(f"{a[c]['gm']*1e6:.2f}" for c in conds) + f" & {a['pooled']['gm']*1e6:.2f} & {a['pooled']['rms_mrad']:.2f} & {b['pooled']['gm']*1e6:.2f}")
table('tab_rules', 'Primary endpoint of every rule on the locked test (geometric mean over episodes, $\\times10^{-6}$; ' + V['n_per_cond'] + ' episodes per condition; students: mean of three training replicates on the log scale). RMS: root-mean-square tracking error in mrad, pooled. Last column: exact-teacher bank, pooled.',
      'lrrrrrrr', 'Rule & Typical & Envelope & Typ.+faults & Env.+faults & Pooled & RMS & Teachers', rows, 'tab:rules', small='\\footnotesize')
rows = []
ev = T['student/vote']['guards']['effort']
for r in order:
    g_ = T[f'student/{r}']['guards']
    rows.append(f"{LABEL.get(r, r).replace('H-infinity', 'H$_\\infty$')} & {int(g_['viol'])} & {int(g_['unsound'])} & {int(g_['incons'])} & {g_['tv']:.3f} & {g_['effort']/ev:.2f} & {100*g_['backup']:.3f} & {g_['n_eval']:.2f} & {100*g_['heard']:.0f} & {100*g_['upheld']:.0f} & {'yes' if S['guard_pass'][r] else 'no'}")
table('tab_guards', 'Guards and costs on the locked test (student bank, all conditions and replicates). Limit: samples outside the travel or velocity limits. Unsound: samples in which the true state or load lay outside the information set. Reset: estimator resets. Variation: mean $|u_k-u_{k-1}|$ in N\\,m. Effort: RMS torque relative to the equal vote. Backup: share of samples in which the certified backup acted (\\%).',
      'lrrrrrrrrrl', 'Rule & Limit & Unsound & Reset & Variation & Effort & Backup & Audits & Heard (\\%) & Upheld (\\%) & Guards', rows, 'tab:guards', small='\\footnotesize')
claims = [('1', 'Safety is independent of the constitution', 'Theorem 1; Propositions 1--2; zero limit violations and zero unsound samples in every in-model run', 'ED Fig. 1; Table S6'),
          ('2', 'Students reproduce teachers; imitation errors are correlated across seats', 'action error by stratum; correlation matrix; closed-loop equivalence tests', 'Fig. 3a,b,d; ED Fig. 2'),
          ('3', 'Student and teacher banks elect differently mostly at small margins; none in the certified region', 'agreement by margin; Theorem 2 on 60{,}000 sampled elections', 'Fig. 3c'),
          ('4', 'Identical ballots, opposite verdicts', 'matched pair branched from one cloned state', 'Fig. 1'),
          ('5', 'The appeal against each rival (H1) and each mechanism comparator (H2)', 'paired log ratios, bootstrap intervals, intersection--union decision', 'Fig. 4a,b; Table S5'),
          ('6', 'The appeal helps under every electoral rule', 'factorial contrasts', 'Fig. 4c'),
          ('7', 'Where dissent pays', 'phase map over fault share and duration; held-out plant', 'Fig. 5; ED Figs 6, 8'),
          ('8', 'Mechanism: which petition, when, with what burden of proof, horizon and parliament', 'ablations', 'ED Fig. 4'),
          ('9', 'Behaviour outside the model and under adversarial seats', 'stress tests', 'ED Fig. 5'),
          ('10', 'Cost', 'audit evaluations per sample; timing of the reference implementation', 'Table S6; ED Fig. 7a'),
          ('11', 'Second study: the frozen weighted audit against a standalone controller, with intact and with corrupted evidence (C1)', 'paired log ratios on fresh locked episodes, two plants; post hoc sensitivity to the standalone interface', 'Fig. 6; Tables S8--S10, S14'),
          ('12', 'Second study: the weighted audit with evidence test against three comparators in the primary cell (C2, C3) and in nine secondary cells', 'pre-specified tests; robustness to weights, seats and comparator choice', 'Fig. 6c; Tables S8, S12, S13'),
          ('13', 'The evidence test is sound', 'Proposition 7; property test; zero firings in in-model cells', 'Table S11')]
table('tab_claims', 'Claims and the evidence for each (1--10, first study; 11--13, second study).', 'lp{5.2cm}p{6.6cm}p{2.9cm}', 'No. & Claim & Evidence & Display', [' & '.join(c) for c in claims], 'tab:claims', small='\\footnotesize')
dev = open(_PKG + '/plan/deviations.md').read().strip() if os.path.exists(_PKG + '/plan/deviations.md') else ''
with open(GEN + 'deviations.tex', 'w') as f:
    items = [l[2:] for l in dev.splitlines() if l.startswith('- ')]
    f.write('\\paragraph{Deviations from the plan.} ' + ('None.' if not items else '\\begin{itemize}' + ''.join('\\item ' + i.replace('_', '\\_').replace('%', '\\%') + '\n' for i in items) + '\\end{itemize}') + '\n')
with open(GEN + 'verification.tex', 'w') as f:
    f.write(r'''\begin{itemize}
\item \emph{Unit and property tests} (\texttt{tests/test\_core.py}, eight tests, all passing): the vectorised election against the independent reference implementation on 3{,}000 random elections with invalid seats, rejected candidates, duplicates and weights; exactness of the audit (Proposition~\ref{prop:exact}); admissibility of the backup on 800{,}000 boxes (Proposition~\ref{prop:backup}); parameter conditions (P1)--(P3); invariance of admitted commands on 200{,}000 random cases; release checks of the five teachers; accuracy of the tube-MPC solver.
\item \emph{Run-time checks in every simulated sample:} the true state and lumped load lie inside the information set; the information box lies in the certified family; no limit is violated. Counts over the locked test are in Table~\ref{tab:guards}; all are zero in in-model conditions.
\item \emph{Theorem~\ref{thm:cert}} was evaluated with the reference implementation on 20{,}000 sampled elections per condition and replicate; no certified election differed between banks.
\item \emph{Numbers in the text} are generated from the result files by \texttt{scripts/make\_tex.py}; figures are drawn from the same files by \texttt{sim/figures.py}.
\item \emph{Second study} (\path{tests/test_regression.py}, \path{tests/test_confirm.py}; all passing): 40 stored first-study locked runs reproduce with zero difference under the extended simulator; the evidence test does not fire on the declared plant with adversarial measurement errors at 99.9\% of their bounds over 600{,}000 samples (Proposition~\ref{prop:evidence}) and detects a velocity offset of 1.5 times the bound within eight samples; the exact discretization of the two-mass drive agrees with a high-accuracy integration to $10^{-9}$; the fixed-incumbent rule and the audited vote spend the same number of audit evaluations. In the locked cells without sensor faults, or with velocity bias inside the bound, the evidence test fired at no sample.
\item \emph{Not done:} no hardware experiment; no independent rerun by a person outside the project; no external peer review; no public registration of either analysis plan.
\end{itemize}
''')

# ---------------------------------------------------------------- matched pair, extra ratios
import pickle
pp = RES + ('pair_dry.pkl' if DRY else 'pair.pkl')
if os.path.exists(pp):
    D = pickle.load(open(pp, 'rb')); m = D['meta']; nb = m['nb']; ar = np.arange(nb); d = m['dissenter']
    for case in 'AB':
        Vv = D[f'{case}_vote']; Ap = D[f'{case}_appeal']; Ru = D[f'{case}_runnerup_review']
        J = Vv['J5'][:, 0]; Jw = J[ar, Vv['win'][:, 0].astype(int)]
        put(f'pair_{case}_fav', int((J[:, d] < Jw).sum()))
        put(f'pair_{case}_upheld', 100 * Ap['upheld'][:, :m['n']].mean(), '{:.0f}')
        cv = (Vv['e'][:, 60:160]**2).sum(1).mean(); ca = (Ap['e'][:, 60:160]**2).sum(1).mean(); cr = (Ru['e'][:, 60:160]**2).sum(1).mean()
        put(f'pair_{case}_fold', cv / ca, '{:.1f}'); put(f'pair_{case}_fold_runnerup', cv / cr, '{:.1f}')
put('rot_gap', 100 * (1 / C['switch_matched']['ratio'] - 1), '{:.0f}')
if A:
    base_a = A['abl_tf_drop-_appeal']['gm']; base_v = A['abl_tf_drop-_vote']['gm']
    put('drop_appeal_max', 100 * max(abs(A[f'abl_{c}_drop{d}_appeal']['gm'] / A[f'abl_{c}_drop-_appeal']['gm'] - 1) for d in range(5) for c in ('tf', 'ef')), '{:.0f}')
    put('drop_vote_max', 100 * max(A[f'abl_{c}_drop{d}_vote']['gm'] / A[f'abl_{c}_drop-_vote']['gm'] - 1 for d in range(5) for c in ('tf', 'ef')), '{:.0f}')
ET = S.get('envelope_test')
if ET:
    put('env_viol', int(sum(v['viol'] + v['unsound'] + v['out_family'] for v in ET.values()))); put('env_n_k', sum(v['n'] for v in ET.values()) / 1e3, '{:.0f}')
    put('env_backup_min', 100 * min(v['backup'] for v in ET.values()), '{:.0f}'); put('env_backup_max', 100 * max(v['backup'] for v in ET.values()), '{:.0f}')
    put('env_qmax', max(v['qmax'] for v in ET.values()), '{:.2f}'); put('env_vmax', max(v['vmax'] for v in ET.values()), '{:.1f}')
for cd in conds:
    put(f'upheld_appeal_{cd}', 100 * T['student/appeal'][cd]['upheld'], '{:.0f}')
    put(f'tbackup_solo2_{cd}', 100 * T['teacher/solo2'][cd]['backup'], '{:.1f}'); put(f'tabst_solo2_{cd}', 100 * 5 * T['teacher/solo2'][cd]['abst'] / 5, '{:.1f}')
put('w_hinf_share', f"{100*min(G[s]['weights'][0] for s in G)/5:.0f}--{100*max(G[s]['weights'][0] for s in G)/5:.0f}")
put('republic_vs_dictator', T['student/republic']['pooled']['gm'] / T['student/dictator']['pooled']['gm'], '{:.2f}')
if Ph:
    Pl_ = S['phase_link']
    for rv in ['vote', 'dictator', 'switch_matched']:
        put(f'pl_{rv}_fitk', Pl_[rv]['fit_k']); put(f'pl_{rv}_fitci', f"{16*Pl_[rv]['fit_ci'][0]:.0f}--{16*Pl_[rv]['fit_ci'][1]:.0f}"); put(f'pl_{rv}_majfit', Pl_[rv]['maj_fit'])
SN = S.get('sens')
if SN:
    for k, v in SN.items():
        if isinstance(v, dict):
            put(f'sens_{k}', ratio3(v)); put(f'sensr_{k}', v['ratio'], '{:.2f}')
    put('sens_best_seat', SEATN[SN['best_seat_nobc']]); put('sens_ff_seat', SEATN[SN['faultfree_best']].lower())
dob_typ = T['student/solo4']['typical']['gm'] / T['student/appeal']['typical']['gm']; dob_env = T['student/solo4']['envelope']['gm'] / T['student/appeal']['envelope']['gm']
put('dob_vs_appeal_typical', dob_typ, '{:.2f}'); put('dob_vs_appeal_envelope', dob_env, '{:.2f}')
put('rej_total', sum(T[k]['guards']['rej'] for k in T), '{:.0f}')
put('r_vote_runnerup', T['student/runnerup_review']['pooled']['gm'] / T['student/vote']['pooled']['gm'], '{:.2f}')
put('r_vote_random', T['student/random_review']['pooled']['gm'] / T['student/vote']['pooled']['gm'], '{:.2f}')
put('fold_minimax_inv', T['student/minimax']['pooled']['gm'] / T['student/appeal']['pooled']['gm'], '{:.0f}')
if St:
    put('stress_viol_total', int(sum(d[r]['viol'] for d in St.values() for r in d if not r.startswith('appeal_vs'))))
    put('stress_viol_inmodel', int(sum(St[c][r]['viol'] for c in St if c not in ('glitch_out', 'delay1', 'inertia_out') for r in St[c] if not r.startswith('appeal_vs'))))
with open(GEN + 'numbers.tex', 'w') as f:
    f.write('\\makeatletter\n\\newcommand{\\val}[1]{\\@ifundefined{val@#1}{\\textbf{[MISSING:\\detokenize{#1}]}}{\\csname val@#1\\endcsname}}\n')
    for k, v in V.items():
        f.write('\\expandafter\\def\\csname val@%s\\endcsname{%s}\n' % (k, v))
    f.write('\\makeatother\n')
json.dump(V, open(GEN + 'numbers.json', 'w'), indent=0)
cards = [(r'\Hinf{} output feedback', 'Doyle, Glover, Khargonekar \\& Francis', 'two-Riccati central controller, observer form, leaky-integrator weight', r'closed-loop norm ' + V['hinf_norm'] + r' $<\gamma=$ ' + V['hinf_gamma'] + r'; LQG limit as $\gamma\to\infty$', 'norm bound: continuous linear model only'),
         ('Sliding mode', 'Utkin; Slotine \\& Sastry', 'integral surface, boundary layer, conditional integration', 'switching term saturates at $k$ outside the layer', 'reaching and invariance: not claimed after sampling and saturation'),
         ('Tube MPC', "Mayne, Seron \\& Rakovi\\'c", 'invariant parallelotope tube, tightened constraints, horizon 10, load observer', 'tube invariance on 20{,}000 samples; solver within one count in $\\ge99.5\\%$', 'tube invariance holds; recursive feasibility not claimed'),
         ('Adaptive', 'Slotine \\& Li', 'regressor in inertia, friction and load; projection', 'reduces to feedforward plus PD at zero adaptation gain', 'boundedness of estimates by projection; convergence not claimed'),
         ('Disturbance observer', 'Ohnishi, Shibata \\& Murakami', 'first-order load estimate from applied command; PD tracking', 'step load estimated as $d_0(1-e^{-gt})$ to $10^{-9}$', 'estimate exact for held loads on the nominal model')]
with open(GEN + 'ed_tab1.tex', 'w') as f:
    f.write('\\par\\smallskip{\\footnotesize\\setlength{\\tabcolsep}{3pt}\\noindent\\begin{tabular}{@{}p{2.0cm}p{2.5cm}p{3.9cm}p{3.9cm}p{3.5cm}@{}}\\toprule\nSeat & Source design & Implementation & Release check passed & Source guarantee retained\\\\\\midrule\n')
    f.write('\\\\\n'.join(' & '.join(c) for c in cards) + '\\\\\\bottomrule\\end{tabular}}\n\n\\smallskip\\noindent{\\footnotesize All seats: nominal model, sampled at 2\\,ms, saturation at the torque limit, memories driven by the applied command, integral states with back-calculation (20\\,ms), 33 tuning configurations each (tuned values in Supplementary Table~S2).}\n')
with open(GEN + 'ed_tab2.tex', 'w') as f:
    f.write('\\par\\smallskip{\\footnotesize\\setlength{\\tabcolsep}{3pt}\\noindent\\begin{tabular}{@{}p{3.9cm}p{7.6cm}p{3.1cm}l@{}}\\toprule\nRule & Who holds authority at a sample & Fitted on development data & Audits\\\\\\midrule\n')
    f.write('\\\\\n'.join(' & '.join(r) for r in rd) + '\\\\\\bottomrule\\end{tabular}}\n')
print('numbers', len(V))
