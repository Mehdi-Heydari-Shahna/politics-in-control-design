"""Figure and short report of the gate-1 study, generated from results/gate1_summary.json and the boundary files.
usage: python3 scripts/gate1_report.py"""
import json, sys, os, subprocess
import numpy as np
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
R = _PKG + '/'; RES = R + 'results/'
S = json.load(open(RES + 'gate1_summary.json')); C = S['cells']; PO = S['pooled']
BD = json.load(open(RES + 'gate1_boundary_dev.json')); BL = json.load(open(RES + 'gate1_boundary_locked.json'))
K = json.load(open(RES + 'gate1_kappa.json'))['kappa']; T = json.load(open(RES + 'gate1_tuned.json'))
MM = 1 / 25.4
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'axes.linewidth': 0.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'legend.frameon': False,
                     'pdf.fonttype': 42, 'axes.labelpad': 2, 'axes.titlesize': 7, 'savefig.dpi': 300})
INK, MUTE, BLUE, ORANGE, GREEN = '#222222', '#6b6b6b', '#0072B2', '#D55E00', '#009E73'
FN = dict(none='No faults', seat='Seat faults', vout='+ velocity sensor, beyond bound', vin='+ velocity sensor, inside bound', qstep='+ encoder offset')
SEAT = ['H∞', 'sliding mode', 'tube MPC', 'adaptive', 'dist. observer']


def sname(r):
    return SEAT[int(r[-1])] + (', repaired velocity' if r.startswith('sar') else ', raw velocity')


f3 = lambda b: f"{b['ratio']:.2f} ({b['lo']:.2f}--{b['hi']:.2f})"
fig = plt.figure(figsize=(180 * MM, 100 * MM))
ax = fig.add_axes([0.205, 0.12, 0.215, 0.78])
rows = [(p, f) for p in ('servo', 'flex') for f in ('seat', 'vout', 'vin', 'qstep', 'none')]
ys = [i + (1.5 if i >= 5 else 0) for i in range(10)]
for (p, f), y in zip(rows, ys):
    c = C[f'{p}/{f}']; g = c['gate']; col = BLUE if g['passed'] else ORANGE
    ax.plot([g['lo'], g['hi']], [y, y], color=col, lw=1.1); ax.plot(g['ratio'], y, 'o', color=col, ms=4)
    ax.plot([g['threshold']] * 2, [y - 0.38, y + 0.38], color=INK, lw=0.9)
    ax.text(1.02, y, sname(c['best_standalone']), transform=ax.get_yaxis_transform(), fontsize=5.3, va='center', color=MUTE)
ax.axvline(1, color=MUTE, lw=0.4, ls=':'); ax.set_xscale('log'); ax.set_ylim(max(ys) + 0.8, -1.6)
ax.set_xticks([0.5, 0.7, 1, 1.2]); ax.set_xticklabels(['0.5', '0.7', '1', '1.2']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_yticks(ys); ax.set_yticklabels([FN[f] for p, f in rows], fontsize=6.2); ax.tick_params(axis='y', length=0)
for i0, nm in ((0, 'Rigid servo'), (5, 'Two-mass flexible drive')):
    ax.text(-0.02, ys[i0] - 0.95, nm, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=6.3, fontweight='bold')
ax.set_xlabel('Error of R3 / best standalone')
ax.set_title('a  Gate: ' + ('passed' if S['gate_passed'] else f"failed ({S['n_pass']} of 10 cells pass)"), loc='left', fontweight='bold')
ax.text(1.02, -1.0, 'best standalone (hindsight)', transform=ax.get_yaxis_transform(), fontsize=5.3, color=MUTE, style='italic')
ax.plot([], [], 'o', color=BLUE, ms=4, label='passes'); ax.plot([], [], 'o', color=ORANGE, ms=4, label='fails'); ax.plot([], [], '|', color=INK, ms=7, label='threshold')
ax.legend(loc='lower left', bbox_to_anchor=(-0.95, -0.15), ncol=3, fontsize=5.8, handletextpad=0.2, columnspacing=1.0)
# boundary
ax = fig.add_axes([0.735, 0.62, 0.25, 0.28])
for B, mk, lab_, fc in ((BD, 'o', 'development', 'white'), (BL, 'o', 'locked', GREEN)):
    xs = [np.sqrt(max(b['lo'], 0.06) * min(b['hi'], 8)) for b in B['bins'] if b['n'] >= 5]; ag = [b['agree'] for b in B['bins'] if b['n'] >= 5]
    ax.plot(xs, ag, '-' + mk, color=GREEN, mfc=fc, ms=4, lw=0.9, label=lab_)
ax.axvline(0.5, color=INK, lw=0.6, ls='--'); ax.axhline(0.5, color=MUTE, lw=0.4, ls=':'); ax.set_xscale('log'); ax.set_ylim(0, 1.05)
ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4]); ax.set_xticklabels(['0.1', '0.25', '0.5', '1', '2', '4']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel('x = κ |velocity error| / dispute'); ax.set_ylabel('Agreement with\nfault-free audit', fontsize=6.2); ax.legend(fontsize=5.8, loc='lower left')
ax.set_title('b  Trust boundary of the audit', loc='left', fontweight='bold'); ax.text(0.52, 1.0, 'predicted', fontsize=5.6, va='top')
# pooled contrasts
ax = fig.add_axes([0.80, 0.12, 0.185, 0.33])
items = [('vs_best', 'best standalone per cell'), ('residual_r', 'residual supervisor + repair'), ('fixed', 'fixed incumbent, same audit'), ('noscreen', 'R3 without disqualification'),
         ('noaudit', 'R3 without audit'), ('R2', 'second-study rule (no repair)')]
for i, (k, nm) in enumerate(items):
    b = PO[k]; ax.plot([b['lo'], b['hi']], [i, i], color=BLUE, lw=1.1); ax.plot(b['ratio'], i, 'o', color=BLUE, ms=4)
ax.axvline(1, color=INK, lw=0.5); ax.set_xscale('log'); ax.set_yticks(range(len(items))); ax.set_yticklabels([nm for k, nm in items], fontsize=5.8); ax.set_ylim(len(items) - 0.5, -0.5)
ax.set_xticks([0.5, 0.7, 1]); ax.set_xticklabels(['0.5', '0.7', '1']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.tick_params(axis='y', length=0)
ax.set_xlabel('Error of R3 / comparator\n(eight cells with faults)'); ax.set_title('c  Pooled contrasts', loc='left', fontweight='bold')
fig.savefig(R + 'figs/gate1.pdf'); fig.savefig(R + 'figs/gate1.png', dpi=200); plt.close(fig)

# ---------------------------------------------------------------- report
PN = dict(servo='Rigid servo', flex='Two-mass drive'); FS = dict(none='none', seat='seat', vout='seat + velocity, beyond bound', vin='seat + velocity, inside bound', qstep='seat + encoder offset')
tab = ''
for p in ('servo', 'flex'):
    for f in ('none', 'seat', 'vout', 'vin', 'qstep'):
        c = C[f'{p}/{f}']; g = c['gate']
        tab += (PN[p] if f == 'none' else '') + f" & {FS[f]} & {c['gm']['R3']*1e6:.2f} & {sname(c['best_standalone']).replace('∞', '$_\\infty$')} & {c['gm'][c['best_standalone']]*1e6:.2f} & {f3(g)} & $<{g['threshold']}$ & {'pass' if g['passed'] else 'fail'} & {f3(c['vs']['residual_r'])} \\\\\n"
    tab += '\\addlinespace[2pt]\n'
fails = [k for k, c in C.items() if not c['gate']['passed']]
single = {r: PO[f'single_{r}']['ratio'] for r in PO if False}
sing = [PO[k]['ratio'] for k in PO if k.startswith('single_')]
viol = sum(c['guards']['viol'] for c in C.values())
bq = lambda B: (B['agree_below_quarter'], B['agree_above_one'])
pred_ok = BL['agree_below_quarter'] >= 0.90 and BL['agree_above_one'] <= 0.70
tex = r'''\documentclass[10pt]{article}
\usepackage[a4paper,margin=2.2cm]{geometry}\usepackage[T1]{fontenc}\usepackage{mathptmx}\usepackage{booktabs,graphicx,microtype}
\begin{document}
\begin{flushleft}{\Large\bfseries Gate 1: can a redesigned audited vote beat the best standalone controller in every fault class?}\\[3pt]
{\small Third study, simulation only. Plan frozen before the locked run (\texttt{plan/gate1\_plan.md}); 400 fresh locked episodes per cell; original controllers.}\end{flushleft}

\paragraph{Outcome.} The gate was \textbf{''' + ('passed' if S['gate_passed'] else 'not passed') + r'''}: R3 met the pre-set threshold in ''' + str(S['n_pass']) + r''' of 10 cells. Against the best truly standalone controller of each cell, chosen in hindsight among ten variants, R3 had lower error in ''' + str(S['n_better']) + r''' cells and higher error in ''' + str(S['n_worse']) + r''' (95\% interval excluding 1). Pooled over the eight cells with faults its error was ''' + f3(PO['vs_best']) + r''' of that best-per-cell standalone controller's, and over all ten cells ''' + f3(PO['vs_best_all10']) + r'''. Against any single standalone variant used in all eight cells with faults, R3's pooled error was ''' + f'{min(sing):.2f}--{max(sing):.2f}' + r''' of its error. No position or velocity limit was violated (''' + str(viol) + r''' violations over all rules and cells).

\paragraph{What was changed.} (i) \emph{Velocity repair}: the mean error of the velocity measurement over the last 16 samples is identified from the encoder record through the kinematic identity and subtracted; every seat and the audit receive the repaired measurement, while admission and backup keep the raw one. (ii) \emph{Disqualification}: seats flagged by the residual test of the second study are removed from the ballot. (iii) Weights retuned per plant on development data. R3 is the fixed-weight vote with audit plus (i)--(iii). The comparators are the five original controllers as truly standalone controllers (no back-calculation, memory driven by their own command), each with raw and with repaired velocity.

\begin{center}\includegraphics[width=\textwidth]{../figs/gate1.pdf}\end{center}
{\small\textbf{Figure.} \textbf{a}, Error of R3 relative to the best standalone variant of each cell (named at right), with 95\% bootstrap intervals; vertical ticks are the gate thresholds (0.95 with faults, 1.05 without). \textbf{b}, Share of heard appeals, during velocity-sensor faults and with unrepaired evidence, in which the audit's verdict equals that of the same audit fed fault-free measurements, against $x=\kappa|\delta|/d$ ($\delta$ velocity error, $d$ separation of the two commands, $\kappa=''' + f'{K:.2f}' + r'''$\,N\,m per rad\,s$^{-1}$); dashed line, derived boundary $x=1/2$. \textbf{c}, R3 relative to other rules, pooled over the eight cells with faults.}

\begin{table}[h]\centering\scriptsize\setlength{\tabcolsep}{3pt}
\caption{Gate by cell. Errors are geometric means of the normalised squared tracking error ($\times10^{-6}$); ratios with 95\% intervals.}
\begin{tabular}{llrlrcccc}\toprule
Plant & Faults & R3 & Best standalone (hindsight) & its error & R3 / best & threshold & gate & R3 / residual sup. + repair\\\midrule
''' + tab + r'''\bottomrule\end{tabular}\end{table}

\paragraph{Where the gain comes from (pooled over the eight cells with faults).} R3 relative to the second-study rule without repair: ''' + f3(PO['R2']) + r'''; to R3 without disqualification: ''' + f3(PO['noscreen']) + r'''; to R3 without audit: ''' + f3(PO['noaudit']) + r'''; to a fixed incumbent (the disturbance-observer seat) under the same audit: ''' + f3(PO['fixed']) + r'''; to the residual supervisor with repaired velocity: ''' + f3(PO['residual_r']) + r'''; to R3 with the first-study weights: ''' + f3(PO['w0']) + r'''; to R3 with the derived standing rule: ''' + f3(PO['standing']) + r'''.

\paragraph{Trust boundary.} The audit's preferred command moves by $\kappa=''' + f'{K:.2f}' + r'''$\,N\,m per rad\,s$^{-1}$ of velocity error, so a verdict between two commands separated by $d$ can be reversed only if $\kappa|\delta|>d/2$. Prediction frozen in the plan: agreement with the fault-free audit at least 0.90 for $x<0.25$ and at most 0.70 for $x>1$. Locked result: ''' + f'{BL["agree_below_quarter"]:.2f} and {BL["agree_above_one"]:.2f}' + r''' (development: ''' + f'{BD["agree_below_quarter"]:.2f} and {BD["agree_above_one"]:.2f}' + r'''); the prediction ''' + ('held' if pred_ok else 'did not hold') + r'''. A standing rule built on this boundary (hear an appeal only if $d\ge2\kappa\varepsilon$) raised error on development data and was not adopted; its locked ratio is given above.

\paragraph{Limits.} Simulation of single-axis plants; no hardware. The comparator is chosen in hindsight per cell, which is the strictest choice and not one a designer could make in advance. The velocity repair is a moving-average bias estimate: it is not sound against adversarial noise, lags by its window, and cannot correct an encoder offset. The disqualification settings and the challenger predictor were carried over without retuning; the weights were retuned. The plan states that failure of the gate was expected in several cells. The freeze is self-attested.
\end{document}
'''
os.makedirs(R + 'reports', exist_ok=True)
open(R + 'reports/gate1_report.tex', 'w').write(tex)
for _ in range(2):
    subprocess.run(['pdflatex', '-interaction=batchmode', '-output-directory', R + 'reports', R + 'reports/gate1_report.tex'], cwd=R + 'reports', capture_output=True)
print('report built', os.path.exists(R + 'reports/gate1_report.pdf'))
