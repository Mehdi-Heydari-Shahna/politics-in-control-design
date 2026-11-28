"""All data figures, drawn from results/summary.json and the raw result files.
usage: python3 sim/figures.py [prefix]
"""
import numpy as np, json, sys, os, pickle
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from sim.core import P, SEATS, h_plus, h_minus, backup_params
from sim.experiments import RES, RUNS, CONDS, RHO, DUR, STRESS, RULES_STRESS
from sim.labels import LABEL, RIVALS, MECH, CTRL

PRE = sys.argv[1] if len(sys.argv) > 1 else ''
S = json.load(open(RES + ('summary_dry.json' if PRE else 'summary.json')))
OUT = _PKG + '/figs/' + ('dry/' if PRE else '')
os.makedirs(OUT, exist_ok=True)
MM = 1 / 25.4
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'axes.linewidth': 0.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5,
                     'ytick.major.size': 2.5, 'legend.frameon': False, 'pdf.fonttype': 42, 'axes.labelpad': 2,
                     'lines.linewidth': 1.0, 'axes.titlesize': 7, 'savefig.dpi': 300, 'mathtext.default': 'regular'})
SEATC = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00']
SEATM = ['o', 's', '^', 'D', 'v']; SEATLS = ['-', '--', '-.', ':', (0, (5, 1, 1, 1, 1, 1))]
SEATN = ['H∞', 'Sliding mode', 'Tube predictive', 'Adaptive', 'Disturbance observer']
INK, MUTE, GRID = '#222222', '#6b6b6b', '#d9d9d9'
C_APP, C_VOTE, C_TRUST, C_AUD, C_SOLO = '#0072B2', '#6b6b6b', '#E69F00', '#009E73', '#CC79A7'
DIV = LinearSegmentedColormap.from_list('div', ['#0072B2', '#8fb8d8', '#eeeeee', '#eab08a', '#D55E00'])
FAM = dict(appeal=C_APP, eta0=C_APP, always=C_APP, runnerup_review=C_APP, random_review=C_APP, republic_appeal=C_APP, context_appeal=C_APP,
           vote=C_VOTE, median=C_VOTE, mean=C_VOTE, trimmed=C_VOTE, plurality=C_VOTE,
           republic=C_TRUST, context=C_TRUST, selector=C_TRUST, mixture=C_TRUST, dictator=C_SOLO,
           switch_matched=C_AUD, switch_full=C_AUD, lookahead_all=C_AUD, minimax=C_AUD)
CONDN = dict(typical='Typical', envelope='Full envelope', typical_faults='Typical + seat faults', envelope_faults='Envelope + seat faults')
CONDM = dict(typical='o', envelope='s', typical_faults='^', envelope_faults='D')


def lab(ax, s, x=-0.02, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='right')


def save(fig, name):
    fig.savefig(OUT + name + '.pdf'); fig.savefig(OUT + name + '.png', dpi=200); plt.close(fig)


# ------------------------------------------------------------------ Fig. 1
def fig1():
    D = pickle.load(open(RES + ('pair_dry.pkl' if PRE else 'pair.pkl'), 'rb')); m = D['meta']; t = (np.arange(200) - 60) * m['T'] * 1e3
    d = m['dissenter']; nb = m['nb']; ar = np.arange(nb)
    fig = plt.figure(figsize=(180 * MM, 158 * MM))
    gs = fig.add_gridspec(4, 2, height_ratios=[1.25, 0.5, 0.62, 1.25], hspace=0.85, wspace=0.2, left=0.075, right=0.985, top=0.945, bottom=0.065)
    titles = {'A': 'Case A: four seats share a fault; the fifth is right', 'B': 'Case B: one seat is faulty; the fifth is wrong'}
    ep = 0
    for c, case in enumerate('AB'):
        V = D[f'{case}_vote']; Ap = D[f'{case}_appeal']; Di = D[f'{case}_dictator']; Ru = D[f'{case}_runnerup_review']
        ax = fig.add_subplot(gs[0, c])
        for i in range(5):
            ax.plot(t, V['cmd'][ep, :, i], color=SEATC[i], ls=SEATLS[i], lw=0.9, label=SEATN[i])
        ax.axvline(0, color=MUTE, lw=0.5, ls=':'); ax.set_xlim(-40, 140)
        ax.set_title(titles[case], loc='left', fontweight='bold', pad=6)
        ax.set_xlabel('Time from fault onset (ms)')
        lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.12 * (hi - lo))
        ax.text(2, ax.get_ylim()[1], '$t^*$', va='top', color=MUTE, fontsize=6.5)
        if c == 0:
            ax.set_ylabel('Proposed torque (N m)'); lab(ax, 'a', -0.07)
            hl = ax.get_legend_handles_labels()
        # ballot at t*
        ax = fig.add_subplot(gs[1, c]); k = 60
        cm = V['cmd'][ep, k]; w = int(V['win'][ep, 0])
        rel = cm - cm[w]
        jit = {i: 0.0 for i in range(5)}
        for n_, i in enumerate([i for i in range(5) if i != d]):
            jit[i] = [-0.42, -0.14, 0.14, 0.42][n_]
        for i in range(5):
            ax.plot(rel[i], jit[i], SEATM[i], color=SEATC[i], ms=5, mec='white', mew=0.5, zorder=3)
        ax.axhline(0, color=GRID, lw=0.6, zorder=1); ax.set_ylim(-1, 1); ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.set_xlim(-0.62, 0.22); ax.set_xlabel('Proposal relative to the elected command at $t^*$ (N m)')
        ax.text(rel[d], 0.55, 'lone dissenter', ha='center', va='center', fontsize=6, color=INK)
        ax.text(-0.06, 0.0, 'bloc of four (spread vertically for visibility),\ncontaining the election winner', ha='right', va='center', fontsize=6, color=INK)
        if c == 0: lab(ax, 'b', -0.07, 1.0)
        # audit at t*
        ax = fig.add_subplot(gs[2, c])
        J = V['J5'][:, 0]; Jw = J[ar, V['win'][:, 0].astype(int)]; Jc = J[:, d]
        ax.barh([1, 0], [Jw[ep] * 1e3, Jc[ep] * 1e3], height=0.55, color=[C_VOTE, SEATC[d]])
        ax.set_yticks([]); ax.spines['left'].set_visible(False)
        for y, v, nm in zip([1, 0], [Jw[ep], Jc[ep]], ['Elected command', "Dissenter's command"]):
            ax.text(v * 1e3, y, f' {nm}: {v*1e3:.2f}', va='center', ha='left', fontsize=6.2, color=INK)
        ax.set_xlabel('Verified worst-case cost $J$ over the next 50 ms ($10^{-3}$ rad$^2$)')
        up = Jc[ep] <= Jw[ep]
        ax.text(0.99, 0.5, ('appeal upheld' if up else 'appeal rejected') + f'\n(dissenter favoured in\n{int(round(np.mean(Jc < Jw) * nb))} of {nb} episodes)',
                transform=ax.transAxes, ha='right', va='center', fontsize=6.0, linespacing=1.25, fontweight='bold')
        ax.set_xlim(0, max(Jw[ep], Jc[ep]) * 1e3 * 3.6)
        if c == 0: lab(ax, 'c', -0.07)
        # outcome
        ax = fig.add_subplot(gs[3, c])
        for R, col, ls, nm, lw in [(V, C_VOTE, '-', 'Equal vote', 0.9), (Ru, C_TRUST, '-.', 'Runner-up-only review', 0.9), (Di, C_SOLO, '--', 'Best single seat', 0.9),
                                   (Ap, C_APP, '-', 'Equal vote + minority appeal', 1.3)]:
            ax.plot(t, np.abs(R['e']).mean(0) * 1e3, color=col, ls=ls, lw=lw, label=nm)
        ax.axvline(0, color=MUTE, lw=0.5, ls=':'); ax.axvspan(0, m['n'] * m['T'] * 1e3, color='#f2f2f2', zorder=0, lw=0)
        ax.set_xlim(-40, 240); ax.set_xlabel('Time from fault onset (ms)'); ax.set_ylim(0, ax.get_ylim()[1] * (1.12 if c == 0 else 1.75))
        ax.text(m['n'] * m['T'] * 500, ax.get_ylim()[1] * 0.985, 'fault active', ha='center', va='top', fontsize=6, color=MUTE)
        if c == 0:
            ax.set_ylabel('Mean tracking error |e| (mrad)'); lab(ax, 'd', -0.09)
        if c == 1:
            ax.legend(loc='upper right', fontsize=6, bbox_to_anchor=(1.0, 0.93), ncol=2, columnspacing=1.0)
    fig.legend(*hl, ncol=5, loc='upper center', bbox_to_anchor=(0.53, 0.705), handlelength=2.6, columnspacing=1.6, fontsize=6.2)
    save(fig, 'fig1_pair')


# ------------------------------------------------------------------ Fig. 3 fidelity
def fig3():
    F = S['fidelity']; seeds = sorted(F)
    fig, axs = plt.subplots(2, 2, figsize=(180 * MM, 125 * MM), gridspec_kw=dict(hspace=0.5, wspace=0.34, left=0.085, right=0.955, top=0.91, bottom=0.085))
    ax = axs[0, 0]; x = np.arange(5)
    for j, (cn, off, fc) in enumerate([('typical', -0.17, True), ('envelope', 0.17, False)]):
        med = np.mean([F[s][cn]['all']['median'] for s in seeds], 0); p99 = np.mean([F[s][cn]['all']['p99'] for s in seeds], 0)
        mx = np.max([F[s][cn]['all']['max'] for s in seeds], 0)
        for i in range(5):
            ax.plot([x[i] + off] * 2, [max(med[i] * 100, 50 * P.U_RES / P.U_BAR), mx[i] * 100], color=SEATC[i], lw=0.8)
            ax.plot(x[i] + off, max(med[i] * 100, 50 * P.U_RES / P.U_BAR), SEATM[i], color=SEATC[i], mfc=SEATC[i] if fc else 'white', ms=4.5)
            ax.plot(x[i] + off, p99[i] * 100, '_', color=SEATC[i], ms=7, mew=1.2)
            ax.plot(x[i] + off, mx[i] * 100, 'x', color=SEATC[i], ms=3.5, mew=0.8)
    ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(SEATN, fontsize=6)
    ax.set_ylabel('Command error |student − teacher|\n(% of torque limit)')
    ax.axhline(100 * P.U_RES / P.U_BAR, color=MUTE, ls=':', lw=0.6); ax.text(-0.45, 100 * P.U_RES / P.U_BAR * 1.12, 'actuator resolution', fontsize=5.5, va='bottom', ha='left', color=MUTE)
    ax.plot([], [], 'o', color=INK, ms=4, label='median, typical'); ax.plot([], [], 'o', color=INK, mfc='white', ms=4, label='median, full envelope')
    ax.plot([], [], '_', color=INK, ms=7, mew=1.2, label='99th percentile'); ax.plot([], [], 'x', color=INK, ms=3.5, label='maximum')
    ax.legend(fontsize=5.8, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=4, columnspacing=0.8, handletextpad=0.3); lab(ax, 'a', -0.1, 1.1); ax.set_xlim(-0.5, 4.5)
    ax = axs[0, 1]
    C = np.mean([F[s]['envelope']['err_corr'] for s in seeds], 0)
    im = ax.imshow(C, cmap=DIV, norm=TwoSlopeNorm(0, -1, 1))
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f'{C[i, j]:.2f}', ha='center', va='center', fontsize=6, color='white' if abs(C[i, j]) > 0.6 else INK)
    ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels(SEATN, fontsize=5.8, rotation=25, ha='right'); ax.set_yticklabels(SEATN, fontsize=6)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0); ax.set_title('Correlation of imitation errors between seats', loc='left', pad=4)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.outline.set_visible(False); cb.ax.tick_params(length=2); cb.set_ticks([-1, -0.5, 0, 0.5, 1])
    lab(ax, 'b', -0.28, 1.1)
    ax = axs[1, 0]
    bins = F[seeds[0]]['envelope']['agree_by_margin']
    n = np.sum([[b['n'] for b in F[s]['envelope']['agree_by_margin']] for s in seeds], 0)
    a = np.sum([[b['agree'] for b in F[s]['envelope']['agree_by_margin']] for s in seeds], 0)
    p = a / np.maximum(n, 1); z = 1.96
    lo = (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    hi = (p + z * z / (2 * n) + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    xx = np.arange(len(bins))
    ok_ = n > 0
    ax.bar(xx[ok_], 100 * p[ok_], width=0.7, color=C_APP)
    ax.errorbar(xx[ok_], 100 * p[ok_], yerr=[100 * (p - lo)[ok_], 100 * (hi - p)[ok_]], fmt='none', ecolor=INK, lw=0.6, capsize=1.5)
    for i in np.where(ok_)[0]:
        ax.text(xx[i], 100 * hi[i] + 1.5, f'n={n[i]/1e3:.0f}k' if n[i] >= 1000 else f'n={n[i]}', ha='center', fontsize=5.3, color=MUTE)
    ax.set_xticks(xx); ax.set_xticklabels([f"{b['lo']:g}–{b['hi']:g}" if b['hi'] < 20 else f"≥{b['lo']:g}" for b in bins])
    ax.set_xlabel('Score margin of the teacher-bank winner (points)'); ax.set_ylabel('Student and teacher banks elect\nthe same seat (%)')
    ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100])
    ce = [F[s]['envelope']['certificate'] for s in seeds]
    ax.set_title(f"Certified by Theorem 2: {sum(c['certified'] for c in ce):,} of {sum(c['sampled'] for c in ce):,} sampled elections; disagreements among them: {sum(c['certified_disagree'] for c in ce)}", loc='left', fontsize=6, pad=4)
    lab(ax, 'c', -0.1)
    ax = axs[1, 1]
    for j, (cn, off, fc) in enumerate([('typical', -0.17, True), ('envelope', 0.17, False)]):
        for i in range(5):
            est = np.mean([F[s][cn + '_equiv_summary'][i]['est'] for s in seeds]); lo_ = np.min([F[s][cn + '_equiv_summary'][i]['lo'] for s in seeds])
            hi_ = np.max([F[s][cn + '_equiv_summary'][i]['hi'] for s in seeds])
            ax.plot([i + off] * 2, np.exp([lo_, hi_]), color=SEATC[i], lw=0.9)
            ax.plot(i + off, np.exp(est), SEATM[i], color=SEATC[i], mfc=SEATC[i] if fc else 'white', ms=4.5)
    ax.axhspan(0.8, 1.25, color='#f0f0f0', zorder=0, lw=0); ax.axhline(1, color=MUTE, lw=0.5)
    ax.set_yscale('log'); ax.set_yticks([0.5, 0.8, 1, 1.25, 2, 4]); ax.set_yticklabels(['0.5', '0.8', '1', '1.25', '2', '4']); ax.minorticks_off()
    ax.set_xticks(x); ax.set_xticklabels(SEATN, fontsize=6); ax.set_ylabel('Tracking error as sole ruler,\nstudent / teacher (ratio)')
    ax.text(-0.45, 1.25, 'equivalence band (0.8–1.25)', fontsize=5.5, color=MUTE, ha='left', va='bottom'); ax.set_xlim(-0.5, 4.5)
    lab(ax, 'd', -0.1)
    save(fig, 'fig3_fidelity')


# ------------------------------------------------------------------ Fig. 4 main comparison
def fig4():
    T = S['table']; Cn = S['contrasts']
    fig = plt.figure(figsize=(180 * MM, 147 * MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.8], height_ratios=[1.6, 1], hspace=0.42, wspace=0.78, left=0.2, right=0.89, top=0.93, bottom=0.13)
    rules = ['appeal'] + RIVALS + MECH[1:] + ['lookahead_all', 'minimax']
    rules = sorted(set(rules), key=lambda r: T[f'student/{r}']['pooled']['gm'])
    ax = fig.add_subplot(gs[0, 0]); y = np.arange(len(rules))[::-1]
    for yy, r in zip(y, rules):
        t = T[f'student/{r}']
        ax.plot([min(t[c]['gm'] for c in CONDS), max(t[c]['gm'] for c in CONDS)], [yy, yy], color=GRID, lw=1.0, zorder=1)
        for c in CONDS:
            ax.plot(t[c]['gm'], yy, CONDM[c], color=FAM[r], mfc='white', ms=3.2, mew=0.7, zorder=2)
        ax.plot(t['pooled']['gm'], yy, '|', color=FAM[r], ms=9, mew=2.0, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([LABEL[r] for r in rules], fontsize=6.2)
    for tl, r in zip(ax.get_yticklabels(), rules):
        if r == 'appeal': tl.set_fontweight('bold')
    ax.set_xscale('log'); ax.set_xlabel('Normalised squared tracking error (geometric mean)'); ax.set_ylim(-0.7, len(rules) - 0.3)
    hs = [plt.Line2D([], [], marker=CONDM[c], color=INK, mfc='white', ls='', ms=3.2, label=CONDN[c]) for c in CONDS] + [plt.Line2D([], [], marker='|', color=INK, ls='', ms=8, mew=2, label='Pooled')]
    ax.legend(handles=hs, fontsize=5.6, loc='lower left', bbox_to_anchor=(-0.6, 1.0), ncol=5, handletextpad=0.1, columnspacing=0.7, borderaxespad=0.1)
    lab(ax, 'a', -0.6, 1.07)
    # forest
    ax = fig.add_subplot(gs[0, 1])
    order = [r for r in rules if r != 'appeal']; y = np.arange(len(order))[::-1]
    for yy, r in zip(y, order):
        c = Cn[r]
        ax.plot([c['ratio_lo'], c['ratio_hi']], [yy, yy], color=FAM[r], lw=1.1)
        ax.plot(c['ratio'], yy, 'o', color=FAM[r], ms=3.6)
        ax.text(1.02, yy, f"{c['ratio']:.2f} ({c['ratio_lo']:.2f}–{c['ratio_hi']:.2f})", transform=ax.get_yaxis_transform(), fontsize=5.6, va='center')
    ax.axvline(1, color=INK, lw=0.6); ax.axvline(0.95, color=C_SOLO, lw=0.8, ls='--')
    ax.set_yticks(y); ax.set_yticklabels([LABEL[r] for r in order], fontsize=6.2); ax.set_xscale('log')
    lo = min(Cn[r]['ratio_lo'] for r in order); hi = max(Cn[r]['ratio_hi'] for r in order)
    ax.set_xlim(lo * 0.85, hi * 1.15); ax.set_ylim(-0.7, len(order) - 0.3)
    tk = [v for v in [0.05, 0.1, 0.2, 0.5, 1, 2] if lo * 0.85 <= v <= hi * 1.15]; ax.set_xticks(tk); ax.set_xticklabels([f'{v:g}' for v in tk]); ax.minorticks_off()
    ax.set_xlabel('Error of vote + appeal relative to the named rule (ratio, 95% CI)')
    ax.text(0.0, 1.01, '← appeal better', transform=ax.transAxes, fontsize=5.8, color=MUTE, va='bottom')
    lab(ax, 'b', -0.95, 1.07)
    # factorial effect of the appeal under three electoral rules
    gs2 = gs[1, :].subgridspec(1, 2, wspace=0.32, width_ratios=[1, 1.25])
    ax = fig.add_subplot(gs2[0, 0]); Fc = S['factorial']
    for i, (b_, a_, nm) in enumerate([('vote', 'appeal', 'Equal\nvotes'), ('republic', 'republic_appeal', 'Fixed\nweights'), ('context', 'context_appeal', 'Context\nweights')]):
        y0 = T[f'student/{b_}']['pooled']['gm']; y1 = T[f'student/{a_}']['pooled']['gm']
        ax.annotate('', xy=(i, y1), xytext=(i, y0), arrowprops=dict(arrowstyle='-|>', lw=0.8, color=C_APP, shrinkA=3, shrinkB=3))
        ax.plot(i, y0, 'o', color=C_VOTE if i == 0 else C_TRUST, mfc='white', ms=5, mew=1.0); ax.plot(i, y1, 'o', color=C_APP, ms=5)
        c_ = Fc[b_]; ax.text(i + 0.12, np.sqrt(y0 * y1), f"×{c_['ratio']:.2f}\n({c_['ratio_lo']:.2f}–{c_['ratio_hi']:.2f})", fontsize=6, va='center')
    ax.set_xticks(range(3)); ax.set_xticklabels(['Equal\nvotes', 'Fixed\nweights', 'Context\nweights']); ax.set_xlim(-0.5, 2.9)
    ax.set_yscale('log'); ax.set_ylabel('Normalised squared error\n(pooled geometric mean, $10^{-6}$)')
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.7e-6, 1e-6, 1.4e-6, 2e-6])); ax.yaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(['0.7', '1', '1.4', '2'])); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.plot([], [], 'o', color=INK, mfc='white', ms=4.5, label='election only'); ax.plot([], [], 'o', color=C_APP, ms=4.5, label='election + minority appeal')
    ax.legend(fontsize=6, loc='upper right'); lab(ax, 'c', -0.3, 1.0)
    lo_, hi_ = ax.get_ylim(); ax.set_ylim(lo_ * 0.9, hi_ * 1.25)
    # teacher vs student factorial
    ax = fig.add_subplot(gs2[0, 1])
    sel = ['dictator', 'vote', 'republic', 'selector', 'appeal', 'republic_appeal', 'switch_matched', 'lookahead_all']
    for i, r in enumerate(sel):
        a = T[f'student/{r}']['pooled']['gm']; b = T[f'teacher/{r}']['pooled']['gm']
        ax.plot([i, i], [a, b], color=GRID, lw=1); ax.plot(i, a, 'o', color=FAM[r], ms=4.2); ax.plot(i, b, 'o', color=FAM[r], mfc='white', ms=4.2)
    ax.set_xticks(range(len(sel))); ax.set_xticklabels(['Best single\nseat', 'Equal\nvote', 'Fixed-weight\nvote', 'Learned\nselector', 'Equal vote\n+ appeal', 'Fixed-weight\nvote + appeal', 'Audited\nrotation', 'All-candidate\naudit'], fontsize=5.4); ax.set_xticklabels(['Best single seat', 'Equal vote', 'Fixed-weight vote', 'Learned selector', 'Equal vote + appeal', 'Fixed-weight vote + appeal', 'Audited rotation', 'All-candidate audit'], fontsize=5.6, rotation=38, ha='right', rotation_mode='anchor')
    ax.set_yscale('log'); ax.set_ylabel('Normalised squared error\n(pooled geometric mean, $10^{-6}$)')
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.7e-6, 1e-6, 1.4e-6, 2e-6])); ax.yaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(['0.7', '1', '1.4', '2'])); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    if not PRE and os.path.exists(RES + 'sens_backcalc.json'):
        Z = json.load(open(RES + 'sens_backcalc.json')); bs = S['sens']['best_seat_nobc']
        g_nobc = np.exp(np.mean(np.concatenate([Z[f'nobc_{c}_solo{bs}'] for c in CONDS])))
        ax.plot(0, g_nobc, 'D', color=C_SOLO, mfc='white', ms=4.5, mew=1.0)
        ax.annotate('teacher, no\nback-calculation', (0, g_nobc), xytext=(0.45, g_nobc * 0.9), fontsize=5.4, va='top', ha='left', arrowprops=dict(arrowstyle='-', lw=0.35, color=MUTE))
    ax.plot([], [], 'o', color=INK, ms=4, label='Learned students'); ax.plot([], [], 'o', color=INK, mfc='white', ms=4, label='Exact teachers')
    ax.legend(fontsize=6, loc='upper right'); ax.minorticks_off(); lab(ax, 'd', -0.2, 1.0)
    save(fig, 'fig4_comparison')


# ------------------------------------------------------------------ Fig. 5 phase map
def heat(ax, M, rho, dur, vmax, title, lo=None, hi=None):
    M = np.array(M); im = ax.imshow(M, cmap=DIV, norm=TwoSlopeNorm(0, -vmax, vmax), aspect='auto', origin='lower')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            incl = lo is not None and (lo[i][j] <= 0 <= hi[i][j])
            ax.text(j, i, f'{np.exp(M[i, j]):.2f}', ha='center', va='center', fontsize=6, color='#444444' if incl else ('white' if abs(M[i, j]) > 0.72 * vmax else INK),
                    fontstyle='italic' if incl else 'normal')
    ax.set_xticks(range(len(dur))); ax.set_xticklabels([f'{d * P.T * 1e3:g}' for d in dur]); ax.set_yticks(range(len(rho))); ax.set_yticklabels([f'{r:g}' for r in rho])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0); ax.set_title(title, loc='left', pad=3)
    return im


def fig5():
    Ph = S['phase']; Pl = S['phase_link']
    fig = plt.figure(figsize=(180 * MM, 118 * MM))
    gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.28, left=0.075, right=0.99, top=0.885, bottom=0.09)
    vmax = np.log(5)
    for k, (rv, tt) in enumerate([('vote', 'Appeal vs equal vote'), ('dictator', 'Appeal vs best single seat'), ('switch_matched', 'Appeal vs audited rotation')]):
        ax = fig.add_subplot(gs[0, k])
        im = heat(ax, Ph[rv]['effect'], Ph['rho'], Ph['dur'], vmax, tt, Ph[rv]['lo'], Ph[rv]['hi'])
        ax.set_xlabel('Fault duration (ms)')
        if k == 0: ax.set_ylabel('Share of faults that hit four seats, ρ')
        lab(ax, 'abc'[k], -0.08, 1.02)
    cax = fig.add_axes([0.6, 0.972, 0.25, 0.012]); cb = fig.colorbar(im, cax=cax, orientation='horizontal'); cb.outline.set_visible(False)
    cb.set_ticks(np.log([0.2, 0.5, 1, 2, 5])); cb.set_ticklabels(['0.2', '0.5', '1', '2', '5']); cb.ax.tick_params(length=2, labelsize=5.8)
    fig.text(0.59, 0.978, 'Error of vote + appeal relative to the named rule (blue: appeal better)', ha='right', va='center', fontsize=6.2, color=INK)
    for k, (rv, tt) in enumerate([('vote', 'Held-out plant: appeal vs equal vote'), ('dictator', 'Held-out plant: appeal vs best single seat')]):
        ax = fig.add_subplot(gs[1, k])
        heat(ax, Pl[rv]['effect'], Pl['rho'], Pl['dur'], vmax, tt, Pl[rv]['lo'], Pl[rv]['hi'])
        ax.set_xlabel('Fault duration (ms)')
        if k == 0: ax.set_ylabel('Share of faults that hit four seats, ρ')
        lab(ax, 'de'[k], -0.08, 1.02)
    ax = fig.add_subplot(gs[1, 2])
    ri = [Ph['rho'].index(x) for x in Pl['rho']]; di = [Ph['dur'].index(x) for x in Pl['dur']]
    for rv, col, mk, nm in [('vote', C_VOTE, 'o', 'vs equal vote'), ('dictator', C_SOLO, 's', 'vs best single seat'), ('switch_matched', C_AUD, '^', 'vs audited rotation')]:
        xs = np.array(Ph[rv]['effect'])[np.ix_(ri, di)].ravel(); ys = np.array(Pl[rv]['effect']).ravel()
        ax.plot(np.exp(xs), np.exp(ys), mk, color=col, ms=3.8, mec='white', mew=0.4, label=f"{nm} (r = {Pl[rv]['corr_cell']:.2f})")
    lim = [0.13, 9.0]; ax.plot(lim, lim, color=MUTE, lw=0.5, ls=':'); ax.axhline(1, color=GRID, lw=0.5, zorder=0); ax.axvline(1, color=GRID, lw=0.5, zorder=0)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
    for a_ in (ax.xaxis, ax.yaxis):
        a_.set_major_locator(matplotlib.ticker.FixedLocator([0.2, 0.5, 1, 2])); a_.set_major_formatter(matplotlib.ticker.FixedFormatter(['0.2', '0.5', '1', '2'])); a_.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_title('Held-out plant against servo, cell by cell', loc='left', pad=3)
    ax.set_xlabel('Error ratio in the same cell, servo'); ax.set_ylabel('Error ratio, held-out plant')
    ax.legend(fontsize=5.6, loc='upper left', handletextpad=0.1, borderaxespad=0.2); lab(ax, 'f', -0.12, 1.02)
    save(fig, 'fig5_phase')


# ------------------------------------------------------------------ Extended Data
def ed_envelope():
    p = P; dv, dh = backup_params(p)
    E = json.load(open(RES + ('envelope_test_dry.json' if PRE else 'envelope_test.json')))
    fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 68 * MM), gridspec_kw=dict(wspace=0.32, left=0.065, right=0.99, top=0.88, bottom=0.16))
    v = np.linspace(-p.V_BAR, p.V_BAR, 400)
    for k, ax in enumerate(axs):
        qp = p.Q_BAR - (p.T * np.maximum(v, 0) + np.maximum(v, 0)**2 / (2 * p.A_B)); qm = -p.Q_BAR + (p.T * np.maximum(-v, 0) + np.maximum(-v, 0)**2 / (2 * p.A_B))
        ax.fill_betweenx(v, qm, qp, color='#e8f0f7', lw=0, label='certified envelope')
        ax.fill_betweenx(v, qp - dh, qp, color='#f6d9c4', lw=0, label='backup applies full braking torque'); ax.fill_betweenx(v, qm, qm + dh, color='#f6d9c4', lw=0)
        ax.axhspan(p.V_BAR - dv, p.V_BAR, color='#f6d9c4', lw=0); ax.axhspan(-p.V_BAR, -p.V_BAR + dv, color='#f6d9c4', lw=0)
        ax.plot(qp, v, color=C_APP, lw=1); ax.plot(qm, v, color=C_APP, lw=1)
        ax.axvline(p.Q_BAR, color=INK, lw=0.6, ls='--'); ax.axvline(-p.Q_BAR, color=INK, lw=0.6, ls='--')
        ax.set_xlabel('Position q (rad)'); ax.set_ylabel('Velocity v (rad/s)')
        if k == 0:
            ax.set_xlim(-3.2, 3.2); ax.set_ylim(-p.V_BAR * 1.02, p.V_BAR * 1.02); ax.set_title('Certified family', loc='left')
            ax.plot([-p.R_POS, p.R_POS, p.R_POS, -p.R_POS, -p.R_POS], [-p.R_VEL, -p.R_VEL, p.R_VEL, p.R_VEL, -p.R_VEL], color=MUTE, lw=0.6, ls=':', label='reference range')
            ax.legend(fontsize=5.6, loc='center')
        elif k == 1:
            m = E['full torque, random direction per 0.1-1 s']; q = np.array(m['q']); vv = np.array(m['v'])
            for i in range(3):
                ax.plot(q[i], vv[i], lw=0.5, color=[C_SOLO, C_AUD, INK][i], alpha=0.9)
            ax.set_xlim(-3.2, 3.2); ax.set_ylim(-p.V_BAR * 1.02, p.V_BAR * 1.02); ax.set_title('All seats demand full torque: three episodes', loc='left')
        else:
            m = E['full torque, random direction per 0.1-1 s']; q = np.array(m['q']); vv = np.array(m['v'])
            for i in range(6):
                ax.plot(q[i], vv[i], lw=0.5, color=[C_SOLO, C_AUD, INK, C_TRUST, C_VOTE, C_APP][i], alpha=0.9)
            ax.set_xlim(2.0, 3.05); ax.set_ylim(-3, 20); ax.set_title('Detail at the upper travel limit', loc='left')
    for a_, l in zip(axs, 'abc'): lab(a_, l, -0.12)
    save(fig, 'ed1_envelope')


def ed_fidelity():
    F = S['fidelity']; seeds = sorted(F)
    fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 60 * MM), gridspec_kw=dict(wspace=0.32, left=0.07, right=0.99, top=0.88, bottom=0.2))
    strata = ['quiet', 'post_load', 'glitch']; names = ['Quiet', '≤100 ms after\nload change', 'Sensor\nburst']
    for ax, stat, tt in zip(axs[:2], ['median', 'p99'], ['Median error by stratum (full envelope)', '99th-percentile error by stratum']):
        for i in range(5):
            for s in seeds:
                ax.plot(np.arange(3) + (i - 2) * 0.13, [100 * F[s]['envelope'][st][stat][i] for st in strata], SEATM[i], color=SEATC[i], ms=3.2, mfc='white' if int(s) else SEATC[i], mew=0.6)
        ax.set_xticks(range(3)); ax.set_xticklabels(names); ax.set_yscale('log'); ax.set_title(tt, loc='left'); ax.set_ylabel('% of half actuator range')
    hs = [plt.Line2D([], [], marker=SEATM[i], color=SEATC[i], ls='', ms=3.5, label=SEATN[i]) for i in range(5)]
    axs[0].legend(handles=hs, fontsize=5.6, ncol=2, loc='upper left', columnspacing=0.6, handletextpad=0.2)
    ax = axs[2]
    for s in seeds:
        b = F[s]['envelope']['agree_by_margin']; n = np.array([x['n'] for x in b]); a = np.array([x['agree'] for x in b])
        ok_ = n > 0; ax.plot(np.arange(len(b))[ok_], 100 * a[ok_] / n[ok_], 'o-', ms=3, lw=0.8, color=[C_APP, C_AUD, C_TRUST][int(s) % 3], label=f'training replicate {s}')
    ax.set_xticks(range(len(b))); ax.set_xticklabels([f"{x['lo']:g}–{x['hi']:g}" if x['hi'] < 20 else f"≥{x['lo']:g}" for x in b], fontsize=5.6)
    ax.set_xlabel('Teacher score margin (points)'); ax.set_ylabel('Same elected candidate (%)'); ax.set_ylim(0, 105); ax.legend(fontsize=5.8, loc='lower right')
    ax.set_title('Election agreement by replicate', loc='left')
    for a_, l in zip(axs, 'abc'): lab(a_, l, -0.1)
    save(fig, 'ed2_fidelity')


def ed_rules():
    T = S['table']; rules = sorted([r for r in T if r.startswith('student/')], key=lambda k: T[k]['pooled']['gm'])
    rules = [k.split('/')[1] for k in rules if k.split('/')[1] != 'dictator']
    conds = list(CONDS)
    fig, axs = plt.subplots(1, 2, figsize=(180 * MM, 125 * MM), gridspec_kw=dict(wspace=0.05, left=0.24, right=0.94, top=0.93, bottom=0.03))
    for ax, bank in zip(axs, ['student', 'teacher']):
        M = np.array([[np.log(T[f'{bank}/{r}'][c]['gm'] / T[f'{bank}/vote'][c]['gm']) for c in conds] + [np.log(T[f'{bank}/{r}']['pooled']['gm'] / T[f'{bank}/vote']['pooled']['gm'])] for r in rules])
        im = ax.imshow(M, cmap=DIV, norm=TwoSlopeNorm(0, -2.5, 2.5), aspect='auto')
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f'{np.exp(M[i, j]):.2f}', ha='center', va='center', fontsize=5.6, color='white' if abs(M[i, j]) > 1.5 else INK)
        ax.set_xticks(range(5)); ax.set_xticklabels(['Typical', 'Envelope', 'Typical\n+ faults', 'Envelope\n+ faults', 'Pooled'], fontsize=5.8); ax.xaxis.tick_top()
        ax.set_yticks(range(len(rules))); ax.set_yticklabels([LABEL.get(r, r) for r in rules] if bank == 'student' else [], fontsize=6)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.tick_params(length=0); ax.set_title('Learned students (three replicates)' if bank == 'student' else 'Exact teachers', loc='left', pad=16)
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02); cb.outline.set_visible(False); cb.set_ticks(np.log([0.1, 0.3, 1, 3, 10])); cb.set_ticklabels(['0.1', '0.3', '1', '3', '10'])
    cb.set_label('error relative to the equal vote (ratio)')
    save(fig, 'ed3_rules')


def ed_ablate():
    A = S['ablate']
    fig = plt.figure(figsize=(180 * MM, 165 * MM)); gs = fig.add_gridspec(3, 3, hspace=0.62, wspace=0.42, left=0.09, right=0.985, top=0.96, bottom=0.12)
    cn = [('tf', 'typical + faults', '-', True), ('ef', 'envelope + faults', '--', False)]
    def val(t): return A[t]['vs_vote']
    # trigger x challenger
    ax = fig.add_subplot(gs[0, 0]); tr = ['pred', 'random', 'always']; ch = ['pred', 'farthest', 'random', 'runnerup']
    M = np.array([[val(f'abl_tf_trig{t}_ch{c}')['est'] for c in ch] for t in tr])
    ax.imshow(M, cmap=DIV, norm=TwoSlopeNorm(0, -np.log(5), np.log(5)), aspect='auto')
    for i in range(3):
        for j in range(4):
            ax.text(j, i, f'{np.exp(M[i, j]):.2f}', ha='center', va='center', fontsize=6, color='white' if abs(M[i, j]) > 1.15 else INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(['Predictor', 'Farthest', 'Random', 'Runner-up'], fontsize=5.8); ax.set_yticks(range(3)); ax.set_yticklabels(['Predictor', 'Random', 'Always'], fontsize=5.8)
    ax.set_xlabel('Which petition is heard'); ax.set_ylabel('When a hearing is granted')
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0); ax.set_title('Error relative to equal vote', loc='left'); lab(ax, 'a', -0.2)
    # eta
    ax = fig.add_subplot(gs[0, 1]); et = [0.0, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4]
    for c, nm, ls, fc in cn:
        v = [val(f'abl_{c}_eta{e:g}') for e in et]
        ax.errorbar(range(len(et)), [np.exp(x['est']) for x in v], yerr=[[np.exp(x['est']) - np.exp(x['lo']) for x in v], [np.exp(x['hi']) - np.exp(x['est']) for x in v]],
                    fmt='o', ls=ls, color=C_APP, mfc=C_APP if fc else 'white', ms=3.5, lw=0.8, capsize=1.5, label=nm)
    ax.set_xticks(range(len(et))); ax.set_xticklabels([f'{e*1e6:g}' for e in et]); ax.axhline(1, color=MUTE, lw=0.5)
    ax.set_xlabel('Burden of proof η (10$^{-6}$ rad$^2$)'); ax.set_ylabel('Error relative to equal vote'); ax.set_yscale('log'); ax.legend(fontsize=5.8)
    ax.set_yticks([0.2, 0.3, 0.5, 1]); ax.set_yticklabels(['0.2', '0.3', '0.5', '1']); ax.minorticks_off(); lab(ax, 'b', -0.2)
    # kappa: frequency vs benefit
    ax = fig.add_subplot(gs[0, 2])
    for c, nm, ls, fc in cn:
        ks = sorted([t for t in A if t.startswith(f'abl_{c}_kappa')], key=lambda t: A[t]['heard'])
        ax.plot([A[t]['heard'] * 100 for t in ks], [np.exp(A[t]['vs_vote']['est']) for t in ks], 'o', ls=ls, color=C_APP, mfc=C_APP if fc else 'white', ms=3.5, lw=0.8, label=nm)
    ax.axhline(1, color=MUTE, lw=0.5); ax.set_xlabel('Samples with a hearing (%)'); ax.set_ylabel('Error relative to equal vote'); ax.set_yscale('log')
    ax.set_yticks([0.2, 0.3, 0.5, 1]); ax.set_yticklabels(['0.2', '0.3', '0.5', '1']); ax.minorticks_off(); lab(ax, 'c', -0.2)
    # horizon
    ax = fig.add_subplot(gs[1, 0]); Hs = [5, 10, 15, 25]
    for r, col, nm in [('appeal', C_APP, 'Vote + appeal'), ('lookahead_all', C_AUD, 'All-candidate audit')]:
        for c, nm2, ls, fc in cn:
            ax.plot(range(4), [np.exp(val(f'abl_{c}_H{h}_{r}')['est']) for h in Hs], 'o', ls=ls, color=col, mfc=col if fc else 'white', ms=3.5, lw=0.8, label=f'{nm}, {nm2}')
    ax.set_xticks(range(4)); ax.set_xticklabels([f'{h * P.T * 1e3:g}' for h in Hs]); ax.set_xlabel('Audit horizon (ms)'); ax.set_ylabel('Error relative to equal vote'); ax.set_yscale('log')
    ax.axhline(1, color=MUTE, lw=0.5); ax.legend(fontsize=5.0, loc='upper right', handlelength=1.8); ax.set_ylim(0.18, 3.5); ax.set_yticks([0.2, 0.3, 0.5, 1, 2]); ax.set_yticklabels(['0.2', '0.3', '0.5', '1', '2']); ax.minorticks_off(); lab(ax, 'd', -0.2)
    # parliament size
    ax = fig.add_subplot(gs[1, 1:]); xs = np.arange(6); nm = ['All five'] + [f'without\n{n}' for n in SEATN]
    for r, col, off in [('vote', C_VOTE, -0.12), ('appeal', C_APP, 0.12)]:
        for c, nm2, ls, fc in cn:
            tags = [f'abl_{c}_drop-_{r}'] + [f'abl_{c}_drop{d}_{r}' for d in range(5)]
            ax.plot(xs + off + (0.05 if not fc else -0.05), [A[t]['gm'] for t in tags], 'o', color=col, mfc=col if fc else 'white', ms=4, label=f"{'Equal vote' if r == 'vote' else 'Vote + appeal'}, {nm2}")
    ax.set_xticks(xs); ax.set_xticklabels(nm, fontsize=5.8); ax.set_yscale('log'); ax.set_ylabel('Normalised squared error\n(geometric mean, $10^{-6}$)'); ax.legend(fontsize=5.6, ncol=2, loc='lower left', bbox_to_anchor=(0.0, 1.0), columnspacing=1.0, handletextpad=0.2)
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([1e-6, 2e-6, 4e-6, 8e-6])); ax.yaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(['1', '2', '4', '8'])); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    lab(ax, 'e', -0.09, 1.12)
    # per-seed consistency
    ax = fig.add_subplot(gs[2, :]); Cn = S['contrasts']; rr = RIVALS + MECH[1:] + ['lookahead_all']
    for i, r in enumerate(rr):
        ps = Cn[r]['per_seed']
        for j, s in enumerate(sorted(ps)):
            ax.plot(i + (j - 1) * 0.16, np.exp(ps[s]), 'o', color=FAM[r], mfc=['#ffffff', FAM[r], '#bbbbbb'][j % 3], ms=3.6, mew=0.7)
        ax.plot([i - 0.3, i + 0.3], [Cn[r]['ratio']] * 2, color=FAM[r], lw=1.2)
        ax.plot(i + 0.36, Cn[r]['teacher']['ratio'], 'x', color=INK, ms=3.5, mew=0.8)
    ax.axhline(1, color=MUTE, lw=0.5); ax.set_yscale('log'); ax.set_xticks(range(len(rr)))
    ax.set_xticklabels([LABEL[r].replace(' (validation)', '').replace(' (matched)', '').replace(' (mid-value select)', '').replace(' (5 evaluations)', '') for r in rr], fontsize=5.6, rotation=28, ha='right', rotation_mode='anchor')
    ax.set_ylabel('Error of vote + appeal\nrelative to the named rule'); ax.set_title('Three training replicates (circles), their mean (bar) and the exact-teacher bank (crosses)', loc='left')
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.2, 0.3, 0.5, 0.7, 1, 1.3])); ax.yaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(['0.2', '0.3', '0.5', '0.7', '1', '1.3'])); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    lab(ax, 'f', -0.045)
    save(fig, 'ed4_ablations')


def ed_stress():
    St = S['stress']; cs = list(STRESS); rules = RULES_STRESS
    names = dict(noise_x2='Sensor noise ×2', noise_x5='Sensor noise ×5', glitch_out='Sensor bursts beyond the\ndeclared bound †', glitch_freq='Sensor bursts ×4 as often',
                 load_freq='Load changes ×4 as often', delay1='One-sample actuator delay †', inertia_out='Inertia beyond the\ndeclared range †', stale_seat='A seat missing 30%\nof the time',
                 saboteur='A seat nominating\nrandom commands', unanimous='Faults hitting all five seats', majority3='Faults hitting three seats', fault_rate3='Seat faults ×3 as often')
    M = np.array([[np.log(St[c][r]['gm'] / St[c]['vote']['gm']) for r in rules] for c in cs])
    fig, ax = plt.subplots(figsize=(180 * MM, 95 * MM)); fig.subplots_adjust(left=0.2, right=0.93, top=0.83, bottom=0.03)
    im = ax.imshow(M, cmap=DIV, norm=TwoSlopeNorm(0, -2.5, 2.5), aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            flag = '*' if St[cs[i]][rules[j]]['viol'] > 0 else ''
            ax.text(j, i, (f'{np.exp(M[i, j]):.2f}' if M[i, j] < np.log(100) else '>100') + flag, ha='center', va='center', fontsize=5.8, color='white' if abs(M[i, j]) > 1.5 else INK)
    short_ = dict(dictator='Best single\nseat', vote='Equal\nvote', median='Median', republic='Fixed-weight\nvote', context='Context\nvote', selector='Learned\nselector', appeal='Vote +\nappeal', switch_matched='Audited\nrotation', lookahead_all='All-candidate\naudit', minimax='Audit model\nas controller')
    ax.set_xticks(range(len(rules))); ax.set_xticklabels([short_[r] for r in rules], fontsize=5.8)
    ax.xaxis.tick_top(); ax.set_yticks(range(len(cs))); ax.set_yticklabels([names[c] for c in cs], fontsize=6)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015); cb.outline.set_visible(False); cb.set_ticks(np.log([0.1, 0.3, 1, 3, 10])); cb.set_ticklabels(['0.1', '0.3', '1', '3', '10'])
    cb.set_label('error relative to the equal vote (ratio)')
    save(fig, 'ed5_stress')


def ed_heldout():
    H = S['heldout']
    fig, axs = plt.subplots(2, 1, figsize=(150 * MM, 170 * MM), gridspec_kw=dict(hspace=0.3, left=0.3, right=0.8, top=0.96, bottom=0.07))
    order = RIVALS + MECH[1:] + ['lookahead_all']
    for ax, cn, tt in zip(axs, ['link', 'link_faults'], ['Held-out plant, no seat faults', 'Held-out plant, with seat faults']):
        y = np.arange(len(order))[::-1]
        for yy, r in zip(y, order):
            c = H[cn + '_contrast'][r]
            ax.plot([c['ratio_lo'], c['ratio_hi']], [yy, yy], color=FAM[r], lw=1.1); ax.plot(c['ratio'], yy, 'o', color=FAM[r], ms=3.6)
            ax.text(1.02, yy, f"{c['ratio']:.2f} ({c['ratio_lo']:.2f}–{c['ratio_hi']:.2f})", transform=ax.get_yaxis_transform(), fontsize=5.6, va='center')
        ax.axvline(1, color=INK, lw=0.6); ax.set_xscale('log'); ax.set_yticks(y); ax.set_yticklabels([LABEL[r] for r in order], fontsize=6)
        ax.set_xlabel('Error of vote + appeal relative to the named rule'); ax.set_title(tt, loc='left')
        from matplotlib.ticker import FixedLocator, NullFormatter
        lo, hi = ax.get_xlim(); tk = [v for v in [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5] if lo <= v <= hi]
        ax.xaxis.set_major_locator(FixedLocator(tk)); ax.set_xticklabels([f'{v:g}' for v in tk]); ax.xaxis.set_minor_formatter(NullFormatter())
    lab(axs[0], 'a', -0.55); lab(axs[1], 'b', -0.55)
    save(fig, 'ed6_heldout')


def ed_timing():
    Tm = S['timing']; N = S['natural']
    fig, axs = plt.subplots(1, 2, figsize=(180 * MM, 70 * MM), gridspec_kw=dict(wspace=0.55, left=0.2, right=0.98, top=0.9, bottom=0.16))
    ax = axs[0]
    keys = [('teacher_Hinf', 'Teacher: H∞'), ('teacher_SMC', 'Teacher: sliding mode'), ('teacher_TubeMPC', 'Teacher: tube MPC'), ('teacher_Adaptive', 'Teacher: adaptive'),
            ('teacher_DOB', 'Teacher: dist. observer'), ('student_bank', 'Five students (one pass)'), ('estimator', 'Information-set update'), ('admission5', 'Admission of five'),
            ('backup', 'Backup law'), ('election', 'Election'), ('audit2', 'Audit, two candidates'), ('audit5', 'Audit, five candidates'),
            ('cycle_vote_students', 'Full cycle: equal vote'), ('cycle_appeal_students', 'Full cycle: vote + appeal'), ('cycle_lookahead_all_students', 'Full cycle: all-candidate audit')]
    y = np.arange(len(keys))[::-1]
    for yy, (k, nm) in zip(y, keys):
        ax.plot([Tm[k]['median'], Tm[k]['p99']], [yy, yy], color=GRID, lw=1.2)
        ax.plot(Tm[k]['median'], yy, 'o', color=C_APP if k.startswith('cycle') else INK, ms=3.5); ax.plot(Tm[k]['p99'], yy, '|', color=INK, ms=6)
    ax.axvline(P.T * 1e6, color=C_SOLO, lw=0.7, ls='--'); ax.text(P.T * 1e6, len(keys) - 0.4, ' sample period', fontsize=5.6, color=C_SOLO, va='bottom', ha='right')
    ax.set_xscale('log'); ax.set_yticks(y); ax.set_yticklabels([k[1] for k in keys], fontsize=6); ax.set_xlabel('Time per call, batch size one (µs): median (dot), 99th percentile (bar)')
    ax.set_title('Interpreted NumPy reference implementation', loc='left'); lab(ax, 'a', -0.6)
    ax = axs[1]; cs = ['typical', 'envelope', 'typical_faults']; seeds = sorted(N)
    share = [np.mean([N[s][c]['four_one'] / N[s][c]['points'] for s in seeds]) * 100 for c in cs]
    right = [np.sum([N[s][c]['dissenter_right'] for s in seeds]) / max(np.sum([N[s][c]['usable'] for s in seeds]), 1) * 100 for c in cs]
    ax.bar(np.arange(3) - 0.18, share, width=0.34, color=C_VOTE, label='samples with a lone dissenter (4-to-1 split)')
    ax.bar(np.arange(3) + 0.18, right, width=0.34, color=C_APP, label='of those, the dissenter was right')
    for i in range(3):
        ax.text(i - 0.18, share[i] + 1, f'{share[i]:.1f}', ha='center', fontsize=6); ax.text(i + 0.18, right[i] + 1, f'{right[i]:.0f}', ha='center', fontsize=6)
    ax.set_xticks(range(3)); ax.set_xticklabels(['Typical', 'Full envelope', 'Typical + seat faults']); ax.set_ylabel('%'); ax.set_ylim(0, 100); ax.legend(fontsize=5.8, loc='upper left')
    ax.set_title('Lone dissent: frequency and accuracy', loc='left'); lab(ax, 'b', -0.14)
    save(fig, 'ed7_timing_natural')


def ed_phase_more():
    Ph = S['phase']
    fig, axs = plt.subplots(2, 3, figsize=(180 * MM, 110 * MM), gridspec_kw=dict(hspace=0.5, wspace=0.25, left=0.07, right=0.99, top=0.93, bottom=0.09))
    for ax, (rv, tt), l in zip(axs.ravel(), [('republic', 'Appeal vs fixed-weight vote'), ('selector', 'Appeal vs learned selector'), ('context', 'Appeal vs context-weighted vote'),
                                           ('runnerup_review', 'Appeal vs runner-up-only review'), ('random_review', 'Appeal vs random review'), ('lookahead_all', 'Appeal vs all-candidate audit')], 'abcdef'):
        heat(ax, Ph[rv]['effect'], Ph['rho'], Ph['dur'], np.log(5), tt, Ph[rv]['lo'], Ph[rv]['hi']); ax.set_xlabel('Fault duration (ms)'); ax.set_ylabel('Share of four-seat faults, ρ'); lab(ax, l, -0.1, 1.02)
    save(fig, 'ed8_phase_more')


if __name__ == '__main__':
    for f in [fig1, fig3, fig4, fig5, ed_envelope, ed_fidelity, ed_rules, ed_ablate, ed_stress, ed_heldout, ed_timing, ed_phase_more]:
        try:
            f(); print('ok', f.__name__)
        except Exception as e:
            import traceback; print('FAILED', f.__name__, repr(e)); traceback.print_exc(limit=2)
