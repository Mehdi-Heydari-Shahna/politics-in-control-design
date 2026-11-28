"""Figures of the confirmatory study, drawn from results/confirm_summary*.json and results/confirm_events_*.npz.
usage: python3 sim/confirm_figures.py locked|pilot
"""
import numpy as np, json, sys, os
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sim.confirm import RES, PLANTS, FAULTS, FAULTED, PRIMARY

PREFIX = sys.argv[1] if len(sys.argv) > 1 else 'locked'
S = json.load(open(RES + ('confirm_summary.json' if PREFIX == 'locked' else f'confirm_summary_{PREFIX}.json')))
EV = np.load(RES + f'confirm_events_{PREFIX}.npz')
OUT = _PKG + '/figs/' + ('' if PREFIX == 'locked' else 'pilot/')
os.makedirs(OUT, exist_ok=True)
MM = 1 / 25.4
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'axes.linewidth': 0.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5,
                     'ytick.major.size': 2.5, 'legend.frameon': False, 'pdf.fonttype': 42, 'axes.labelpad': 2,
                     'lines.linewidth': 1.0, 'axes.titlesize': 7, 'savefig.dpi': 300, 'mathtext.default': 'regular'})
INK, MUTE, GRID = '#222222', '#6b6b6b', '#d9d9d9'
C_R2, C_R1, C_SOLO, C_RES, C_FIX = '#0072B2', '#D55E00', '#CC79A7', '#009E73', '#E69F00'
FAULTN = dict(none='No faults', seat='Seat faults', vout='Seat + velocity-sensor fault\n(beyond declared bound)',
              vin='Seat + velocity-sensor bias\n(inside declared bound)', qstep='Seat + encoder offset')
FAULTS1 = dict(none='No faults', seat='Seat faults', vout='+ velocity sensor, beyond bound', vin='+ velocity sensor, inside bound',
               qstep='+ encoder offset')
PLANTN = dict(servo='Rigid servo (first-study plant)', flex='Two-mass flexible drive (new plant)')


def lab(ax, s, x=-0.02, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='right')


def save(fig, name):
    fig.savefig(OUT + name + '.pdf'); fig.savefig(OUT + name + '.png', dpi=200); plt.close(fig)


def box(ax, x, y, w, h, text, fc='#f4f4f4', ec=INK, fs=5.5, bold=False, lw=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=1.2', fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=INK, fontweight='bold' if bold else 'normal',
            zorder=3, linespacing=1.15)


def arrow(ax, p0, p1, color=INK, ls='-', lw=0.7, rad=0.0, style='-|>'):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=6, lw=lw, color=color, ls=ls,
                                 connectionstyle=f'arc3,rad={rad}', zorder=1, shrinkA=0, shrinkB=0))


def schematic(ax):
    """Where the two fault classes enter the loop and what the evidence test gates.  The admission check comes first
    (sim/sim.py, decide()); the first drawing of this panel showed it after the election, which was wrong."""
    ax.set_xlim(0, 124); ax.set_ylim(-1, 64); ax.axis('off')
    box(ax, 2, 34, 24, 20, 'Five seats\n(controllers)\nnominate', fc='#e8f1f8')
    box(ax, 34, 34, 20, 20, 'Admission\ncheck and\nbackup')
    box(ax, 62, 46, 26, 10, 'Election\n(weighted vote)')
    box(ax, 62, 30, 26, 10, 'Audit of one\nchallenger')
    box(ax, 96, 34, 26, 20, 'Plant:\nrigid servo or\ntwo-mass drive', fc='#e9e9e9')
    box(ax, 92, 5, 30, 13, 'Position and\nvelocity sensors', fc='#e9e9e9')
    box(ax, 46, 5, 30, 13, 'Information set\n(set-membership)')
    box(ax, 2, 5, 28, 13, 'Evidence test:\ndo the two\nsensors agree?', fc='#dcebf5', ec=C_R2, lw=1.0)
    arrow(ax, (26, 44), (34, 44)); arrow(ax, (54, 49), (62, 51)); arrow(ax, (75, 46), (75, 40)); arrow(ax, (88, 51), (96, 49)); arrow(ax, (88, 35), (96, 40))
    arrow(ax, (109, 34), (109, 18)); arrow(ax, (92, 11.5), (76, 11.5))
    arrow(ax, (107, 5), (107, 1.2), style='-'); arrow(ax, (107, 1.2), (16, 1.2), style='-'); arrow(ax, (16, 1.2), (16, 5))
    arrow(ax, (68, 18), (72, 30)); arrow(ax, (52, 18), (52, 24.5), style='-'); arrow(ax, (52, 24.5), (14, 24.5), style='-'); arrow(ax, (14, 24.5), (14, 34)); arrow(ax, (44, 24.5), (44, 34))
    arrow(ax, (26, 18), (62.5, 31.5), color=C_R2, lw=1.2)
    ax.text(38, 13.5, 'bars\nappeals', color=C_R2, fontsize=5.8, ha='center', va='center', fontweight='bold', linespacing=1.0)
    ax.annotate('seat faults (both studies)', (30, 44.6), (30, 61.5), ha='center', va='center', fontsize=5.8, color=C_R1,
                arrowprops=dict(arrowstyle='-|>', color=C_R1, lw=0.9, mutation_scale=6))
    ax.annotate('sensor faults\n(second study)', (84, 12), (84, 26), ha='center', va='center', fontsize=5.8, color=C_R1, linespacing=1.0,
                arrowprops=dict(arrowstyle='-|>', color=C_R1, lw=0.9, mutation_scale=6))

def fig6():
    C = S['cells']
    fig = plt.figure(figsize=(180 * MM, 188 * MM))
    top = fig.add_gridspec(1, 3, width_ratios=[1.45, 0.8, 0.8], wspace=0.3, left=0.012, right=0.988, top=0.962, bottom=0.67)
    ax = fig.add_subplot(top[0]); schematic(ax); lab(ax, 'a', 0.035, 0.96)
    t = EV['t_ms']
    for j, plant in enumerate(('servo', 'flex')):
        ax = fig.add_subplot(top[1 + j])
        for tag, col, ls, nm, lw in [('R1', C_R1, '-', 'Weighted audit (first study, frozen)', 1.0), ('standalone', C_SOLO, '--', 'Best standalone controller', 1.0),
                                     ('residual', C_RES, '-.', 'Residual supervisor', 1.0), ('fixed', C_FIX, ':', 'Fixed incumbent + audit + evidence test', 1.3),
                                     ('R2', C_R2, '-', 'Weighted audit + evidence test', 1.5)]:
            ax.plot(t, EV[f'{plant}_vout_{tag}_e'] * 1e3, color=col, ls=ls, lw=lw, label=nm)
        ax.axvspan(0, 300, color='#f2f2f2', zorder=0, lw=0); ax.set_xlim(-60, 400); ax.set_ylim(0, None); ax.set_xticks([0, 100, 200, 300, 400])
        ax.set_xlabel('Time from sensor-fault onset (ms)')
        ax.set_title(('Rigid servo' if plant == 'servo' else 'Two-mass drive') + f", {int(EV[f'{plant}_vout_n_events'])} faults", loc='left', pad=3)
        ax.text(150, ax.get_ylim()[1] * 0.985, 'sensor fault active', ha='center', va='top', fontsize=5.8, color=MUTE)
        if j == 0:
            ax.set_ylabel('Mean tracking error |e| (mrad)'); lab(ax, 'b', -0.14)
            hl = ax.get_legend_handles_labels()
    fig.legend(*hl, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 0.638), fontsize=6.0, handlelength=2.8, columnspacing=1.6, labelspacing=0.3)
    # forest plots
    bot = fig.add_gridspec(1, 3, wspace=0.06, left=0.215, right=0.988, top=0.515, bottom=0.05)
    rows = [(p, f) for p in PLANTS for f in ['seat', 'vout', 'vin', 'qstep', 'none']]
    ypos = []; y = 0
    for i, (p, f) in enumerate(rows):
        if i == 5: y += 1.6
        ypos.append(y); y += 1
    comps = [('standalone', 'Best standalone controller,\nwithout back-calculation'), ('residual', 'Residual-based\nfault-detection supervisor'),
             ('fixed', 'Fixed incumbent with the same\nchallenger selection and audit')]
    for j, (comp, title) in enumerate(comps):
        ax = fig.add_subplot(bot[j])
        ax.axvline(1, color=INK, lw=0.5); ax.axvline(0.95, color=MUTE, lw=0.4, ls=':')
        for (p, f), yy in zip(rows, ypos):
            k = f'{p}/{f}'
            if (p, f) == tuple(PRIMARY):
                ax.axhspan(yy - 0.5, yy + 0.5, color='#e8f1f8', zorder=0, lw=0)
            b1 = C[k]['vs']['R1'][comp]; b2 = C[k]['vs']['R2'][comp]
            ax.plot([b1['lo'], b1['hi']], [yy - 0.17] * 2, color=C_R1, lw=0.8)
            ax.plot(b1['ratio'], yy - 0.17, 'o', mfc='white', mec=C_R1, ms=3.6, mew=0.9)
            ax.plot([b2['lo'], b2['hi']], [yy + 0.17] * 2, color=C_R2, lw=1.0)
            ax.plot(b2['ratio'], yy + 0.17, 'o', color=C_R2, ms=3.8)
        ax.set_xscale('log'); ax.set_ylim(max(ypos) + 1.25, -1.5)
        allv = [C[f'{p}/{f}']['vs'][t_][comp][q] for p, f in rows for t_ in ('R1', 'R2') for q in ('lo', 'hi')]
        lo, hi = min(allv), max(allv); ax.set_xlim(min(lo * 0.9, 0.45), max(hi * 1.1, 1.6))
        tk = [v for v in (0.25, 0.5, 1, 2, 4, 8) if ax.get_xlim()[0] <= v <= ax.get_xlim()[1]]
        ax.set_xticks(tk); ax.set_xticklabels([str(v) for v in tk]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(title, pad=4, fontweight='bold', fontsize=6.5)
        ax.set_xlabel('Error ratio, rule / comparator')
        ax.set_yticks(ypos); ax.tick_params(axis='y', length=0)
        ax.text(0.93, 0.012, 'rule better', transform=ax.get_xaxis_transform(), fontsize=5.6, color=MUTE, ha='right', va='bottom')
        ax.text(1.03, 0.012, 'comparator better', transform=ax.get_xaxis_transform(), fontsize=5.6, color=MUTE, ha='left', va='bottom')
        if j == 0:
            ax.set_yticklabels([FAULTS1[f] for p, f in rows], fontsize=6.2)
            for i0, p in ((0, 'servo'), (5, 'flex')):
                ax.text(-0.02, ypos[i0] - 0.95, PLANTN[p], transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=6.3, fontweight='bold')
            ax.text(-0.74, 1.03, 'c', transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='right')
            ax.plot([], [], 'o', color=C_R2, ms=3.8, label='Weighted audit + evidence test (R2)')
            ax.plot([], [], 'o', mfc='white', mec=C_R1, ms=3.6, label='Weighted audit of the first study, frozen (R1)')
            fig.legend(*ax.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 0.588), fontsize=6, handletextpad=0.3, ncol=2, columnspacing=1.5)
        else:
            ax.set_yticklabels([])
    save(fig, 'fig6_confirm')


def si_tolerance():
    """Supplementary figure: error inside and outside sensor-fault windows; tolerance of the evidence test."""
    C = S['cells']
    fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 70 * MM), gridspec_kw=dict(left=0.07, right=0.99, top=0.76, bottom=0.17, wspace=0.32))
    rules = [('republic_appeal', 'Weighted audit', C_R1), ('weighted_audit_ev', '+ evidence test', C_R2), ('SOLO', 'Standalone', C_SOLO),
             ('residual', 'Residual sup.', C_RES), ('FIX', 'Fixed incumbent', C_FIX)]
    for a, key, ttl in ((axs[0], 'rms_in_mrad', 'Inside velocity-sensor fault windows'), (axs[1], 'rms_out_mrad', 'Outside the windows')):
        x = 0; xt = []; xl = []
        for p in PLANTS:
            for f in ('vout', 'vin'):
                k = f'{p}/{f}'; T = S['tuned'][p]
                for i, (r, nm, col) in enumerate(rules):
                    rr = {'SOLO': f"nobc{T['best_nobc']}", 'FIX': f"fixedev{T['incumbent']}"}.get(r, r)
                    a.bar(x + i * 0.16, C[k]['guards'][rr][key], width=0.14, color=col, label=nm if x == 0 else None)
                xt.append(x + 0.32); xl.append(('Servo,' if p == 'servo' else 'Two-mass,') + '\n' + ('beyond' if f == 'vout' else 'inside')); x += 1
        a.set_xticks(xt); a.set_xticklabels(xl, fontsize=6); a.set_ylabel('RMS tracking error (mrad)'); a.set_title(ttl, loc='left')
    fig.legend(*axs[0].get_legend_handles_labels(), fontsize=6, loc='upper left', bbox_to_anchor=(0.06, 1.0), ncol=3, columnspacing=1.2); lab(axs[0], 'a', -0.12); lab(axs[1], 'b', -0.12)
    a = axs[2]; x = np.arange(4); w = 0.26
    for i, (comp, nm, col) in enumerate([('SOUND', 'Sound test (0.30 rad/s)', C_R2), ('tol015', 'Tolerance 0.15 rad/s', '#56B4E9'), ('tol008', 'Tolerance 0.08 rad/s', '#999999')]):
        for jp, p in enumerate(PLANTS):
            vals = []
            for f in FAULTED:
                c = C[f'{p}/{f}']['vs']['R2']
                # ratio of the variant to the standalone comparator
                vals.append(c['standalone']['ratio'] if comp == 'SOUND' else c['standalone']['ratio'] / c[comp]['ratio'])
            a.plot(x + (i - 1) * 0.12, vals, 'o' if jp == 0 else 's', color=col, ms=3.5, mfc=col if jp == 0 else 'white', label=nm if jp == 0 else None)
    a.axhline(1, color=INK, lw=0.5); a.set_yscale('log'); a.set_xticks(x); a.set_xticklabels(['Seat', '+ vel.\nbeyond', '+ vel.\ninside', '+ encoder'], fontsize=6)
    a.set_yticks([0.5, 1, 2]); a.set_yticklabels(['0.5', '1', '2']); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_ylabel('Error ratio to best standalone'); a.set_title('Tolerance of the evidence test', loc='left'); fig.legend(*a.get_legend_handles_labels(), fontsize=6, loc='upper right', bbox_to_anchor=(0.99, 1.0), ncol=1)
    a.text(0.99, 0.97, 'filled: servo; open: two-mass drive', transform=a.transAxes, ha='right', va='top', fontsize=5.8, color=MUTE); lab(a, 'c', -0.14)
    save(fig, 'si_confirm_windows')


if __name__ == '__main__':
    import matplotlib.ticker
    fig6(); si_tolerance()
