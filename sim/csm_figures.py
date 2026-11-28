"""Figures drawn for the IEEE Control Systems version (no headings along the top; panel letters only).
usage: python3 sim/csm_figures.py [poster arch roadmap envelope regimes groups polling repair third gate verdict trust]"""
import numpy as np, json, sys, os
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle
from sim.core import P
R = _PKG + '/'; RES = R + 'results/'; OUT = R + 'figs/'
MM = 1 / 25.4
TEXTW_MM = 482 / 72.27 * 25.4                                  # \textwidth of IEEE-Con-Sys-mag.cls (482 pt) in mm
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'axes.linewidth': 0.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'legend.frameon': False,
                     'pdf.fonttype': 42, 'axes.labelpad': 2, 'savefig.dpi': 300, 'mathtext.default': 'regular'})
INK, MUTE = '#222222', '#6b6b6b'
BLUE, ORANGE, GREEN, PURPLE, YELLOW, SKY = '#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9'
L_SAFE, L_ARB, L_EV, L_PLANT = '#dff1ea', '#dcebf5', '#fbe6d6', '#ececec'
V1 = json.load(open(R + 'gen/numbers.json')); V2 = json.load(open(R + 'gen/numbers_confirm.json')); V3 = json.load(open(R + 'gen/numbers_gate1.json'))


def _jpeg_photos(path, quality=92, min_px=64):
    """Re-encodes the photographs embedded in a figure PDF as JPEG; the drawing stays vector. Skipped without pikepdf."""
    try:
        import pikepdf, io as _io
    except ImportError:
        return 0
    n = 0
    with pikepdf.open(path, allow_overwriting_input=True) as pdf:
        for page in pdf.pages:
            for obj in list((page.get_images() if hasattr(page, 'get_images') else page.images).values()):
                if obj.get('/Filter') != '/FlateDecode' or '/SMask' in obj or obj.get('/ColorSpace') != '/DeviceRGB':
                    continue
                if int(obj.Width) < min_px or int(obj.Height) < min_px or int(obj.BitsPerComponent) != 8:
                    continue
                im = pikepdf.PdfImage(obj).as_pil_image().convert('RGB')
                buf = _io.BytesIO(); im.save(buf, 'JPEG', quality=quality, subsampling=0, optimize=True)
                obj.write(buf.getvalue(), filter=pikepdf.Name.DCTDecode)
                if '/DecodeParms' in obj:
                    del obj['/DecodeParms']
                n += 1
        pdf.save(path)
    return n


def save(fig, name):
    fig.savefig(OUT + name + '.pdf')
    if fig.axes and any(a.images for a in fig.axes):
        _jpeg_photos(OUT + name + '.pdf')
    for a in fig.axes:                                         # photographs: unsampled in the PDF, smoothed in the PNG preview
        for im in a.images:
            im.set_interpolation('antialiased')
    fig.savefig(OUT + name + '.png', dpi=170); plt.close(fig)
    if any(p['figure'] == name for p in _PLACED):
        _log_photos(name)


def box(ax, x, y, w, h, text, fc, ec=INK, fs=6.2, lw=0.7, bold=False, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=tc, zorder=3, linespacing=1.15, fontweight='bold' if bold else 'normal')


def arr(ax, pts, color=INK, lw=0.8, ls='-', head=True):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=1, solid_capstyle='round')
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>' if head else '-', mutation_scale=7, lw=lw, color=color, ls=ls, zorder=1, shrinkA=0, shrinkB=0))


def panel(ax, s, x=0.0, y=1.0):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='top', ha='left')


# --------------------------------------------------------------------------------------------- architecture
def arch():
    fig = plt.figure(figsize=(180 * MM, 86 * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 180); ax.set_ylim(0, 86); ax.axis('off')
    # layer bands
    ax.add_patch(Rectangle((34, 47), 110, 33, fc='#f7f7f7', ec='none', zorder=0))
    ax.text(89, 78.2, 'ARBITRATION RULE  (the "constitution")', ha='center', va='top', fontsize=6.3, color=MUTE, fontweight='bold')
    box(ax, 3, 52, 24, 22, 'Five seats\n(controllers of\ndifferent design)\neach propose\na command', L_PLANT)
    box(ax, 37, 52, 22, 22, '1  Admission\ncheck\n\nkeeps only\ncommands certified\nas safe', L_SAFE, ec=GREEN, lw=1.1)
    box(ax, 63, 52, 22, 22, '2  Disqualification\n\nremoves seats\nflagged by a\nresidual test', L_ARB, ec=BLUE, lw=1.1)
    box(ax, 89, 52, 22, 22, '3  Election\n\nweighted\nrank-score vote\npicks the\nincumbent', L_ARB, ec=BLUE, lw=1.1)
    box(ax, 115, 52, 26, 22, '4  Audit\n\nmodel-based cost of\nincumbent and one\nchallenger; the better\ncommand is applied', L_ARB, ec=BLUE, lw=1.1)
    box(ax, 151, 52, 26, 22, 'Plant\n\nrigid servo or\ntwo-mass\nflexible drive', L_PLANT)
    box(ax, 151, 14, 26, 16, 'Sensors\nencoder (position)\nvelocity', L_PLANT)
    box(ax, 111, 14, 30, 16, 'Velocity repair\nsensor bias identified\nfrom the encoder record', L_EV, ec=ORANGE, lw=1.1)
    box(ax, 63, 10, 38, 20, '', L_SAFE, ec=GREEN, lw=1.1)                      # information set (text below)
    ax.text(82, 24.6, 'Information set\nbox for state, interval for load\n(set-membership estimator)', ha='center', va='center', fontsize=6.2,
            color=INK, zorder=3, linespacing=1.15)
    ax.text(82, 14.6, 'if the prediction and the raw\nmeasurements do not intersect,\nthe box is reset to the measurements', ha='center',
            va='center', fontsize=5.2, color=GREEN, zorder=3, linespacing=1.15)
    box(ax, 37, 34, 22, 9, 'Backup law\n(brakes the axis)', L_SAFE, ec=GREEN, lw=1.1, fs=5.8)
    for x0, x1 in ((27, 37), (59, 63), (85, 89), (111, 115), (141, 151)):
        arr(ax, [(x0, 63), (x1, 63)])
    arr(ax, [(164, 52), (164, 30)]); arr(ax, [(151, 22), (141, 22)])
    arr(ax, [(156, 14), (156, 6), (82, 6), (82, 10)], color=MUTE); ax.text(120, 7.2, 'raw measurements (for safety)', fontsize=5.3, color=MUTE, ha='center')
    arr(ax, [(66, 30), (66, 46.4), (55, 46.4), (55, 52)], color=GREEN); ax.text(60.5, 47.5, 'state box', fontsize=5.3, color=GREEN, ha='center')
    ax.text(67.6, 51.2, 'if every admitted seat is\nflagged, no seat is\ndisqualified', fontsize=5.2, color=BLUE, ha='left', va='top',
            linespacing=1.15)
    arr(ax, [(42, 52), (42, 43)], color=GREEN); ax.text(43, 47.6, 'none\nadmitted', fontsize=5.0, color=GREEN, ha='left', va='center', linespacing=1.25)
    arr(ax, [(126, 30), (126, 52)], color=ORANGE); ax.text(127, 41, 'repaired\nevidence', fontsize=5.3, color=ORANGE, ha='left', va='center', linespacing=1.0)
    arr(ax, [(116, 30), (116, 32), (15, 32), (15, 52)], color=ORANGE); ax.text(92, 33.2, 'repaired measurements to every seat', fontsize=5.3, color=ORANGE, ha='center')
    arr(ax, [(146, 63), (146, 82), (15, 82), (15, 74)], color=MUTE, ls=(0, (3, 2))); ax.text(80, 83.2, 'applied command updates the memory of every seat', fontsize=5.3, color=MUTE, ha='center')
    ax.annotate('seat fault\n(output bias)', (31, 63.6), (31, 47.5), ha='center', va='center', fontsize=5.8, color=PURPLE, fontweight='bold',
                arrowprops=dict(arrowstyle='-|>', color=PURPLE, lw=1.1, mutation_scale=7))
    ax.annotate('sensor fault\n(velocity or encoder)', (159, 30.4), (150, 42), ha='center', va='center', fontsize=5.8, color=PURPLE, fontweight='bold',
                arrowprops=dict(arrowstyle='-|>', color=PURPLE, lw=1.1, mutation_scale=7))
    for i, (c, e, t) in enumerate(((L_SAFE, GREEN, 'safety layer (Theorem 1)'), (L_ARB, BLUE, 'arbitration layer'), (L_EV, ORANGE, 'evidence layer'))):
        ax.add_patch(Rectangle((4, 20 - 6 * i), 5, 3.6, fc=c, ec=e, lw=0.9)); ax.text(10.5, 21.8 - 6 * i, t, fontsize=5.8, va='center')
    save(fig, 'csm_arch')


# --------------------------------------------------------------------------------------------- roadmap
def roadmap():
    fig = plt.figure(figsize=(180 * MM, 70 * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 180); ax.set_ylim(0, 70); ax.axis('off')
    cards = [('FIRST STUDY', 'Does a hearing for the\nlosing command help?', V1['r_vote'], 'error of the vote with an audit,\nrelative to the vote alone',
              'Claim "best of all rules": not met.\nA weighted vote with audit is better.', BLUE),
             ('SECOND STUDY', 'What if the fault reaches\nthe evidence of the audit?', V2['c2_fold_R1_flex_vout_standalone'], 'error of the audited vote under a\nvelocity-sensor fault, relative to\na standalone controller',
              'An evidence test restores the lead in the\nprimary cell; the result is fragile.', ORANGE),
             ('THIRD STUDY', 'Can repaired evidence beat the\nbest standalone controller?', V3['g1_r_pool_vs_best'], 'error of the repaired audit, relative to\nthe best standalone controller of each\ncell (eight cells with faults)',
              'Criterion, at 95% confidence: at least 5% less\nerror in each cell with faults, at most 5% more\nin each cell without. Not met: it holds in\n5 of 8 cells with faults and 1 of 2 without.', GREEN)]
    for i, (hd, q, num, what, verdict, col) in enumerate(cards):
        x = 3 + i * 60
        ax.add_patch(FancyBboxPatch((x, 4), 54, 62, boxstyle='round,pad=0,rounding_size=2', fc='white', ec=col, lw=1.3))
        ax.add_patch(FancyBboxPatch((x, 57), 54, 9, boxstyle='round,pad=0,rounding_size=2', fc=col, ec=col, lw=1.3))
        ax.text(x + 27, 61.5, hd, ha='center', va='center', fontsize=7.5, color='white', fontweight='bold')
        ax.text(x + 27, 50.5, q, ha='center', va='center', fontsize=6.6, color=INK, style='italic', linespacing=1.15)
        ax.text(x + 27, 37.5, num + '×', ha='center', va='center', fontsize=24, color=col, fontweight='bold')
        ax.text(x + 27, 26.5, what, ha='center', va='center', fontsize=5.9, color=MUTE, linespacing=1.15)
        ax.plot([x + 6, x + 48], [19, 19], color='#cccccc', lw=0.6)
        ax.text(x + 27, 12, verdict, ha='center', va='center', fontsize=6.2, color=INK, linespacing=1.2)
        if i < 2:
            ax.add_patch(FancyArrowPatch((x + 54.5, 35), (x + 59.5, 35), arrowstyle='-|>', mutation_scale=11, lw=1.6, color=MUTE))
    save(fig, 'csm_roadmap')


# --------------------------------------------------------------------------------------------- safe set
def envelope():
    p = P; ab = p.A_B; Q, V, T = p.Q_BAR, p.V_BAR, p.T
    psi = lambda s: T * s + s**2 / (2 * ab)
    fig, axs = plt.subplots(1, 2, figsize=(180 * MM, 68 * MM), gridspec_kw=dict(left=0.07, right=0.985, top=0.96, bottom=0.15, wspace=0.22, width_ratios=[1.25, 1]))
    ax = axs[0]; v = np.linspace(0, V, 200)
    up = np.c_[np.r_[Q - psi(v), -Q * np.ones(1)], np.r_[v, V]]
    poly = np.r_[np.c_[Q - psi(v), v], np.c_[-Q + 0 * v[::-1], v[::-1]][:1], np.c_[-Q + psi(v), -v], np.c_[Q + 0 * v[::-1], -v[::-1]][:1]]
    ax.add_patch(Polygon(poly, closed=True, fc=L_SAFE, ec=GREEN, lw=1.2, zorder=1))
    ax.add_patch(Rectangle((-Q, -V), 2 * Q, 2 * V, fc='none', ec=INK, lw=0.8, ls='--', zorder=2))
    ax.text(0, 0, 'certified set\n(braking always possible)', ha='center', va='center', fontsize=6.5, color=GREEN)
    ax.text(-2.95, 21.3, 'position and velocity limits', fontsize=5.8, color=INK, va='bottom')
    ax.annotate('too fast to stop\nbefore the limit', (2.78, 13.5), (1.75, 9.0), fontsize=5.8, color=ORANGE, ha='center', arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=0.8, mutation_scale=6))
    # braking trajectories under worst-case and nominal deceleration
    for a_, col, lab in ((ab, GREEN, 'braking, guaranteed deceleration'),):
        q0, v0 = 0.6, 17.0; t = np.linspace(0, v0 / a_, 100); ax.plot(q0 + v0 * t - 0.5 * a_ * t**2, v0 - a_ * t, color=col, lw=1.2, ls=(0, (4, 2)), zorder=3, label=lab)
        ax.plot(q0, v0, 'o', color=col, ms=3.5, zorder=4)
    ax.set_xlim(-3.4, 3.4); ax.set_ylim(-23.5, 23.5); ax.set_xlabel('Position q (rad)'); ax.set_ylabel('Velocity v (rad/s)'); ax.legend(loc='lower left', fontsize=5.8)
    panel(ax, 'a', -0.13, 1.02)
    # zoom: one admission decision, drawn to scale (one sample ahead)
    ax = axs[1]; q0, v0 = 2.70, 12.0; wq, wv = p.NQ_BAR, p.NV_BAR; th_lo, th_hi = p.TH_LO, p.TH_HI
    vv = np.linspace(5, 19, 200); ax.fill_betweenx(vv, 2.6, Q - psi(vv), color=L_SAFE, zorder=0); ax.plot(Q - psi(vv), vv, color=GREEN, lw=1.3)
    ax.add_patch(Rectangle((q0 - wq, v0 - wv), 2 * wq, 2 * wv, fc=INK, ec=INK, lw=1.6, zorder=4)); ax.text(q0 - 0.006, v0, 'state box now', fontsize=5.8, ha='right', va='center')
    for u, col, lab, dy in ((p.U_BAR, ORANGE, 'full acceleration: rejected', 0.5), (0.3, BLUE, 'moderate command: admitted', 0.0), (-p.U_BAR, GREEN, 'full braking: admitted', -0.5)):
        acc = [th * (u - l) for th in (th_lo, th_hi) for l in (-p.L_BAR, p.L_BAR)]; a_lo, a_hi = min(acc), max(acc)
        ql, qh = q0 - wq + T * (v0 - wv) + 0.5 * T**2 * a_lo, q0 + wq + T * (v0 + wv) + 0.5 * T**2 * a_hi; vl, vh = v0 - wv + T * a_lo, v0 + wv + T * a_hi
        ax.add_patch(Rectangle((ql, vl), qh - ql, vh - vl, fc=col, ec=col, lw=1.6, zorder=3))
        ax.plot(qh, vh, 'o', mfc='white', mec=col, ms=4, mew=1.1, zorder=5)
        ax.add_patch(FancyArrowPatch((q0 + 0.002, v0 + dy), (ql - 0.001, 0.5 * (vl + vh)), arrowstyle='-|>', mutation_scale=6, lw=0.7, color=col, zorder=2))
        ax.plot([], [], 's', color=col, ms=5, label=lab)
    ax.text(2.69, 6.4, 'certified set', fontsize=6.2, color=GREEN, ha='center'); ax.text(2.84, 16.6, 'outside', fontsize=6.2, color=ORANGE, ha='center')
    ax.set_xlim(2.6, 2.9); ax.set_ylim(5, 19); ax.set_xlabel('Position q (rad)'); ax.set_ylabel('Velocity v (rad/s)')
    ax.legend(loc='lower right', fontsize=5.8, title='predicted box after one sample\n(circle: corner that is tested)', title_fontsize=5.6)
    panel(ax, 'b', -0.14, 1.02)
    save(fig, 'csm_envelope')


# --------------------------------------------------------------------------------------------- second study
def second():
    S2 = json.load(open(RES + 'confirm_summary.json')); EV = np.load(RES + 'confirm_events_locked.npz'); C = S2['cells']
    fig = plt.figure(figsize=(180 * MM, 74 * MM)); t = EV['t_ms']
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 0.8, 1.05], left=0.055, right=0.985, top=0.95, bottom=0.3, wspace=0.3)
    gs2 = fig.add_gridspec(1, 1, left=0.775, right=0.985, top=0.95, bottom=0.3)
    for j, plant in enumerate(('servo', 'flex')):
        ax = fig.add_subplot(gs[j]); ax.axvspan(0, 300, color='#f1f1f1', zorder=0, lw=0)
        for tag, col, ls, nm, lw in [('R1', ORANGE, '-', 'weighted audit, raw evidence', 1.0), ('standalone', PURPLE, '--', 'pre-selected standalone controller', 1.0),
                                     ('residual', GREEN, '-.', 'residual supervisor', 1.0), ('fixed', YELLOW, ':', 'fixed incumbent, same audit', 1.3),
                                     ('R2', BLUE, '-', 'weighted audit with evidence test', 1.5)]:
            ax.plot(t, EV[f'{plant}_vout_{tag}_e'] * 1e3, color=col, ls=ls, lw=lw, label=nm)
        ax.set_xlim(-60, 400); ax.set_ylim(0, 11.8); ax.set_xticks([0, 100, 200, 300, 400]); ax.set_xlabel('Time from onset of sensor fault (ms)')
        ax.text(150, 11.6, 'sensor fault active', ha='center', va='top', fontsize=5.8, color=MUTE)
        ax.text(190, 6.0, ('rigid servo' if plant == 'servo' else 'two-mass drive') + f",\n{int(EV[f'{plant}_vout_n_events'])} faults", ha='center', va='center', fontsize=6)
        if j == 0:
            ax.set_ylabel('Mean absolute tracking error (mrad)'); panel(ax, 'a', -0.2, 1.02); hl = ax.get_legend_handles_labels()
    fig.legend(*hl, ncol=2, loc='lower left', bbox_to_anchor=(0.03, 0.0), fontsize=5.8, handlelength=2.6, columnspacing=1.2, labelspacing=0.3)
    ax = fig.add_subplot(gs2[0]); rows = [(p, f) for p in ('servo', 'flex') for f in ('none', 'seat', 'vout', 'vin', 'qstep')]
    ys = [i + (1.3 if i >= 5 else 0) for i in range(10)]
    for (p, f), y in zip(rows, ys):
        k = f'{p}/{f}'
        if (p, f) == ('flex', 'vout'):
            ax.axhspan(y - 0.5, y + 0.5, color='#e3f0f8', zorder=0, lw=0)
        b1 = C[k]['vs']['R1']['standalone']; b2 = C[k]['vs']['R2']['standalone']
        ax.plot([b1['lo'], b1['hi']], [y - 0.17] * 2, color=ORANGE, lw=0.8); ax.plot(b1['ratio'], y - 0.17, 'o', mfc='white', mec=ORANGE, ms=3.8, mew=0.9)
        ax.plot([b2['lo'], b2['hi']], [y + 0.17] * 2, color=BLUE, lw=1.0); ax.plot(b2['ratio'], y + 0.17, 'o', color=BLUE, ms=3.8)
    ax.axvline(1, color=INK, lw=0.5); ax.set_xscale('log'); ax.set_ylim(max(ys) + 0.8, -1.0); ax.set_xticks([0.25, 0.5, 1, 2, 4]); ax.set_xticklabels(['0.25', '0.5', '1', '2', '4'])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_yticks(ys); ax.tick_params(axis='y', length=0)
    ax.set_yticklabels(['no faults', 'seat', 'velocity, beyond bound', 'velocity, inside bound', 'encoder offset'] * 2, fontsize=5.8)
    ax.text(-0.02, ys[0] - 0.8, 'Rigid servo', transform=ax.get_yaxis_transform(), ha='right', fontsize=6, fontweight='bold'); ax.text(-0.02, ys[5] - 0.8, 'Two-mass drive', transform=ax.get_yaxis_transform(), ha='right', fontsize=6, fontweight='bold')
    ax.plot([], [], 'o', mfc='white', mec=ORANGE, ms=3.8, label='weighted audit, raw evidence'); ax.plot([], [], 'o', color=BLUE, ms=3.8, label='weighted audit with evidence test')
    ax.set_xlabel('Error relative to the\npre-selected standalone controller'); ax.legend(loc='upper center', bbox_to_anchor=(0.2, -0.24), fontsize=5.8, ncol=1, handletextpad=0.3)
    ax.text(-0.72, 1.02, 'b', transform=ax.transAxes, fontsize=9, fontweight='bold')
    save(fig, 'csm_second')


# --------------------------------------------------------------------------------------------- velocity repair in one episode
def repair():
    import sim.teachers as TCH
    from sim.sim import Sim, TeacherBank
    from sim.students import teacher_cfgs
    from sim.gov import load_gov
    from sim.confirm import scenarios, cell_seed, FAULTS, load_tuned, conf_rule
    from sim.gate1 import make, DEV, REPAIR
    G = load_gov(0); C = dict(load_tuned()['servo'], plant='servo'); B = 16
    sc = scenarios(cell_seed(DEV, 'servo', 'vout') + 700, B, plant='servo', **FAULTS['vout'])
    i, k0, n0 = next((i, k, n) for i in range(B) for (k, n, off) in sc['ev_sens'][i] if n >= 150 and 300 < k < 1500)   # first long fault (fixed rule)
    out = {}
    for tag in ('raw', 'R3', 'sar4'):
        if tag == 'raw':
            rule, Bank, rep, nobc = conf_rule('republic_appeal', G, C), TeacherBank, None, False
        else:
            rule, Bank, rep, nobc = make(tag, G, C)
        TCH.TAU_AW = 1e12 if nobc else 0.02
        S = Sim(sc, Bank(B, teacher_cfgs()), rule, seed=1, diag=True, repair=rep); E = np.zeros(P.N); MV = np.zeros(P.N); RW = np.zeros(P.N)

        def hook(s, d):
            k = s.k - 1; o = d['o']; raw = o.get('yv_raw', o['yv'])[i]; tv = raw - s.sc['nv'][i, k] - s.sc['sens_v'][i, k]
            E[k] = o['yq'][i] - s.sc['nq'][i, k] - s.sc['sens_q'][i, k] - s.sc['r'][i, k]; MV[k] = o['yv'][i] - tv; RW[k] = raw - tv
        S.run(hook=hook); TCH.TAU_AW = 0.02; out[tag] = (E.copy(), MV.copy(), RW.copy())
    sl = slice(k0 - 100, k0 + n0 + 150); t = (np.arange(P.N)[sl] - k0) * P.T * 1e3
    fig, axs = plt.subplots(2, 1, figsize=(88 * MM, 92 * MM), sharex=True, gridspec_kw=dict(left=0.16, right=0.97, top=0.97, bottom=0.11, hspace=0.12))
    ax = axs[0]; ax.axvspan(0, n0 * P.T * 1e3, color='#f1f1f1', lw=0, zorder=0)
    ax.plot(t, out['R3'][2][sl], color=ORANGE, lw=1.0, label='raw velocity measurement'); ax.plot(t, out['R3'][1][sl], color=BLUE, lw=1.2, label='repaired')
    for y_ in (-P.NV_BAR, P.NV_BAR):
        ax.axhline(y_, color=INK, lw=0.6, ls='--')
    ax.text(t[-1], P.NV_BAR + 0.03, 'declared bound', fontsize=5.8, ha='right', va='bottom'); ax.set_ylabel('Velocity measurement\nerror (rad/s)'); ax.legend(loc='lower left', fontsize=5.8, ncol=1)
    ax.set_ylim(-1.45, 1.45); ax.text(n0 * P.T * 500, 0.8, 'sensor fault active', fontsize=5.8, color=MUTE, ha='center', va='top'); panel(ax, 'a', -0.19, 1.02)
    ax = axs[1]; ax.axvspan(0, n0 * P.T * 1e3, color='#f1f1f1', lw=0, zorder=0)
    ax.plot(t, 1e3 * out['raw'][0][sl], color=ORANGE, lw=1.0, label='audit on raw evidence'); ax.plot(t, 1e3 * out['sar4'][0][sl], color=PURPLE, lw=1.0, ls='--', label='best standalone controller')
    ax.plot(t, 1e3 * out['R3'][0][sl], color=BLUE, lw=1.3, label='repaired audit'); ax.axhline(0, color=MUTE, lw=0.4)
    ax.set_ylabel('Tracking error (mrad)'); ax.set_xlabel('Time from onset of the sensor fault (ms)'); ax.legend(loc='best', fontsize=5.8); panel(ax, 'b', -0.19, 1.02)
    save(fig, 'csm_repair')


# --------------------------------------------------------------------------------------------- third study
def third():
    from sim.gate1 import RUNS, STANDALONE
    rng = np.random.default_rng(3)
    L = lambda p, f, r: np.log(np.load(RUNS + f'locked_{p}_{f}_{r}.npz')['ebar'])
    cells = [(p, f) for p in ('servo', 'flex') for f in ('none', 'seat', 'vout', 'vin', 'qstep')]
    rows = [('R3', 'Repaired audit (proposed)'), ('R3_fixed4', 'Fixed incumbent with voting fallback'), ('R3_noaudit', 'Proposed without audit'), ('R3_noscreen', 'Proposed without disqualification'),
            ('residual_r', 'Residual supervisor, repaired velocity'), ('R2', 'Weighted audit with evidence test\n(second study, no repair)'), ('sar4', 'Standalone disturbance observer'),
            ('sar0', 'Standalone H∞'), ('sar1', 'Standalone sliding mode')]
    M = np.zeros((len(rows), 10)); best = []
    for j, (p, f) in enumerate(cells):
        bs = min(STANDALONE, key=lambda r: L(p, f, r).mean()); best.append(bs)
        for i, (r, _) in enumerate(rows):
            M[i, j] = np.exp((L(p, f, r) - L(p, f, bs)).mean())
    fig = plt.figure(figsize=(180 * MM, 86 * MM))
    ax = fig.add_axes([0.30, 0.25, 0.685, 0.65])
    im = ax.imshow(np.log2(M), cmap='RdBu_r', vmin=-1.2, vmax=1.2, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(10):
            ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=6.4, color='white' if abs(np.log2(M[i, j])) > 0.75 else INK, fontweight='bold' if i == 0 else 'normal')
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([n for _, n in rows], fontsize=6.4); ax.tick_params(length=0)
    fl = ['no\nfaults', 'seat', 'velocity,\nbeyond', 'velocity,\ninside', 'encoder\noffset']
    ax.set_xticks(range(10)); ax.set_xticklabels(fl * 2, fontsize=6); ax.axvline(4.5, color='white', lw=3); ax.axhline(0.5, color='white', lw=2); ax.axhline(5.5, color='white', lw=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(2, -0.95, 'Rigid servo', ha='center', fontsize=6.6, fontweight='bold'); ax.text(7, -0.95, 'Two-mass flexible drive', ha='center', fontsize=6.6, fontweight='bold')
    cb = fig.colorbar(im, cax=fig.add_axes([0.40, 0.11, 0.485, 0.022]), orientation='horizontal', ticks=[-1, -0.585, 0, 0.585, 1]); cb.ax.set_xticklabels(['0.5', '0.67', '1', '1.5', '2'], fontsize=5.8)
    cb.outline.set_visible(False); cb.set_label('Error relative to the best standalone controller of the cell (blue: lower error)', fontsize=5.8, labelpad=3)
    save(fig, 'csm_third')


# --------------------------------------------------------------------------------------------- when can a verdict be reversed
def trust():
    B = json.load(open(RES + 'gate1_margin.json')); K = json.load(open(RES + 'gate1_kappa.json'))['kappa']
    BD = json.load(open(RES + 'gate1_boundary_dev.json'))
    fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 60 * MM), gridspec_kw=dict(left=0.075, right=0.99, top=0.95, bottom=0.21, wspace=0.42, width_ratios=[1, 1.1, 0.62]))
    ax = axs[0]; z = np.linspace(0, 1, 50)
    ax.axhspan(0, 1.2, color='#e3f0f8', lw=0, zorder=0); ax.axhspan(-1.2, 0, color='#f6f6f6', lw=0, zorder=0)
    ax.plot(z, 2 * z - 1, color=BLUE, lw=1.4, label='no appeal margin'); ax.plot(z, 2 * z - 1 - 0.3, color=PURPLE, lw=1.2, ls='--', label='with appeal margin η')
    ax.axhline(0, color=INK, lw=0.5)
    for z0, col, lab_, dy in ((0.49, INK, 'minimizer at 0.49:\nincumbent kept', -0.22), (0.51, ORANGE, 'minimizer at 0.51:\nchallenger applied', 0.24)):
        ax.plot(z0, 2 * z0 - 1, 'o', color=col, ms=4.2, zorder=5)
    ax.annotate('minimizer at 0.51:\nchallenger applied', (0.51, 0.03), (0.2, 0.32), fontsize=5.8, color=ORANGE, ha='center', arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=0.7, mutation_scale=6))
    ax.annotate('minimizer at 0.49:\nincumbent kept', (0.49, -0.03), (0.15, -0.3), fontsize=5.8, color=INK, ha='center', arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.7, mutation_scale=6))
    ax.plot([0.65, 0.65], [0, -0.0], color=PURPLE); ax.annotate('', (0.65, -0.86), (0.5, -0.86), arrowprops=dict(arrowstyle='<->', color=PURPLE, lw=0.7))
    ax.plot([0.5, 0.5], [-0.92, 0], color=MUTE, lw=0.5, ls=':'); ax.plot([0.65, 0.65], [-0.92, 0], color=PURPLE, lw=0.5, ls=':')
    ax.text(0.575, -0.98, 'η / (2cd²)', fontsize=5.8, color=PURPLE, ha='center', va='top')
    ax.text(0.98, 1.1, 'challenger applied', fontsize=5.8, color=BLUE, ha='right', va='top'); ax.text(0.98, -0.72, 'incumbent kept', fontsize=5.8, color=MUTE, ha='right', va='top')
    ax.set_xlim(0, 1); ax.set_ylim(-1.2, 1.2); ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(['0\nincumbent', '0.25', '0.5', '0.75', '1\nchallenger'])
    ax.set_xlabel('Position of the cost minimizer'); ax.set_ylabel('Decision margin of the audit\n(units of cd²)', fontsize=6.5); ax.legend(loc='upper left', fontsize=5.8); panel(ax, 'a', -0.17, 1.03)
    ax = axs[1]; bins = [b for b in B['bins_x'] if b['n'] >= 20]; xs = [np.sqrt(max(b['lo'], 0.0625) * min(b['hi'], 16)) for b in bins]; fr = [b['flip'] for b in bins]; nn = np.array([b['n'] for b in bins])
    bd = [b for b in BD['bins'] if b['n'] >= 5]; ax.plot([np.sqrt(max(b['lo'], 0.0625) * min(b['hi'], 16)) for b in bd], [1 - b['agree'] for b in bd], '-o', color=GREEN, mfc='white', ms=4, lw=0.8, zorder=2, label='development episodes')
    ax.plot(xs, fr, '-', color=GREEN, lw=1.0, zorder=2); ax.scatter(xs, fr, s=12 + 22 * np.log10(nn), color=GREEN, zorder=3, edgecolor='white', linewidth=0.6, label='test episodes')
    for x_, f_, n_ in zip(xs, fr, nn):
        ax.text(x_, f_ + 0.07, f'{n_:,}', fontsize=5.2, ha='center', color=MUTE)
    ax.axhline(0.5, color=MUTE, lw=0.4, ls=':'); ax.set_xscale('log'); ax.set_ylim(0, 1.05); ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4, 8]); ax.set_xticklabels(['0.1', '0.25', '0.5', '1', '2', '4', '8'])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xlabel('Evidence error relative to the dispute,  x = κ|δ| / d'); ax.legend(loc='upper left', fontsize=5.8)
    ax.set_ylabel('Share of verdicts reversed\nby the sensor fault'); ax.text(0.98, 0.04, 'numbers: appeals per bin (test)', transform=ax.transAxes, fontsize=5.6, color=MUTE, ha='right'); panel(ax, 'b', -0.2, 1.03)
    ax = axs[2]; vals = [B['flip_given_pred'], B['flip_given_notpred']]; sh = [B['share_pred'], 1 - B['share_pred']]
    ax.bar([0, 1], vals, width=0.62, color=[ORANGE, '#bdbdbd'], zorder=2)
    for i_, (v_, s_) in enumerate(zip(vals, sh)):
        ax.text(i_, v_ + 0.03, f'{100 * v_:.0f}%' if v_ < 0.99 else f'{100 * v_:.1f}%', ha='center', fontsize=6.5, fontweight='bold'); ax.text(i_, 0.04, f'{100 * s_:.0f}% of\nappeals', ha='center', fontsize=5.4, color='white' if i_ == 0 else INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['reversal\npredicted', 'no reversal\npredicted'], fontsize=6); ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.5, 1]); ax.set_ylabel('Share of verdicts actually reversed'); ax.set_xlim(-0.6, 1.6)
    ax.set_xlabel('First-order margin condition'); panel(ax, 'c', -0.42, 1.03)
    save(fig, 'csm_trust')


# --------------------------------------------------------------------------------------------- forms of government
from matplotlib.patches import Circle, Ellipse, Arc, Wedge
SEATC = [BLUE, ORANGE, GREEN, PURPLE, YELLOW]
GREY = '#7a7a7a'
PARCH, PARCH_EC, BROWN = '#f6eedb', '#d9c7a0', '#7a5a1e'
SERIF = 'Liberation Serif'


# --------------------------------------------------------------------------------------------- photographs (third party)
# The originals in figs/photos/ are never modified. Each photograph is shown in full: converted to sRGB, scaled to its printed
# size at PHOTO_DPI (never enlarged), and placed without cropping, retouching, or lettering on it; all labels lie outside the
# image. Credits and licenses: figs/photos/PHOTO_CREDITS.md.
import io
from PIL import Image, ImageCms
Image.MAX_IMAGE_PIXELS = 150_000_000                            # the largest original (NASA) has 1.01e8 pixels
PHOTOS = OUT + 'photos/'
PRINT_SCALE = TEXTW_MM / 186.0                                   # figures drawn 186 mm wide are printed at \textwidth
PHOTO_DPI = 450                                                  # at the printed size; IEEE asks for at least 300
_PLACED = []
_INTENT = getattr(getattr(ImageCms, 'Intent', None), 'RELATIVE_COLORIMETRIC', 1)


def _photo_size(fname):
    with Image.open(PHOTOS + fname) as im:
        return im.width, im.height


def _photo_array(fname, w_print_mm):
    im = Image.open(PHOTOS + fname); im.load()
    icc = im.info.get('icc_profile')
    im = im.convert('RGB')
    if icc:                                                      # Adobe RGB originals are converted; sRGB ones are unchanged
        im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile('sRGB'),
                                       renderingIntent=_INTENT, outputMode='RGB')
    pw = int(round(w_print_mm / 25.4 * PHOTO_DPI))
    if pw < im.width:                                            # downscaled to the print resolution, never enlarged
        im = im.resize((pw, max(1, int(round(pw * im.height / im.width)))), Image.Resampling.LANCZOS)
    return np.asarray(im)


def _photo(ax, fname, box, fig_name, align='cc', scale=PRINT_SCALE, z=4, keyline=PARCH_EC):
    """Draws the full frame of a photograph fitted inside box = (x, y, w, h) in drawing millimetres and returns its extent
    (x0, y0, w, h). align: horizontal l/c/r, then vertical b/c/t. The keyline is drawn just outside the image."""
    x, y, bw, bh = box
    pw0, ph0 = _photo_size(fname); asp = pw0 / ph0
    w, h = (bh * asp, bh) if bw / bh > asp else (bw, bw / asp)
    arr = _photo_array(fname, w * scale)
    h = w * arr.shape[0] / arr.shape[1]                          # the exact aspect of the scaled pixels
    x0 = x + {'l': 0.0, 'c': (bw - w) / 2, 'r': bw - w}[align[0]]
    y0 = y + {'b': 0.0, 'c': (bh - h) / 2, 't': bh - h}[align[1]]
    ax.set_autoscale_on(False)
    ax.imshow(arr, extent=(x0, x0 + w, y0, y0 + h), interpolation='none', aspect='auto', zorder=z)
    if keyline:
        g = 0.2
        ax.add_patch(Rectangle((x0 - g, y0 - g), w + 2 * g, h + 2 * g, fc='none', ec=keyline, lw=0.4, zorder=z))
    _PLACED.append(dict(figure=fig_name, file=fname, original_px=[pw0, ph0], placed_px=[int(arr.shape[1]), int(arr.shape[0])],
                        print_mm=[round(w * scale, 2), round(h * scale, 2)], dpi=int(round(arr.shape[1] / (w * scale / 25.4)))))
    return x0, y0, w, h


def _log_photos(name):
    """Records the printed size and the effective resolution of every photograph of a figure in figs/photos/placement.json."""
    path = PHOTOS + 'placement.json'
    log = json.load(open(path)) if os.path.exists(path) else {}
    log[name] = [p for p in _PLACED if p['figure'] == name]
    json.dump(dict(sorted(log.items())), open(path, 'w'), indent=1, ensure_ascii=False)


def _wrap(fig, text, maxw, **kw):
    """Greedy word wrap of text to the width maxw in millimetres, measured with the renderer."""
    rend = fig.canvas.get_renderer()

    def width(s):
        t = fig.text(0, 0, s, **kw); bb = t.get_window_extent(renderer=rend); t.remove()
        return bb.width / fig.dpi * 25.4
    out = []
    for seg in text.split('\n'):                                 # explicit line breaks are kept
        lines, cur = [], ''
        for wd in seg.split(' '):                                # a no-break space (U+00A0) keeps two words together
            cand = (cur + ' ' + wd).strip()
            if not cur or width(cand) <= maxw:
                cur = cand
            else:
                lines.append(cur); cur = wd
        out += lines + ([cur] if cur else [])
    return [ln.replace('\u00a0', ' ') for ln in out]


def _icon(ax, kind, cx, cy, s, col, z=6):
    """Small pictograms drawn in data units (mm); s is the icon size."""
    P = lambda pts: [(cx + s * x, cy + s * y) for x, y in pts]
    kw = dict(zorder=z)
    if kind == 'crown':
        ax.add_patch(Polygon(P([(-.45, -.22), (-.45, .22), (-.22, -.02), (0, .32), (.22, -.02), (.45, .22), (.45, -.22)]), closed=True, fc=col, ec='none', **kw))
        ax.add_patch(Rectangle((cx - .47 * s, cy - .36 * s), .94 * s, .1 * s, fc=col, ec='none', **kw))
        for x, y in ((-.45, .22), (0, .32), (.45, .22)):
            ax.add_patch(Circle((cx + s * x, cy + s * y), .06 * s, fc=col, ec='none', **kw))
    elif kind == 'temple':
        ax.add_patch(Polygon(P([(-.5, .16), (0, .42), (.5, .16)]), closed=True, fc=col, ec='none', **kw))
        ax.add_patch(Rectangle((cx - .47 * s, cy + .07 * s), .94 * s, .07 * s, fc=col, ec='none', **kw))
        for x in (-.36, -.12, .12, .36):
            ax.add_patch(Rectangle((cx + (x - .05) * s, cy - .3 * s), .1 * s, .35 * s, fc=col, ec='none', **kw))
        ax.add_patch(Rectangle((cx - .5 * s, cy - .4 * s), s, .08 * s, fc=col, ec='none', **kw))
        ax.add_patch(Rectangle((cx - .56 * s, cy - .5 * s), 1.12 * s, .08 * s, fc=col, ec='none', **kw))
    elif kind == 'post':
        ax.add_patch(Rectangle((cx - .18 * s, cy - .48 * s), .07 * s, .95 * s, fc=col, ec='none', **kw))
        for i in range(4):
            for j in range(2):
                ax.add_patch(Rectangle((cx + (-.11 + .13 * i) * s, cy + (.12 + .14 * j) * s), .13 * s, .14 * s, fc=col if (i + j) % 2 == 0 else 'white', ec=col, lw=.3, **kw))
        ax.plot([cx - .5 * s, cx + .5 * s], [cy - .48 * s] * 2, color=col, lw=.8, zorder=z)
        ax.text(cx + .2 * s, cy - .2 * s, '1st', fontsize=4.4, color=col, ha='center', va='center', fontweight='bold', zorder=z)
    elif kind == 'meet':
        for sg in (-1, 1):
            ax.add_patch(FancyArrowPatch((cx + sg * .5 * s, cy), (cx + sg * .1 * s, cy), arrowstyle='-|>', mutation_scale=5, lw=1.1, color=col, zorder=z, shrinkA=0, shrinkB=0))
        ax.plot([cx, cx], [cy - .3 * s, cy + .3 * s], color=col, lw=.8, zorder=z)
    elif kind == 'laurel':
        for angs in (np.linspace(255, 135, 6), np.linspace(285, 405, 6)):
            for t in angs:
                th = np.radians(t); x, y = .36 * np.cos(th), .36 * np.sin(th) + .02
                ax.add_patch(Ellipse((cx + s * x, cy + s * y), .24 * s, .1 * s, angle=np.degrees(th) + 90 + (25 if t > 270 else -25), fc=col, ec='none', **kw))
        ax.plot(cx, cy + .02 * s, marker='*', ms=4.6, color=col, mec='none', zorder=z)
    elif kind == 'gear':
        n = 8; th = np.linspace(0, 2 * np.pi, 4 * n, endpoint=False); r = np.where((np.arange(4 * n) // 2) % 2 == 0, .46, .34)
        ax.add_patch(Polygon([(cx + s * ri * np.cos(t), cy + s * ri * np.sin(t)) for ri, t in zip(r, th)], closed=True, fc=col, ec='none', **kw))
        ax.add_patch(Circle((cx, cy), .14 * s, fc='white', ec='none', zorder=z + 1))
    elif kind == 'cycle':
        for a0, a1 in ((20, 160), (200, 340)):
            ax.add_patch(Arc((cx, cy), .8 * s, .8 * s, theta1=a0, theta2=a1, color=col, lw=1.2, zorder=z))
            th = np.radians(a1); px, py = cx + .4 * s * np.cos(th), cy + .4 * s * np.sin(th)
            tx, ty = -np.sin(th), np.cos(th); nx, ny = np.cos(th), np.sin(th); hl, hw = .2 * s, .12 * s
            ax.add_patch(Polygon([(px + tx * hl, py + ty * hl), (px + nx * hw, py + ny * hw), (px - nx * hw, py - ny * hw)], closed=True, fc=col, ec='none', **kw))
    elif kind == 'scales':
        ax.plot([cx, cx], [cy - .42 * s, cy + .36 * s], color=col, lw=1.0, zorder=z)
        ax.plot([cx - .24 * s, cx + .24 * s], [cy - .44 * s] * 2, color=col, lw=1.2, zorder=z)
        ax.plot([cx - .42 * s, cx + .42 * s], [cy + .28 * s] * 2, color=col, lw=1.0, zorder=z)
        ax.add_patch(Circle((cx, cy + .38 * s), .05 * s, fc=col, ec='none', **kw))
        for sg in (-1, 1):
            hx = cx + sg * .42 * s
            ax.plot([hx, hx - .16 * s], [cy + .28 * s, cy - .08 * s], color=col, lw=.6, zorder=z); ax.plot([hx, hx + .16 * s], [cy + .28 * s, cy - .08 * s], color=col, lw=.6, zorder=z)
            ax.add_patch(Wedge((hx, cy - .08 * s), .18 * s, 180, 360, fc=col, ec='none', **kw))
    elif kind == 'venn':
        for k, (x, y) in enumerate(((-.17, .1), (.17, .1), (0, -.17))):
            ax.add_patch(Circle((cx + s * x, cy + s * y), .27 * s, fc=col, ec=col, alpha=.35, lw=.8, zorder=z))
            ax.add_patch(Circle((cx + s * x, cy + s * y), .27 * s, fc='none', ec=col, lw=.8, zorder=z))
    elif kind == 'scroll':
        ax.add_patch(Rectangle((cx - .3 * s, cy - .36 * s), .6 * s, .72 * s, fc='white', ec=col, lw=.8, zorder=z))
        for y in (.36, -.36):
            ax.add_patch(Ellipse((cx, cy + y * s), .76 * s, .14 * s, fc=col, ec='none', zorder=z + 1))
        for y in (.17, .04, -.09, -.22):
            ax.plot([cx - .2 * s, cx + .2 * s], [cy + y * s] * 2, color=col, lw=.5, zorder=z + 1)
    elif kind == 'ballot':
        ax.add_patch(Rectangle((cx - .4 * s, cy - .42 * s), .8 * s, .55 * s, fc=col, ec='none', **kw))
        ax.add_patch(Rectangle((cx - .17 * s, cy + .1 * s), .34 * s, .4 * s, fc='white', ec=col, lw=.6, zorder=z - 1))
        ax.plot([cx - .2 * s, cx + .2 * s], [cy + .13 * s] * 2, color='white', lw=1.0, zorder=z + 1)
        ax.plot([cx - .07 * s, cx - .02 * s, cx + .1 * s], [cy + .33 * s, cy + .27 * s, cy + .42 * s], color=col, lw=.7, zorder=z)
    elif kind == 'lens':
        ax.add_patch(Circle((cx - .1 * s, cy + .1 * s), .26 * s, fc='white', ec=col, lw=1.2, zorder=z))
        ax.plot([cx + .09 * s, cx + .4 * s], [cy - .09 * s, cy - .4 * s], color=col, lw=2.0, solid_capstyle='round', zorder=z)
    elif kind == 'card':
        ax.add_patch(Polygon(P([(-.3, -.38), (.12, -.44), (.26, .4), (-.16, .46)]), closed=True, fc='#c0392b', ec='none', **kw))
    elif kind == 'shield':
        ax.add_patch(Polygon(P([(-.36, .38), (.36, .38), (.36, .02), (0, -.44), (-.36, .02)]), closed=True, fc=col, ec='none', **kw))
        ax.plot([cx - .15 * s, cx - .03 * s, cx + .18 * s], [cy + .02 * s, cy - .12 * s, cy + .2 * s], color='white', lw=1.1, zorder=z + 1)


# --------------------------------------------------------------------------------------------- the parliament of the poster (anonymous seat figures)
GOLD, FACE = '#c99a2e', '#fffdf6'
PT = 72 / 25.4      # points per millimetre


def _person(ax, cx, cy, s, col, z=6, ec='none', lw=0.0, base=0.0):
    """Bust silhouette of height about 0.9 s centred near (cx, cy); 'base' extends the body downward (for frames that crop it)."""
    hx, hy, hr = cx, cy + 0.23 * s, 0.2 * s
    r, yc = 0.42 * s, cy - 0.45 * s; t = np.linspace(np.pi, 0, 41)
    ax.add_patch(Polygon([(cx + r * np.cos(a), yc + r * np.sin(a)) for a in t] + [(cx + r, yc - base * s), (cx - r, yc - base * s)], closed=True, fc=col, ec=ec, lw=lw, zorder=z))
    ax.add_patch(Rectangle((cx - 0.065 * s, cy - 0.1 * s), 0.13 * s, 0.2 * s, fc=col, ec='none', zorder=z))
    ax.add_patch(Circle((hx, hy), hr, fc=col, ec=ec, lw=lw, zorder=z))
    return hx, hy, hr


def _picture(ax, cx, cy, w, h, col=BROWN, z=6):
    """Pictogram of a photograph (frame, hill, and sun), used in the key of Figure 3."""
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc='white', ec=col, lw=0.6, zorder=z))
    ax.add_patch(Polygon([(cx - 0.42 * w, cy - 0.36 * h), (cx - 0.12 * w, cy + 0.12 * h), (cx + 0.06 * w, cy - 0.1 * h),
                          (cx + 0.2 * w, cy + 0.04 * h), (cx + 0.42 * w, cy - 0.36 * h)], closed=True, fc=col, ec='none', zorder=z))
    ax.add_patch(Circle((cx + 0.24 * w, cy + 0.24 * h), 0.11 * h, fc=col, ec='none', zorder=z))


# --------------------------------------------------------------------------------------------- Figure 3: nine forms of government
CARD_H = 50.5        # card height (drawing mm; the figure is drawn 186 mm wide and printed at \textwidth)
BAND_H = 14.6        # tinted band: origin of the name, historical example, photograph
FS_BAND, DY_BAND = 5.8, 2.45
SEAT0, SEAT_DY = 24.6, 3.9                 # the five seats of a card, top to bottom
YM = SEAT0 - 2 * SEAT_DY                   # vertical centre of the pictogram row inside a card


def _card(ax, x0, y0, name, sub, fam, ratio, photo, ety, example, note='', star=False, w=56.0, h=CARD_H):
    fig = ax.figure
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle='round,pad=0,rounding_size=1.6', fc='white', ec=fam, lw=1.0, zorder=2))
    ax.add_patch(FancyBboxPatch((x0, y0 + h - 6.5), w, 6.5, boxstyle='round,pad=0,rounding_size=1.6', fc=fam, ec=fam, lw=1.0, zorder=3))
    ax.add_patch(Rectangle((x0, y0 + h - 6.5), w, 2.5, fc=fam, ec='none', zorder=3))
    ax.text(x0 + 2.5, y0 + h - 3.3, name.upper(), color='white', fontsize=7.0, fontweight='bold', va='center', zorder=4)
    if star:
        ax.plot(x0 + w - 4, y0 + h - 3.3, marker='*', color='#ffd24a', ms=9, mec='white', mew=0.4, zorder=5)
        ax.text(x0 + w - 2.5, y0 + 6.4, 'lowest error', fontsize=5.5, color=fam, ha='right', va='center', style='italic', zorder=5)
    # tinted band: the origin of the name on top, then a photograph with the historical example beside it
    yb1 = y0 + h - 6.5; yb0 = yb1 - BAND_H
    ax.add_patch(Rectangle((x0 + 0.5, yb0), w - 1.0, BAND_H, fc=PARCH, ec='none', zorder=3))
    ax.plot([x0 + 0.5, x0 + w - 0.5], [yb0, yb0], color=PARCH_EC, lw=0.6, zorder=3)
    fk = dict(fontsize=FS_BAND, family=SERIF)
    y = yb1 - 1.95
    for ln in _wrap(fig, ety, w - 4.4, style='italic', **fk):
        ax.text(x0 + 2.2, y, ln, style='italic', color=BROWN, va='center', ha='left', zorder=5, **fk); y -= DY_BAND
    top, bot = y + DY_BAND - 1.6, yb0 + 0.8; ah = top - bot
    pw0, ph0 = _photo_size(photo)
    for pmax in (17.5, 16.0, 14.5, 13.0, 11.5, 10.0):              # widest photograph that leaves room for the example
        pw = min(pmax, ah * pw0 / ph0)
        tx = x0 + 2.0 + pw + 1.8
        lines = _wrap(fig, example, x0 + w - 1.6 - tx, **fk)
        if (len(lines) - 1) * DY_BAND + 2.0 <= ah:
            break
    _photo(ax, photo, (x0 + 2.0, bot, pw, ah), 'csm_regimes', align='lc', z=5)
    yc = bot + ah / 2
    for i, ln in enumerate(lines):
        ax.text(tx, yc + (len(lines) - 1) / 2 * DY_BAND - i * DY_BAND, ln, color=INK, va='center', ha='left', zorder=5, **fk)
    ax.text(x0 + w / 2, yb0 - 1.95, sub, color=MUTE, fontsize=5.8, style='italic', ha='center', va='center', zorder=4)
    # error track (log scale 0.35 ... 7)
    xa, xb, yt = x0 + 5, x0 + 37, y0 + 3.3
    f = lambda r: xa + (np.log(r) - np.log(0.35)) / (np.log(7) - np.log(0.35)) * (xb - xa)
    ax.plot([xa, xb], [yt, yt], color='#d9d9d9', lw=2.2, solid_capstyle='round', zorder=3)
    ax.plot([f(1), f(1)], [yt - 1.3, yt + 1.3], color=INK, lw=0.6, zorder=4)
    ax.plot([f(1), f(ratio)], [yt, yt], color=fam, lw=2.2, solid_capstyle='butt', zorder=4)
    ax.plot(f(ratio), yt, 'o', color=fam, ms=4.6, mec='white', mew=0.6, zorder=5)
    ax.text(x0 + w - 2.5, yt - 0.2, f'{ratio:.2f}×' + note, fontsize=8.5, fontweight='bold', color=fam, ha='right', va='center', zorder=4)
    return x0, y0


def _seats(ax, x0, y0, active=(1, 1, 1, 1, 1), ring=None):
    ys = [y0 + SEAT0 - SEAT_DY * i for i in range(5)]
    for i, y in enumerate(ys):
        on = active[i]
        ax.plot(x0 + 6.5, y, 'o', ms=6.0, color=SEATC[i] if on else '#e3e3e3', mec=INK if ring == i else ('white' if on else '#cfcfcf'), mew=1.1 if ring == i else 0.5, zorder=5)
    return ys


def _plant(ax, x0, y0, w=56.0):
    ax.add_patch(FancyBboxPatch((x0 + w - 9.0, y0 + YM - 3.2), 6.5, 6.4, boxstyle='round,pad=0,rounding_size=0.8', fc='#3a3a3a', ec='none', zorder=4))
    ax.text(x0 + w - 5.75, y0 + YM, 'plant', color='white', fontsize=5.0, ha='center', va='center', zorder=5)
    return x0 + w - 9.0


def _ballot(ax, x, y, label='vote'):
    ax.add_patch(FancyBboxPatch((x - 3.6, y - 3.4), 7.2, 6.8, boxstyle='round,pad=0,rounding_size=0.6', fc='#f3f3f3', ec=INK, lw=0.7, zorder=4))
    ax.plot([x - 1.8, x + 1.8], [y + 2.2, y + 2.2], color=INK, lw=1.0, zorder=5); ax.text(x, y - 0.6, label, fontsize=5.2, ha='center', va='center', zorder=5)


def _court(ax, x, y, label='court'):
    ax.add_patch(Polygon([(x - 4.4, y), (x, y + 4.0), (x + 4.4, y), (x, y - 4.0)], closed=True, fc='#fff3cf', ec=INK, lw=0.7, zorder=4))
    ax.text(x, y, label, fontsize=5.0, ha='center', va='center', zorder=5)


def _a(ax, p, q, color=INK, lw=0.7, ls='-', rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=5.5, lw=lw, color=color, ls=ls, zorder=3, shrinkA=0, shrinkB=0, connectionstyle=f'arc3,rad={rad}'))


# photograph, origin of the name, historical example; sources of the texts in "A Political Dictionary for Control Engineers",
# of the photographs in figs/photos/PHOTO_CREDITS.md
PORTRAIT = {
    'autocracy': ('p04_winter_palace_shiva.jpg', 'Greek autokráteia, ‘rule by oneself’',
                  'Catherine II of Russia was styled, in 1762, ‘Empress and Autocrat of all the Russias’'),
    'democracy': ('p01_pnyx_bema.jpg', 'Greek dēmokratía, ‘popular government’',
                  'Athens, c. 594 BCE: the assembly of male citizens has final control of policy'),
    'plurality': ('p05_westminster_colin.jpg', 'Late Latin plūrālitās, ‘the plural number’',
                  'Most votes wins, majority or not: first past the post elects the UK House of Commons'),
    'compromise': ('p06_independence_hall.jpg', 'Latin comprōmissum, a joint promise\nto abide by an arbiter’s decision',
                   'Connecticut Compromise, 1787: one house by population, one with equal votes per state'),
    'meritocracy': ('p07_exam_cells_nanjing.jpg', 'Latin meritum, ‘what one deserves’',
                    'Popularized by Michael Young, 1958. Imperial China chose officials by competitive examination until 1905'),
    'technocracy': ('p08_apollo_mocr_nasa.jpg', 'Greek tékhnē, ‘art, skill, craft’',
                    'Coined in 1919 by the Berkeley engineer W. H. Smyth for government by technical experts'),
    'rotation': ('p09_allotment_plates_livius.jpg', 'Latin rotāre, ‘to turn’, from rota, ‘wheel’',
                 'Athens chose most officials by lot, which kept a regular turnover of officeholders'),
    'constitution': ('p03_supreme_court_loc.jpg', 'Latin cōnstitūtiō, ‘act of settling’',
                     'Marbury v. Madison, 1803: the US Supreme Court first declares an act of Congress unconstitutional'),
    'mixed': ('p10_curia_julia.jpg', 'Greek aristokratía, ‘rule of the best’',
              'Polybius credited Rome’s stability to a constitution mixing kingship, aristocracy, and democracy'),
}


def regimes():
    T = json.load(open(RES + 'summary.json'))['table']; v = T['student/vote']['pooled']['gm']; rel = lambda r: T[f'student/{r}']['pooled']['gm'] / v
    W, H = 186.0, 193.5; gap = 2.8
    fig = plt.figure(figsize=(W * MM, H * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    ax.add_patch(FancyBboxPatch((1.5, 11.0), W - 3, H - 12.5, boxstyle='round,pad=0,rounding_size=3', fc='#eef8f3', ec=GREEN, lw=1.4, zorder=0))
    _icon(ax, 'scroll', W / 2 - 20.5, H - 6.2, 6.0, GREEN)
    ax.text(W / 2, H - 6.2, 'BILL OF RIGHTS', fontsize=9.0, fontweight='bold', color=GREEN, ha='center', va='center')
    ax.text(W / 2, H - 11.2, 'England 1689, United States 1791: certain subjects placed ‘beyond the reach of majorities and officials’ (US Supreme Court, 1943)',
            fontsize=6.5, family=SERIF, style='italic', color=BROWN, ha='center', va='center')
    ax.text(W / 2, H - 15.0, 'In the loop: the position and velocity limits bind every form of government through the admission check and certified backup of Theorem 1,',
            fontsize=6.2, color=GREEN, ha='center', va='center')
    ax.text(W / 2, H - 18.4, 'guaranteed under the declared model of the plant and the sensors, and observed but not proved outside it',
            fontsize=6.2, color=GREEN, ha='center', va='center')
    xs = [5.0, 65.0, 125.0]; yr = [14.0 + 2 * (CARD_H + gap), 14.0 + CARD_H + gap, 14.0]
    wts = [2.0, 0.45, 0.55, 1.0, 0.8]
    mid = lambda x0: x0 + 27.0
    # row 1 ------------------------------------------------------------------
    x0, y0 = _card(ax, xs[0], yr[0], 'Autocracy', 'one controller commands', PURPLE, rel('dictator'), *PORTRAIT['autocracy'], note='†')
    ys = _seats(ax, x0, y0, active=(1, 0, 0, 0, 0), ring=0); xp = _plant(ax, x0, y0)
    _icon(ax, 'crown', x0 + 6.5, ys[0] + 3.1, 3.4, YELLOW)
    _a(ax, (x0 + 9, ys[0]), (xp, y0 + YM + 1), lw=1.2, rad=-0.12); ax.text(mid(x0), y0 + 11.4, 'the other seats\nare not heard', fontsize=5.4, color=MUTE, ha='center', va='center')
    x0, y0 = _card(ax, xs[1], yr[0], 'Direct democracy', 'equal vote on the proposals', GREY, rel('vote'), *PORTRAIT['democracy'])
    ys = _seats(ax, x0, y0); xp = _plant(ax, x0, y0); _ballot(ax, mid(x0), y0 + YM)
    for y in ys:
        _a(ax, (x0 + 9, y), (mid(x0) - 3.6, y0 + YM + 0.25 * (y - y0 - YM)))
    _a(ax, (mid(x0) + 3.6, y0 + YM), (xp, y0 + YM), lw=1.2); ax.text(mid(x0) + 1, y0 + 6.5, 'one seat, one vote', fontsize=5.4, color=MUTE, ha='center')
    x0, y0 = _card(ax, xs[2], yr[0], 'Plurality rule', 'first choices only', GREY, rel('plurality'), *PORTRAIT['plurality'])
    ys = _seats(ax, x0, y0); xp = _plant(ax, x0, y0); _ballot(ax, mid(x0) + 4, y0 + YM, 'tie')
    for i, y in enumerate(ys):
        ax.add_patch(Rectangle((x0 + 12.5, y - 1.1), 2.2, 2.2, fc=SEATC[i], ec='white', lw=0.4, zorder=4)); _a(ax, (x0 + 9, y), (x0 + 12.3, y), lw=0.6)
        ax.plot([x0 + 14.9, mid(x0) + 0.4], [y, y0 + YM + 0.25 * (y - y0 - YM)], color='#bdbdbd', lw=0.6, zorder=3)
    _a(ax, (mid(x0) + 7.6, y0 + YM), (xp, y0 + YM), lw=1.2); ax.text(mid(x0) + 2.5, y0 + 6.9, 'every seat votes for itself;\nthe tie-break decides', fontsize=5.4, color=MUTE, ha='center', va='center')
    # row 2 ------------------------------------------------------------------
    x0, y0 = _card(ax, xs[0], yr[1], 'Compromise', 'mean of the proposals', GREY, rel('mean'), *PORTRAIT['compromise'])
    ys = _seats(ax, x0, y0); xp = _plant(ax, x0, y0)
    ax.plot(mid(x0), y0 + YM, 'o', ms=15, color='#f3f3f3', mec=INK, mew=0.7, zorder=4); ax.text(mid(x0), y0 + YM, 'mean', fontsize=4.8, ha='center', va='center', zorder=5)
    for y in ys:
        _a(ax, (x0 + 9, y), (mid(x0) - 3.4, y0 + YM + 0.22 * (y - y0 - YM)))
    _a(ax, (mid(x0) + 3.4, y0 + YM), (xp, y0 + YM), lw=1.2); ax.text(mid(x0) + 1, y0 + 6.5, 'one extreme seat moves the mean', fontsize=5.4, color=MUTE, ha='center')
    x0, y0 = _card(ax, xs[1], yr[1], 'Meritocracy', 'votes weighted by record', ORANGE, rel('republic'), *PORTRAIT['meritocracy'])
    ys = _seats(ax, x0, y0); xp = _plant(ax, x0, y0); _ballot(ax, mid(x0), y0 + YM)
    for y, w_ in zip(ys, wts):
        _a(ax, (x0 + 9, y), (mid(x0) - 3.6, y0 + YM + 0.25 * (y - y0 - YM)), lw=w_)
    _a(ax, (mid(x0) + 3.6, y0 + YM), (xp, y0 + YM), lw=1.2); ax.text(mid(x0) + 1, y0 + 6.5, 'a trusted seat counts for more', fontsize=5.4, color=MUTE, ha='center')
    x0, y0 = _card(ax, xs[2], yr[1], 'Technocracy', 'the model commands', GREEN, rel('minimax'), *PORTRAIT['technocracy'])
    ys = _seats(ax, x0, y0, active=(0, 0, 0, 0, 0)); xp = _plant(ax, x0, y0); _court(ax, mid(x0), y0 + YM, 'model')
    _a(ax, (mid(x0) + 4.4, y0 + YM), (xp, y0 + YM), lw=1.2); ax.text(mid(x0) - 2, y0 + 7.2, 'no seat is heard; the worst-case\nmodel issues the command', fontsize=5.4, color=MUTE, ha='center', va='center')
    # row 3 ------------------------------------------------------------------
    x0, y0 = _card(ax, xs[0], yr[2], 'Rotating office', 'whoever wins a hearing rules', GREEN, rel('switch_matched'), *PORTRAIT['rotation'])
    ys = _seats(ax, x0, y0, ring=1); xp = _plant(ax, x0, y0); _court(ax, mid(x0) + 2, y0 + YM)
    _a(ax, (x0 + 9, ys[1]), (mid(x0) - 2.4, y0 + YM + 1), lw=1.2, rad=-0.1); _a(ax, (x0 + 9, ys[3]), (mid(x0) - 2.4, y0 + YM - 1), ls=(0, (2.5, 1.5)), rad=0.1)
    ax.add_patch(FancyArrowPatch((x0 + 3.4, ys[4] + 1), (x0 + 3.4, ys[0] - 1), arrowstyle='-|>', mutation_scale=5.5, lw=0.7, color=MUTE, connectionstyle='arc3,rad=-0.3', zorder=3))
    _a(ax, (mid(x0) + 6.4, y0 + YM), (xp, y0 + YM), lw=1.2); ax.text(mid(x0) - 2, y0 + 7.2, 'the ruler keeps office until\na challenger wins', fontsize=5.4, color=MUTE, ha='center', va='center')
    for k, (key, nm, sub, r_, wl, st) in enumerate((('constitution', 'Constitutional democracy', 'equal vote, then one appeal', 'appeal', [0.7] * 5, False),
                                                    ('mixed', 'Constitutional meritocracy', 'weighted vote, then one appeal', 'republic_appeal', wts, True))):
        x0, y0 = _card(ax, xs[1 + k], yr[2], nm, sub, BLUE, rel(r_), *PORTRAIT[key], star=st)
        ys = _seats(ax, x0, y0); xp = _plant(ax, x0, y0); yc = y0 + YM + 1.5
        _ballot(ax, x0 + 21.5, yc); _court(ax, x0 + 36.0, yc)
        for i, (y, w_) in enumerate(zip(ys, wl)):
            if i != 4:
                _a(ax, (x0 + 9, y), (x0 + 17.9, yc + 0.25 * (y - yc)), lw=w_)
        _a(ax, (x0 + 25.1, yc), (x0 + 31.6, yc), lw=1.0); _a(ax, (x0 + 40.4, yc), (xp, y0 + YM + 0.6), lw=1.2)
        _a(ax, (x0 + 9, ys[4]), (x0 + 35.2, yc - 3.2), color=BLUE, ls=(0, (2.5, 1.5)), lw=0.9, rad=0.22)
        ax.text(x0 + 28.4, yc + 4.2, 'incumbent', fontsize=5.0, color=MUTE, ha='center'); ax.text(x0 + 22, y0 + 6.5, 'appeal by a losing seat', fontsize=5.4, color=BLUE, ha='center')
    # key
    yk = 5.6; ax.plot(8, yk, 'o', ms=6.2, color=BLUE, mec='white'); ax.text(11, yk, 'seat (one controller)', fontsize=6.0, va='center')
    _ballot(ax, 42, yk, ''); ax.text(47, yk, 'election', fontsize=6.0, va='center'); _court(ax, 64, yk, ''); ax.text(69.5, yk, 'court (model-based audit)', fontsize=6.0, va='center')
    ax.add_patch(Rectangle((99, yk - 3.0), 10.5, 6.0, fc=PARCH, ec=PARCH_EC, lw=0.5)); _picture(ax, 104.25, yk, 6.2, 4.2)
    ax.text(111.0, yk, 'origin of the name, historical\nexample, related photograph', fontsize=5.8, va='center', family=SERIF, color=BROWN, linespacing=1.1)
    ax.plot([136, 145], [yk, yk], color='#d9d9d9', lw=2.2, solid_capstyle='round'); ax.plot([140.5, 140.5], [yk - 1.3, yk + 1.3], color=INK, lw=0.6); ax.plot(138, yk, 'o', color=BLUE, ms=4.6, mec='white')
    ax.text(147, yk, 'error relative to direct democracy\n(first study, logarithmic scale;\nleft of the tick is better)', fontsize=5.6, va='center', linespacing=1.1)
    save(fig, 'csm_regimes')


# --------------------------------------------------------------------------------------------- first-page poster: politics and control
def poster():
    W, H = 186.0, 115.0; S = W / 2
    fig = plt.figure(figsize=(W * MM, H * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    NAVY = '#1f3b63'
    frame = FancyBboxPatch((1.0, 1.0), W - 2, H - 2, boxstyle='round,pad=0,rounding_size=3', fc='none', ec=INK, lw=0.8, zorder=20); ax.add_patch(frame)
    clip = FancyBboxPatch((1.0, 1.0), W - 2, H - 2, boxstyle='round,pad=0,rounding_size=3', fc='none', ec='none'); ax.add_patch(clip)
    for r_ in (Rectangle((0, 0), S, H, fc=PARCH, ec='none', zorder=0), Rectangle((S, 0), S, H, fc='#eaf2f9', ec='none', zorder=0)):
        ax.add_patch(r_); r_.set_clip_path(clip)
    for gx in np.arange(S + 4, W, 4):
        ln, = ax.plot([gx, gx], [0, H], color='#d3e2ef', lw=0.3, zorder=0); ln.set_clip_path(clip)
    for gy in np.arange(4, H, 4):
        ln, = ax.plot([S, W], [gy, gy], color='#d3e2ef', lw=0.3, zorder=0); ln.set_clip_path(clip)
    # headings of the two halves
    ax.text(6.5, 107.2, 'POLITICS', fontsize=12.5, family=SERIF, fontweight='bold', color=BROWN, va='center')
    ax.text(6.5, 101.4, 'Who should rule when the members\nof a group disagree?', fontsize=6.9, family=SERIF, style='italic', color=BROWN, va='center', linespacing=1.1)
    ax.text(W - 6.5, 107.2, 'CONTROL', fontsize=12.5, fontweight='bold', color=NAVY, va='center', ha='right')
    ax.text(W - 6.5, 101.4, 'Which of several redundant commands\nshould reach the actuator?', fontsize=6.9, style='italic', color=NAVY, va='center', ha='right', linespacing=1.1)
    # the parliament of five controllers
    cx, cy, rr = S, 72.4, 16.5
    ax.add_patch(Wedge((cx, cy), rr + 4.8, 0, 180, width=9.6, fc='white', ec='#bdbdbd', lw=0.6, alpha=0.85, zorder=2))
    for k, ang in enumerate((162, 126, 90, 54, 18)):
        th = np.radians(ang); _person(ax, cx + rr * np.cos(th), cy + rr * np.sin(th) + 0.2, 8.4, SEATC[k], z=4, ec='white', lw=0.8)
    ax.add_patch(FancyBboxPatch((cx - 10.5, cy - 0.6), 21, 6.8, boxstyle='round,pad=0,rounding_size=1.0', fc='#3a3a3a', ec='none', zorder=4))
    ax.text(cx, cy + 2.8, 'the plant: one axis', color='white', fontsize=6.6, fontweight='bold', ha='center', va='center', zorder=5)
    ax.text(cx, cy + rr + 8.2, 'a parliament of five controllers', fontsize=7.0, family=SERIF, style='italic', color=INK, ha='center', va='center')
    names = ['H∞', 'sliding mode', 'tube predictive', 'adaptive', 'disturbance observer']
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); inv = ax.transData.inverted()
    tw = []
    for n in names:
        t_ = ax.text(0, 0, n, fontsize=6.1); bb = t_.get_window_extent(renderer=rend); tw.append(inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0]); t_.remove()
    widths = [3.2 + t_w + 3.6 for t_w in tw]; x = cx - (sum(widths) - 3.6) / 2
    YLEG = 62.6
    for k, (n, wd) in enumerate(zip(names, widths)):
        ax.add_patch(Circle((x + 1.35, YLEG), 1.25, fc=SEATC[k], ec='white', lw=0.5, zorder=4)); ax.text(x + 3.2, YLEG, n, fontsize=6.1, va='center', zorder=4); x += wd
    # history on the left (each milestone with a photograph of a related place or document), results on the right
    hist = [('p01_pnyx_bema.jpg', 'Athens, c. 594 BCE', 'the assembly of male citizens gains final control of policy'),
            ('p02_bill_of_rights_nara.jpg', 'England 1689, United States 1791', 'bills of rights limit those in power'),
            ('p03_supreme_court_loc.jpg', 'Marbury v. Madison, 1803', 'the US Supreme Court first strikes down an act of Congress')]
    for k, (ph, a1, a2) in enumerate(hist):
        y = 91.9 - 11.0 * k
        _photo(ax, ph, (4.6, y - 5.0, 15.2, 10.0), 'csm_poster', z=3)
        ax.text(21.6, y + 1.5, a1, fontsize=6.9, family=SERIF, fontweight='bold', color=BROWN, va='center')
        ax.text(21.6, y - 1.75, a2, fontsize=6.1, family=SERIF, style='italic', color=INK, va='center')
    r_vote = float(str(V1['r_vote']).split()[0]); r_dec = float(str(V2['c2_R1_flex_vout_standalone']).split()[0]); p13 = str(V3['g1_pct_pool_vs_best']).split()[0]
    G1 = json.load(open(RES + 'gate1_summary.json'))['cells']
    gf = [100 * (1 - G1[f'flex/{f}']['gate']['ratio']) for f in ('seat', 'vout', 'vin')]          # gains on the flexible drive
    ls = [100 * (G1[f'servo/{f}']['gate']['ratio'] - 1) for f in ('none', 'qstep')]              # losses on the rigid servo
    n_f = sum(G1[f'{p}/{f}']['gate']['passed'] for p in ('servo', 'flex') for f in ('seat', 'vout', 'vin', 'qstep'))
    n_p = sum(G1[f'{p}/none']['gate']['passed'] for p in ('servo', 'flex'))
    # the primary outcome of the third study (criterion) is given the same prominence as the pooled gain
    res = [(f'×{r_vote:.2f}', BLUE, 93.0, ['a court halves the error of voting'], ['first study, sound evidence']),
           (f'×{r_dec:.1f}', ORANGE, 86.0, ['a court deceived by a sensor fault'], ['second study, against one controller']),
           (f'{n_f + n_p}/10', GREEN, 78.6, ['conditions meet the criterion, not all ten'], [f'third study: {n_f} of 8 with faults, {n_p} of 2 without']),
           (f'−{p13}%', GREEN, 70.6, ['error against the best single controller'],
            ['third study, pooled over conditions with faults', f'−{min(gf):.0f} to −{max(gf):.0f}%: flexible drive, controller or velocity faults',
             f'+{min(ls):.0f} to +{max(ls):.0f}%: rigid servo, no faults or encoder offset'])]
    for num, col, y, bold, lines in res:
        ax.text(131.5, y + 1.0, num, fontsize=12.5, fontweight='bold', color=col, ha='right', va='center')
        yy = y + 2.3
        for t_ in bold:
            ax.text(133.8, yy, t_, fontsize=6.4, fontweight='bold', color=INK, va='center'); yy -= 2.35
        for t_ in lines:
            ax.text(133.8, yy, t_, fontsize=5.8, color=MUTE, va='center'); yy -= 2.2
    # institution by institution
    rows = [('ballot', 'Election', 'the majority confers office', 'Rank-score vote', 'every controller ranks the proposed commands'),
            ('scales', 'Court of appeal', 'a losing party is heard on the evidence', 'Model-based audit', 'one losing command is scored on a plant model'),
            ('lens', 'Rules of evidence', 'only reliable evidence reaches the court', 'Velocity repair', 'the encoder record removes a velocity bias'),
            ('card', 'Disqualification from office', 'members found unfit lose their vote', 'Residual test', 'faulty controllers are removed from the ballot'),
            ('shield', 'Bill of rights', 'no majority can vote it away', 'Admission check and backup', 'limits hold for every rule under the declared model'),
            ('crown', 'Forms of government', 'from autocracy to constitutional democracy', 'Arbitration rules', 'compared in three simulation studies')]
    for k, (ic, l1, l2, r1, r2) in enumerate(rows):
        y = 57.6 - 7.25 * k
        ax.plot([S - 9.5, S + 9.5], [y, y], color='#9a9a9a', lw=0.5, ls=(0, (1.5, 1.2)), zorder=2)
        ax.add_patch(Circle((S, y), 3.1, fc='white', ec=INK, lw=0.6, zorder=3)); _icon(ax, ic, S, y, 4.4, NAVY if ic != 'card' else INK)
        ax.text(S - 11.0, y + 1.5, l1, fontsize=7.3, family=SERIF, fontweight='bold', color=BROWN, ha='right', va='center')
        ax.text(S - 11.0, y - 1.75, l2, fontsize=6.3, family=SERIF, style='italic', color=INK, ha='right', va='center')
        ax.text(S + 11.0, y + 1.5, r1, fontsize=7.3, fontweight='bold', color=NAVY, ha='left', va='center')
        ax.text(S + 11.0, y - 1.75, r2, fontsize=6.3, color=INK, ha='left', va='center')
    # the answer
    ax.add_patch(FancyBboxPatch((4.0, 3.4), W - 8, 11.4, boxstyle='round,pad=0,rounding_size=1.6', fc=NAVY, ec='none', zorder=5))
    ax.text(S, 11.3, 'A controller should overrule the majority when a court with sound evidence finds the dissenting command better,', fontsize=7.7, color='white', ha='center', va='center', zorder=6)
    ax.text(S, 7.0, 'and never against the bill of rights.', fontsize=7.7, color='white', ha='center', va='center', zorder=6, fontweight='bold')
    save(fig, 'csm_poster')


# --------------------------------------------------------------------------------------------- which form of government is better (third study)
def verdict():
    from sim.gate1 import RUNS
    rng = np.random.default_rng(5)
    L = lambda p, f, r: np.log(np.load(RUNS + f'locked_{p}_{f}_{r}.npz')['ebar'])
    rows = [('R3', 'Constitutional meritocracy with rules of evidence', 'repaired audit (reference)', BLUE),
            ('R3_fixed4', 'Constitutional monarchy', 'fixed incumbent with voting fallback, same court', BLUE),
            ('sar4', 'Expert autocrat', 'standalone disturbance observer, repaired velocity', PURPLE),
            ('R3_noscreen', 'No disqualification from office', 'repaired audit without the residual test', BLUE),
            ('R3_noaudit', 'No court', 'weighted vote and disqualification, no audit', ORANGE),
            ('residual_r', 'Impeachment only', 'residual supervisor, repaired velocity', GREEN),
            ('sar2', 'Autocrat of another school', 'standalone tube predictive controller', PURPLE),
            ('R2', 'Court without repaired evidence', 'weighted audit with evidence test (second study)', BLUE),
            ('sar0', 'Autocrat of another school', 'standalone H∞ controller', PURPLE),
            ('sar1', 'Autocrat of another school', 'standalone sliding-mode controller', PURPLE)]
    groups = dict(fault=[(p, f) for p in ('servo', 'flex') for f in ('seat', 'vout', 'vin', 'qstep')], peace=[('servo', 'none'), ('flex', 'none')])
    fig = plt.figure(figsize=(180 * MM, 92 * MM)); ax = fig.add_axes([0.40, 0.14, 0.585, 0.83]); out = {}
    ax.axvspan(0.8, 1.0, color='#e3f0f8', lw=0, zorder=0)
    for i, (r, nm, sub, col) in enumerate(rows):
        for g, dy, fc in (('fault', -0.16, col), ('peace', 0.16, 'white')):
            d = np.concatenate([L(p, f, r) - L(p, f, 'R3') for p, f in groups[g]])
            m = np.exp(d.mean()); out[f'{r}_{g}'] = m
            if r != 'R3':
                bs = np.exp(np.quantile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), [0.025, 0.975])); ax.plot(bs, [i + dy] * 2, color=col, lw=1.0, zorder=2)
            ax.plot([1, m], [i + dy] * 2, color=col, lw=0.6, alpha=0.45, zorder=1); ax.plot(m, i + dy, 'o', color=col, mfc=fc, ms=5, mew=1.0, zorder=3)
            ax.text((bs[1] if r != 'R3' else m) * 1.035, i + dy, f'{m:.2f}', fontsize=5.6, va='center', color=INK)
        ax.text(-0.015, i - 0.14, nm, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=6.4, fontweight='bold' if i == 0 else 'normal')
        ax.text(-0.015, i + 0.26, sub, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=5.2, color=MUTE, style='italic')
    ax.axvline(1, color=INK, lw=0.6); ax.set_xscale('log'); ax.set_xlim(0.8, 4.3); ax.set_ylim(len(rows) - 0.45, -0.6); ax.set_yticks([])
    ax.spines['left'].set_visible(False); ax.set_xticks([0.8, 1, 1.25, 1.5, 2, 3, 4]); ax.set_xticklabels(['0.8', '1', '1.25', '1.5', '2', '3', '4']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel('Tracking error relative to the constitutional meritocracy with rules of evidence (right of 1 is worse)')
    ax.plot([], [], 'o', color=INK, ms=5, label='eight conditions with faults'); ax.plot([], [], 'o', color=INK, mfc='white', ms=5, label='two conditions without faults')
    ax.legend(loc='upper right', fontsize=6, handletextpad=0.3)
    json.dump(out, open(RES + 'csm_verdict.json', 'w'), indent=1)
    save(fig, 'csm_verdict')


# --------------------------------------------------------------------------------------------- third study, cell by cell (restored from the first draft)
def gate():
    S = json.load(open(RES + 'gate1_summary.json')); C = S['cells']; PO = S['pooled']
    FN = dict(none='No faults', seat='Seat faults', vout='+ velocity sensor, beyond bound', vin='+ velocity sensor, inside bound', qstep='+ encoder offset')
    SEAT = ['H∞', 'sliding mode', 'tube predictive', 'adaptive', 'disturbance observer']
    sname = lambda r: SEAT[int(r[-1])] + (', repaired velocity' if r.startswith('sar') else ', raw velocity')
    fig = plt.figure(figsize=(180 * MM, 96 * MM))
    ax = fig.add_axes([0.205, 0.14, 0.215, 0.80]); rows = [(p, f) for p in ('servo', 'flex') for f in ('seat', 'vout', 'vin', 'qstep', 'none')]; ys = [i + (1.5 if i >= 5 else 0) for i in range(10)]
    for (p, f), y in zip(rows, ys):
        c = C[f'{p}/{f}']; g = c['gate']; col = BLUE if g['passed'] else ORANGE
        ax.plot([g['lo'], g['hi']], [y, y], color=col, lw=1.1); ax.plot(g['ratio'], y, 'o', color=col, ms=4); ax.plot([g['threshold']] * 2, [y - 0.38, y + 0.38], color=INK, lw=0.9)
        ax.text(1.02, y, sname(c['best_standalone']), transform=ax.get_yaxis_transform(), fontsize=5.3, va='center', color=MUTE)
    ax.axvline(1, color=MUTE, lw=0.4, ls=':'); ax.set_xscale('log'); ax.set_ylim(max(ys) + 0.8, -1.6)
    ax.set_xticks([0.5, 0.7, 1, 1.2]); ax.set_xticklabels(['0.5', '0.7', '1', '1.2']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(ys); ax.set_yticklabels([FN[f] for p, f in rows], fontsize=6.2); ax.tick_params(axis='y', length=0)
    for i0, nm in ((0, 'Rigid servo'), (5, 'Two-mass flexible drive')):
        ax.text(-0.02, ys[i0] - 0.95, nm, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=6.3, fontweight='bold')
    ax.set_xlabel('Error of the repaired audit\nrelative to the best standalone controller'); ax.text(1.02, -1.0, 'best standalone controller (hindsight)', transform=ax.get_yaxis_transform(), fontsize=5.3, color=MUTE, style='italic')
    ax.plot([], [], 'o', color=BLUE, ms=4, label='criterion met'); ax.plot([], [], 'o', color=ORANGE, ms=4, label='criterion not met'); ax.plot([], [], '|', color=INK, ms=7, label='threshold')
    ax.legend(loc='lower left', bbox_to_anchor=(-0.95, -0.19), ncol=3, fontsize=5.8, handletextpad=0.2, columnspacing=1.0); fig.text(0.012, 0.955, 'a', fontsize=9, fontweight='bold')
    ax = fig.add_axes([0.80, 0.30, 0.185, 0.50])
    items = [('vs_best', 'best standalone per cell'), ('single_sar4', 'standalone disturbance observer'), ('fixed', 'fixed incumbent with voting fallback'), ('noscreen', 'without disqualification'),
             ('noaudit', 'without audit'), ('residual_r', 'residual supervisor, repaired velocity'), ('R2', 'second-study rule (no repair)')]
    for i, (k, nm) in enumerate(items):
        b = PO[k]; ax.plot([b['lo'], b['hi']], [i, i], color=BLUE, lw=1.1); ax.plot(b['ratio'], i, 'o', color=BLUE, ms=4)
    ax.axvline(1, color=INK, lw=0.5); ax.set_xscale('log'); ax.set_yticks(range(len(items))); ax.set_yticklabels([nm for k, nm in items], fontsize=5.8); ax.set_ylim(len(items) - 0.5, -0.5)
    ax.set_xticks([0.5, 0.7, 1]); ax.set_xticklabels(['0.5', '0.7', '1']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Error of the repaired audit\nrelative to the comparator,\neight cells with faults'); fig.text(0.60, 0.955, 'b', fontsize=9, fontweight='bold')
    save(fig, 'csm_gate')


# --------------------------------------------------------------------------------------------- Figure 4(b): one sample of the loop (revised)
NAVY = '#1d3557'; RED = '#c0392b'; SAFE_D = '#1e7b53'
FIG2_NAMES = ['H∞', 'Sliding mode', 'Tube predictive', 'Adaptive', 'Disturbance observer']   # as in the legend of Figure 2


def _tick(ax, x, y, s, col, lw=1.3, z=6):
    ax.plot([x - 0.5 * s, x - 0.12 * s, x + 0.55 * s], [y + 0.02 * s, y - 0.4 * s, y + 0.5 * s], color=col, lw=lw,
            solid_capstyle='round', solid_joinstyle='round', zorder=z)


def _stage(ax, x, y, num, title, sub):
    ax.text(x, y, f'{num}  {title}', fontsize=7.6, fontweight='bold', color=NAVY, ha='left', va='baseline')
    ax.text(x, y - 3.3, sub, fontsize=6.4, style='italic', color=MUTE, ha='left', va='baseline')


def _flow(ax, p, q, lw=0.8):
    ax.annotate('', xy=q, xytext=p, arrowprops=dict(arrowstyle='-|>', lw=lw, color=INK, mutation_scale=7, shrinkA=0, shrinkB=0), zorder=6)


def polling():
    """Figure 4(b): what the five controllers submit in one sample, how the admitted commands are ranked, and where the audit
    enters. The data are the ballot of case A of Figure 2 at the fault instant t*, in the episode drawn there (episode 0).
    Panel (a), the unmodified photograph, is placed beside this panel in LaTeX and is not processed here."""
    import pickle
    d = pickle.load(open(RES + 'pair.pkl', 'rb')); A = d['A_vote']; m = d['meta']; k0, ep = 60, 0; dis = m['dissenter']
    cmd = np.array(A['cmd'][ep, k0], float)                       # the five nominations at t* (N m)
    q = np.round(cmd / P.U_RES)                                    # the same on the 12-bit command grid
    win = int(A['win'][ep, 0]); u_el = float(A['u'][ep, k0])
    assert np.isclose(u_el, cmd[win])
    J = A['J5'][:, 0] * 1e3                                        # audited worst-case cost of every nomination at t* (1e-3 rad^2)
    ar = np.arange(m['nb']); Jw, Jc = J[ar, A['win'][:, 0].astype(int)], J[:, dis]
    fav = int(V1['pair_A_fav']); assert fav == int(round(np.mean(Jc < Jw) * m['nb']))   # the count printed in Figure 2(c)
    biased = [i for i in range(5) if i != dis]
    sponsors = [i for i in range(5) if q[i] == q[win]]
    W, H = 0.66 * TEXTW_MM, 55.0                                   # mm; placed in LaTeX at 0.66\textwidth, i.e. at scale 1
    fig = plt.figure(figsize=(W * MM, H * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    ytop = H - 3.0
    rows = [40.5 - 6.75 * i for i in range(5)]                    # one row per seat
    rh, ch = 5.4, 5.8                                              # chip height; card height (two lines)
    gp = 2.4; x1, x1e = 3.9, 28.5; x2, x2e = x1e + gp, x1e + gp + 13.0; x3 = x2e + gp; cw, cg = 7.6, 1.0; x3e = x3 + 4 * cw + 3 * cg
    x4, x4e = x3e + gp, W - 0.3
    for y in rows:                                                 # faint guides: each row is one seat
        ax.plot([x1e, x3], [y, y], color='#e1e1e1', lw=0.6, zorder=0)
    # 1 submit ---------------------------------------------------------------------------------------------------------
    _stage(ax, 0.3, ytop, 1, 'Submit', 'torque command (N·m)')
    for i, y in enumerate(rows):
        ax.add_patch(FancyBboxPatch((x1, y - ch / 2), x1e - x1, ch, boxstyle='round,pad=0,rounding_size=0.7', fc='white',
                                    ec=SEATC[i], lw=0.8, zorder=3))
        ax.add_patch(Rectangle((x1 + 0.4, y - ch / 2 + 0.4), 1.2, ch - 0.8, fc=SEATC[i], ec='none', zorder=4))
        ax.text(x1 + 2.2, y + 1.35, FIG2_NAMES[i], fontsize=6.4, color=INK, ha='left', va='center', zorder=5)          # a ballot: name,
        ax.text(x1 + 2.2, y - 1.4, f'{cmd[i]:.3f}', fontsize=7.0, fontweight='bold', color=INK, ha='left', va='center', zorder=5)  # value
    yb0, yb1 = rows[biased[-1]] - ch / 2, rows[biased[0]] + ch / 2
    ax.plot([3.3, 2.4, 2.4, 3.3], [yb1, yb1, yb0, yb0], color=RED, lw=0.9, zorder=4, solid_joinstyle='miter')
    ax.text(1.15, (yb0 + yb1) / 2, f'common fault +{m["b"]:.1f} N·m', fontsize=6.4, color=RED, rotation=90, ha='center', va='center')
    ax.text(x1e - 0.8, rows[dis] - 1.4, 'no fault', fontsize=6.4, color=MUTE, style='italic', ha='right', va='center', zorder=5)
    ax.text(0.3, 0.7, 'ballot of case A in Figure 2\nat the instant of the fault', fontsize=6.4, color=MUTE, ha='left', va='bottom', linespacing=1.2)
    # 2 admit ----------------------------------------------------------------------------------------------------------
    _stage(ax, x2, ytop, 2, 'Admit', 'bill of rights')
    yA0 = rows[-1] - ch / 2 - 0.4
    ax.add_patch(FancyBboxPatch((x2, yA0), x2e - x2, rows[0] - rows[-1] + ch + 0.8, boxstyle='round,pad=0,rounding_size=1.0',
                                fc=L_SAFE, ec=SAFE_D, lw=0.8, zorder=2))
    for y in rows:
        _tick(ax, (x2 + x2e) / 2, y, 2.6, SAFE_D)
    xm2 = (x2 + x2e) / 2
    ax.text(xm2, rows[0] + 4.7, 'admitted', fontsize=6.4, color=SAFE_D, fontweight='bold', ha='center', va='bottom')
    ax.text(xm2, 0.7, 'none admitted:\nbackup law', fontsize=6.4, color=MUTE, ha='center', va='bottom', linespacing=1.2)
    # 3 rank and elect -------------------------------------------------------------------------------------------------
    _stage(ax, x3, ytop, 3, 'Rank and elect', 'rank-score vote')
    _flow(ax, (x3, rows[0] + 4.1), (x3e, rows[0] + 4.1), lw=0.6)
    ax.text(x3, rows[0] + 4.7, 'own', fontsize=6.4, color=MUTE, ha='left', va='bottom')
    ax.text(x3e, rows[0] + 4.7, 'farthest', fontsize=6.4, color=MUTE, ha='right', va='bottom')
    uq, first = np.unique(q, return_index=True)                    # identical commands appear once
    for i, y in enumerate(rows):
        order = sorted(range(len(uq)), key=lambda j: (abs(uq[j] - q[i]), first[j]))
        for r, j in enumerate(order):
            s = int(first[j]); x = x3 + r * (cw + cg)
            elected = uq[j] == q[win]; last = s == dis and i != dis
            fc = '#dbe4f0' if elected else ('#f9dedb' if last else 'white')
            ec = NAVY if elected else (RED if last else '#9a9a9a')
            ax.add_patch(FancyBboxPatch((x, y - rh / 2), cw, rh, boxstyle='round,pad=0,rounding_size=0.7', fc=fc, ec=ec, lw=0.7, zorder=3))
            ax.text(x + cw / 2, y, f'{cmd[s]:.3f}', fontsize=6.6, fontweight='bold' if elected else 'normal',
                    color=NAVY if elected else INK, ha='center', va='center', zorder=4)
    yr1 = rows[-1] - rh / 2 - 1.0; yr0 = 0.5
    ax.add_patch(FancyBboxPatch((x3, yr0), x3e - x3, yr1 - yr0, boxstyle='round,pad=0,rounding_size=1.0', fc=NAVY, ec='none', zorder=2))
    ax.text(x3 + 1.5, yr1 - 2.2, f'elected: {u_el:.3f} N·m', fontsize=7.2, fontweight='bold', color='white', ha='left', va='center', zorder=3)
    nm = [FIG2_NAMES[i].lower() for i in sponsors]
    ax.text(x3 + 1.5, yr1 - 5.0, 'proposed by ' + nm[0], fontsize=6.4, color='white', ha='left', va='center', zorder=3)
    if len(nm) > 1:
        ax.text(x3 + 1.5, yr1 - 7.6, 'and ' + ', '.join(nm[1:]), fontsize=6.4, color='white', ha='left', va='center', zorder=3)
    # 4 audit ----------------------------------------------------------------------------------------------------------
    _stage(ax, x4, ytop, 4, 'Audit', 'court of appeal')
    yt, yb = rows[0] + ch / 2 + 0.4, yr0
    ax.add_patch(FancyBboxPatch((x4, yb), x4e - x4, yt - yb, boxstyle='round,pad=0,rounding_size=1.0', fc=L_ARB, ec=BLUE, lw=0.8, zorder=2))
    tx = x4 + 1.3
    y = yt - 2.4
    ax.text(tx, y, f'incumbent i = {u_el:.3f}', fontsize=6.4, fontweight='bold', color=INK, ha='left', va='center', zorder=3)
    for s in ('challenger c: one losing', 'command, chosen by a', 'learned predictor'):
        y -= 3.0; ax.text(tx, y, s, fontsize=6.4, color=INK, ha='left', va='center', zorder=3)
    y -= 4.0; ax.text(tx, y, 'c replaces i if', fontsize=6.4, color=INK, ha='left', va='center', zorder=3)
    y -= 3.4; ax.text(tx, y, r'$J(c)+\eta\leq J(i)$', fontsize=7.2, color=INK, ha='left', va='center', zorder=3)
    y -= 4.2; ax.text(tx, y, 'worst-case cost J over', fontsize=6.4, color=INK, ha='left', va='center', zorder=3)
    y -= 2.9; ax.text(tx, y, r'the next 50 ms ($10^{-3}$ rad$^2$)', fontsize=6.4, color=MUTE, ha='left', va='center', zorder=3)
    bx = tx + 7.4; bmax = x4e - 1.3 - bx - 7.0; top = max(Jw[ep], Jc[ep])
    for s, val, col in ((f'{u_el:.3f}', Jw[ep], NAVY), (f'{cmd[dis]:.3f}', Jc[ep], SEATC[dis])):
        y -= 3.5
        ax.text(tx, y, s, fontsize=6.4, color=INK, ha='left', va='center', zorder=3)
        ax.add_patch(Rectangle((bx, y - 1.05), bmax * val / top, 2.1, fc=col, ec='none', zorder=3))
        ax.text(bx + bmax * val / top + 0.6, y, f'{val:.2f}', fontsize=6.4, color=INK, ha='left', va='center', zorder=3)
    ax.text(tx, yb + 1.3, f'favors the dissenter\nin {fav} of {m["nb"]} episodes', fontsize=6.4, color=INK, ha='left', va='bottom',
            zorder=3, linespacing=1.25)
    # flow between the stages: seats to admission, admission to election, elected command to the audit as its incumbent
    _flow(ax, (x1e + 0.3, rows[2]), (x2 - 0.3, rows[2]))
    _flow(ax, (x2e + 0.3, rows[2]), (x3 - 0.3, rows[2]))
    xg = (x3e + x4) / 2
    ax.plot([x3e + 0.2, xg, xg], [yr1 - 2.2, yr1 - 2.2, yt - 2.4], color=INK, lw=0.8, zorder=6, solid_joinstyle='miter')
    _flow(ax, (xg, yt - 2.4), (x4 - 0.3, yt - 2.4))
    save(fig, 'csm_polling_b')


# --------------------------------------------------------------------------------------------- Figure S1: how groups decide
def groups():
    """Figure S1 of the sidebar "How Groups Decide": six ways in which groups reach one decision, each shown by a photograph
    with the method, the place and date, and the counterpart in the loop below it. Drawn at the inner width of a sidebar
    (458 pt) and placed at scale 1. Every photograph is shown in full; the rows are justified, so that the photographs of
    one row have the same height and each row spans the full width."""
    W = 458 / 72.27 * 25.4; gx, gr = 3.4, 2.4
    six = [('a', 'p11_landsgemeinde_glarus_sulc.jpg', 'Show of hands', 'Glarus, Switzerland, 2006', 'equal vote: one seat, one vote'),
           ('b', 'p09_allotment_plates_livius.jpg', 'Selection by lot', 'Athens, about 500–200 BCE', 'rotating office, decided by a hearing, not by lot'),
           ('c', '02_ballot_box_jaegers_2017.jpg', 'Secret ballot', '2017; the election is not identified', 'each seat proposes without seeing the others'),
           ('d', 'p12_polling_station.jpg', 'Plurality', 'Peasenhall, England, 2015', 'plurality rule: first choices only'),
           ('e', 'p13_ranked_ballot.jpg', 'Ranked ballot', 'Australian Capital Territory, 2016', 'rank-score vote of this article'),
           ('f', 'p14_bundesrat.jpg', 'Weighted votes', 'Bundesrat, Berlin', 'meritocracy: votes weighted by record')]
    fs_m, fs_p, fs_l, dl = 7.2, 6.2, 6.4, 2.75
    probe = plt.figure(figsize=(W * MM, 50 * MM))
    rows = []
    for row in (six[:3], six[3:]):
        asp = [_photo_size(p[1])[0] / _photo_size(p[1])[1] for p in row]
        hr = (W - 0.6 - gx * (len(row) - 1)) / sum(asp); x, cells = 0.3, []      # 0.3 mm inset keeps the keylines inside
        for p, a in zip(row, asp):
            w = a * hr
            place = _wrap(probe, p[3], w, fontsize=fs_p)
            loop = _wrap(probe, '→ ' + p[4], w, fontsize=fs_l)
            cells.append((p, x, w, place, loop)); x += w + gx
        lab = max(1.3 + 3.2 + dl * (len(c[3]) + len(c[4]) - 1) + 2.5 for c in cells) + 0.3   # text to the last descender
        rows.append((hr, cells, lab))
    plt.close(probe)
    H = 0.4 + sum(hr + lab for hr, _, lab in rows) + gr
    fig = plt.figure(figsize=(W * MM, H * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    y = H - 0.4
    for hr, cells, lab in rows:
        for (k, f, meth, place, _), x, w, pl, lp in cells:
            _photo(ax, f, (x, y - hr, w, hr), 'csm_groups', scale=1.0, keyline='#b5b5b5')
            yy = y - hr - 1.3
            t = ax.text(x, yy, k, fontsize=8.0, fontweight='bold', color=INK, ha='left', va='top')
            ax.text(x + 2.9, yy, meth, fontsize=fs_m, fontweight='bold', color=INK, ha='left', va='top')
            yy -= 3.2
            for ln in pl:
                ax.text(x, yy, ln, fontsize=fs_p, color=MUTE, ha='left', va='top'); yy -= dl
            for ln in lp:
                ax.text(x, yy, ln, fontsize=fs_l, color=BLUE, ha='left', va='top'); yy -= dl
        y -= hr + lab + gr
    save(fig, 'csm_groups')


if __name__ == '__main__':
    todo = sys.argv[1:] or ['poster', 'arch', 'roadmap', 'envelope', 'regimes', 'groups', 'polling', 'repair', 'third', 'gate', 'verdict', 'trust']
    for t in todo:
        globals()[t]()
