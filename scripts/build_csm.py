"""Builds the IEEE Control Systems manuscript: inlines generated numbers, numbers the references in order of first
citation and formats them in IEEE magazine style (initials before surnames, all authors, quoted titles)."""
import re, sys, subprocess, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'
sys.path.insert(0, ROOT + 'scripts')
from references import REFS
subprocess.run([sys.executable, ROOT + 'scripts/make_tex_gate1.py'], check=True, capture_output=True)
subprocess.run([sys.executable, ROOT + 'scripts/make_tex_revision.py'], check=True, capture_output=True)
S = json.load(open(ROOT + 'results/gate1_summary.json')); C = S['cells']
SEAT = [r'$\mathcal{H}_\infty$', 'sliding mode', 'tube MPC', 'adaptive', 'disturbance observer']
FN = dict(none='None', seat='Seat', vout='Seat, velocity offset beyond bound', vin='Seat, velocity bias inside bound', qstep='Seat, encoder offset')
r3 = lambda b: f"{b['ratio']:.2f} ({b['lo']:.2f}--{b['hi']:.2f})"
with open(ROOT + 'gen/tab_g1_gate.tex', 'w') as f:
    for p, pn in (('servo', 'Rigid servo'), ('flex', 'Two-mass drive')):
        for fa in ('none', 'seat', 'vout', 'vin', 'qstep'):
            c = C[f'{p}/{fa}']; g = c['gate']; bs = c['best_standalone']
            f.write((pn if fa == 'none' else '') + f" & {FN[fa]} & {c['gm']['R3']*1e6:.2f} & {c['gm'][bs]*1e6:.2f} & {r3(g)} & {g['threshold']} & {'Met' if g['passed'] else 'Not met'} & {r3(c['w0_gate'])} & {r3(c['vs']['residual_r'])} & {r3(c['vs']['fixed'])} \\\\\n")
        f.write('\\addlinespace[3pt]\n')


# numbers of the post hoc decision-margin analysis (scripts/boundary_margin.py)
M = json.load(open(ROOT + 'results/gate1_margin.json')); bx = M['bins_x']
mk = {f'm_flip_x{i}': f"{100 * b['flip']:.0f}" for i, b in enumerate(bx)}
mk.update(m_share_xlt1=f"{100 * sum(b['n'] for b in bx if b['hi'] <= 1) / M['n']:.1f}", m_flip_all=f"{100 * M['flip_rate']:.0f}", m_flip_pred=f"{100 * M['flip_given_pred']:.1f}",
          m_flip_notpred=f"{100 * M['flip_given_notpred']:.0f}", m_accuracy=f"{100 * M['accuracy']:.0f}", m_share_pred=f"{100 * M['share_pred']:.0f}")
# forms of government: first study relative to the equal vote; third study relative to the repaired audit (sim/csm_figures.py)
T1 = json.load(open(ROOT + 'results/summary.json'))['table']; v0 = T1['student/vote']['pooled']['gm']
for r in ['dictator', 'plurality', 'mean', 'republic', 'minimax', 'switch_matched', 'appeal', 'republic_appeal']:
    mk['p_' + r] = f"{T1['student/' + r]['pooled']['gm'] / v0:.2f}"
for k, x in json.load(open(ROOT + 'results/csm_verdict.json')).items():
    mk['v_' + k] = f'{x:.2f}'
json.dump(mk, open(ROOT + 'gen/numbers_margin.json', 'w'), indent=1)
open(ROOT + 'gen/numbers_margin.tex', 'w').write('\\makeatletter\n' + ''.join(f'\\expandafter\\def\\csname val@{k}\\endcsname{{{v}}}\n' for k, v in mk.items()) + '\\makeatother\n')
# the official class files (IEEE template selector, MCS_LaTeX_Template) are kept in manuscript/


# Sources of the historical and etymological statements (consulted on 24 Nov 2026; see plan/deviations.md, v4.2)
ACC = r"Accessed: Nov.~24, 2026. [Online]. Available: "
WEB = {
    'etymonline': r"D. Harper and T. Felix, ``Online Etymology Dictionary,'' entries ``aristocracy,'' ``autocracy,'' ``compromise,'' ``constitution,'' ``democracy,'' ``meritocracy,'' ``plurality,'' ``techno-,'' and ``technocracy.'' " + ACC + r"\url{https://www.etymonline.com}",
    'mw_autocrat': r"Merriam-Webster, ``Autocrat,'' \emph{Merriam-Webster.com Dictionary}. " + ACC + r"\url{https://www.merriam-webster.com/dictionary/autocrat}",
    'mw_rotate': r"Merriam-Webster, ``Rotate,'' \emph{Merriam-Webster.com Dictionary}. " + ACC + r"\url{https://www.merriam-webster.com/dictionary/rotate}",
    'brit_ecclesia': r"Encyclopaedia Britannica, ``Ecclesia.'' " + ACC + r"\url{https://www.britannica.com/topic/Ecclesia-ancient-Greek-assembly}",
    'brit_sortition': r"Encyclopaedia Britannica, ``Sortition.'' " + ACC + r"\url{https://www.britannica.com/topic/sortition}",
    'ucl_fptp': r"The Constitution Unit, University College London, ``What is first past the post?'' " + ACC + r"\url{https://www.ucl.ac.uk/social-historical-sciences/constitution-unit/constitution-unit-publications/constitution-unit-explainers/what-first-past-post}",
    'brit_ct': r"Encyclopaedia Britannica, ``Connecticut Compromise.'' " + ACC + r"\url{https://www.britannica.com/topic/Connecticut-Compromise}",
    'brit_exam': r"Encyclopaedia Britannica, ``Chinese examination system.'' " + ACC + r"\url{https://www.britannica.com/topic/Chinese-examination-system}",
    'brit_mixed': r"Encyclopaedia Britannica, ``Mixed constitution.'' " + ACC + r"\url{https://www.britannica.com/topic/mixed-constitution}",
    'brit_marbury': r"Encyclopaedia Britannica, ``Marbury v. Madison.'' " + ACC + r"\url{https://www.britannica.com/event/Marbury-v-Madison}",
    'brit_bor': r"Encyclopaedia Britannica, ``Bill of Rights (United States Constitution).'' " + ACC + r"\url{https://www.britannica.com/topic/Bill-of-Rights-United-States-Constitution}",
    'barnette': r"\emph{West Virginia State Board of Education v. Barnette}, 319 U.S. 624, 638, 1943.",
}
# Sources of the sidebar "How Groups Decide" (consulted on 28 Nov 2026; see plan/deviations.md, v4.6)
ACC6 = r"Accessed: Nov.~28, 2026. [Online]. Available: "
WEB.update({
    'swissinfo_lg': r"swissinfo.ch, ``Where democracy springs eternal.'' " + ACC6 + r"\url{https://www.swissinfo.ch/eng/archive-democracy/where-democracy-springs-eternal/245344}",
    'chs_allot': r"Center for Hellenic Studies, Harvard University, ``Discussion series: Athenian law lectures.'' " + ACC6 + r"\url{https://chs.harvard.edu/discussion-series-athenian-law-lectures-5/}",
    'brit_ballot': r"Encyclopaedia Britannica, ``Australian ballot.'' " + ACC6 + r"\url{https://www.britannica.com/topic/Australian-ballot}",
    'act_ballot': r"Elections ACT, ``Ballot papers.'' " + ACC6 + r"\url{https://www.elections.act.gov.au/elections/our-electoral-system/elections-in-the-act/ballot-papers}",
    'maine_rcv': r"Maine Department of the Secretary of State, ``Ranked-choice voting (RCV).'' " + ACC6 + r"\url{https://www.maine.gov/sos/cec/elec/upcoming/rankedchoicefaq.html}",
    'bundesrat_votes': r"Bundesrat, ``Distribution of votes.'' " + ACC6 + r"\url{https://bundesrat.de/EN/organisation-en/stimmenverteilung-en/stimmenverteilung-en-inhalt.html}",
})


def ieee(key):
    if key in WEB:
        return WEB[key]
    s = REFS.get(key, '')
    if key == 'repo':
        return r"M. Heydari Shahna, S. Jung, S. Park, J. Kim, and J. Mattila, ``Reproducibility package for `Politics in control design.' Code, analysis plans with hash manifests, deviation log, per-episode results, timing and fallback scripts, and tests.'' Available online at [DOI OR URL TO BE INSERTED AFTER THE PACKAGE IS DEPOSITED] (last accessed [DATE])."
    if key == 'seto1998':
        return r"D. Seto, B. Krogh, L. Sha, and A. Chutinan, ``The Simplex architecture for safe online control system upgrades,'' in \emph{Proc. American Control Conf.}, 1998, pp. 3504--3508."
    if key == 'yeh1996':
        return r"Y. C. Yeh, ``Triple-triple redundant 777 primary flight computer,'' in \emph{Proc. IEEE Aerospace Applications Conf.}, 1996, vol. 1, pp. 293--307."
    assert 'et al' not in s, key
    au = []; pos = 0
    while True:
        m = re.match(r"(?P<sn>[^,]{1,40}?), (?P<ini>[A-Z]\.(?:-[A-Z]\.)*(?: [A-Z]\.(?:-[A-Z]\.)*)*)(?P<sep>, | \\& | )", s[pos:])
        assert m, (key, s[pos:pos + 60])
        au.append(f"{m['ini']} {m['sn']}"); pos += m.end()
        if m['sep'] == ' ':
            break
    rest = s[pos:]
    j = list(re.finditer(r" \\textit\{(?P<jo>[^{}]+)\} \\textbf\{(?P<vol>[^}]+)\}, (?P<pp>\S+) \((?P<yr>\d{4})\)\.$", rest))
    assert j, (key, rest)
    j = j[-1]; title = rest[:j.start()].rstrip('.')
    pp = j['pp']; pages = (f"pp.~{pp}" if '--' in pp else (f"Art. no. {pp}" if len(pp) >= 5 else f"p.~{pp}"))
    names = au[0] if len(au) == 1 else (' and '.join(au) if len(au) == 2 else ', '.join(au[:-1]) + ', and ' + au[-1])
    return f"{names}, ``{title},'' \\emph{{{j['jo']}}}, vol.~{j['vol']}, {pages}, {j['yr']}."


t = open(ROOT + 'manuscript/csm_src.tex').read()
t = re.sub(r'\\input\{(gen/[^}]*)\}', lambda m: open(ROOT + m.group(1) + '.tex').read(), t)
order = []
for m in re.finditer(r'\\cite\{([^}]*)\}', t):
    for k in m.group(1).split(','):
        k = k.strip()
        if k not in order:
            order.append(k)
bib = '\\begin{thebibliography}{99}\n' + '\n'.join(f'\\bibitem{{{k}}} {ieee(k)}' for k in order) + '\n\\end{thebibliography}\n'
t = t.replace('%%BIBLIOGRAPHY%%', bib).replace('{figs/', '{../figs/')
open(ROOT + 'manuscript/csm.tex', 'w').write(t)
for _ in range(3):
    r = subprocess.run(['pdflatex', '-interaction=batchmode', 'csm.tex'], cwd=ROOT + 'manuscript', capture_output=True, text=True)
log = open(ROOT + 'manuscript/csm.log', errors='ignore').read()
print(len(order), 'references; errors:', log.count('\n! '), '; undefined:', log.count('undefined'), '; overfull:', len(re.findall(r'Overfull \\hbox \((\d+)', log)))
for m in re.finditer(r'\n! (.*)\n(.*)\n(.*)', log):
    print('ERR', m.group(1), '|', m.group(3)[:100])
