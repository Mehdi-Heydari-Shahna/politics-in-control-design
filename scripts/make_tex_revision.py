"""Generates the numbers added to the IEEE Control Systems article in revision v4.4 and v4.7 (gen/numbers_revision.tex, .json)
from the stored results: results/gate1_fallback.json, gate1_timing.json, gate1_repair_error.json, gate1_edge_cases.json
(written by scripts/gate1_fallback.py, gate1_timing.py, gate1_repair_error.py, gate1_edge_cases.py) and results/gate1_summary.json.
Called by scripts/build_csm.py.
"""
import os, sys, json, math, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sim.core import P                                                  # noqa: E402  (NumPy only)

RES = os.path.join(ROOT, 'results'); GEN = os.path.join(ROOT, 'gen')
# repair window, read from sim/gate1.py (REPAIR = dict(n=...)) without importing it
N_REPAIR = int(re.search(r'^REPAIR = dict\(n=(\d+)\)', open(os.path.join(ROOT, 'sim', 'gate1.py')).read(), re.M).group(1))


def load(name):
    return json.load(open(os.path.join(RES, name)))


def rng(xs, fmt):
    lo, hi = format(min(xs), fmt), format(max(xs), fmt)
    return lo if lo == hi else f'{lo}--{hi}'


def ceil3(x):
    return f'{math.ceil(x * 1000) / 1000:.3f}'


def main():
    V = {}
    # fallback of the fixed incumbent on the election (third study, locked episodes)
    F = load('gate1_fallback.json')['cells']
    fault = {k: a for k, a in F.items() if not k.endswith('/none')}; calm = {k: a for k, a in F.items() if k.endswith('/none')}
    assert all(a['reproduces_stored']['identical'] for a in F.values()), 'the re-run does not reproduce the stored results'
    assert all(a['fb'] == a['fb_disq'] for a in F.values()), 'a fallback other than disqualification occurred'
    V['fb_fault_range'] = rng([100 * a['fb'] / a['n'] for a in fault.values()], '.1f')
    V['fb_nofault_max'] = format(max(100 * a['fb'] / a['n'] for a in calm.values()), '.2f')
    V['fb_during_fault_share'] = rng([100 * a['fb_fault4'] / a['fb'] for a in fault.values()], '.0f')
    V['fault4_share'] = rng([100 * a['fault4'] / a['n'] for a in fault.values()], '.1f')
    # the repaired audit with the voting weights of the first study (R3_w0, stored in the third-study summary)
    C = load('gate1_summary.json')['cells']
    V['w0_n_pass'] = str(sum(c['w0_gate']['hi'] < c['gate']['threshold'] for c in C.values()))
    V['w0_flex_gain'] = rng([100 * (1 - C[f'flex/{f}']['w0_gate']['ratio']) for f in ('seat', 'vout', 'vin')], '.0f')
    # timing (Table 3): cycles in ms with one decimal, parts in microseconds
    T = load('gate1_timing.json')
    for key, rule in (('R3', 'R3'), ('fixed', 'R3_fixed4'), ('noaudit', 'R3_noaudit'), ('residual', 'residual_r')):
        V[f't_{key}_med'] = format(T[f'cycle_{rule}']['median'] / 1000, '.1f')
        V[f't_{key}_p99'] = format(T[f'cycle_{rule}']['p99'] / 1000, '.1f')
    others = [T[f'seat_{i}'] for i in (0, 1, 3, 4)]                     # seat 2 is the tube model predictive seat
    V['t_mpc_med'] = format(T['seat_2']['median'], '.0f'); V['t_mpc_p99'] = format(T['seat_2']['p99'], '.0f')
    V['t_seat_med'] = rng([s['median'] for s in others], '.0f'); V['t_seat_p99'] = rng([s['p99'] for s in others], '.0f')
    for key, part in (('repair', 'repair_obs'), ('est', 'estimator_raw'), ('adm', 'admission5'), ('backup', 'backup'),
                      ('elect', 'election'), ('audit2', 'audit2'), ('audit5', 'audit5')):
        V[f't_{key}_med'] = format(T[part]['median'], '.0f'); V[f't_{key}_p99'] = format(T[part]['p99'], '.0f')
    # identification error of the velocity repair, eq. (16)
    R = load('gate1_repair_error.json')['cells']
    V['rep_err_servo'] = ceil3(max(c['err_max'] for k, c in R.items() if k.startswith('servo/')))
    V['rep_err_flex'] = ceil3(max(c['err_max'] for k, c in R.items() if k.startswith('flex/')))
    V['rep_err_bound_flex'] = format(P.T / (12 * N_REPAIR) * 2 * P.A_S, '.2f')   # T/(12n) times the largest change of acceleration
    # two situations of Figure 7 (added in revision v4.7): suspended disqualification and empty raw-measurement intersection
    E = load('gate1_edge_cases.json')['cells']
    assert all(a['reproduces_stored']['identical'] for a in E.values()), 'the re-run does not reproduce the stored results'
    assert all(a['backup'] == 0 and a['none_admitted'] == 0 for a in E.values()), 'the backup law was applied'
    assert all(a['suspended_backup'] == 0 and a['box_empty_backup'] == 0 for a in E.values())
    assert all(a['box_empty_reset_ok'] == a['box_empty'] for a in E.values()), 'a state box was not reset to the measurement box'
    assert all(a['any_inconsistent'] == a['stored_incons_total'] for a in E.values()), 'the count differs from the stored count'
    assert all(a['box_empty'] == 0 for k, a in E.items() if k.split('/')[1] in ('none', 'seat', 'vin')), 'empty box without a sensor fault'
    n_all = sum(a['n'] for a in E.values())
    V['ec_n_samples'] = f'{n_all:,}'
    V['ec_susp_total'] = f"{sum(a['screen_suspended'] for a in E.values()):,}"
    V['ec_susp_max'] = format(max(100 * a['screen_suspended'] / a['n'] for a in E.values()), '.2f')
    V['ec_box_vout'] = rng([100 * a['box_empty'] / a['n'] for k, a in E.items() if k.endswith('/vout')], '.1f')
    V['ec_box_qstep'] = rng([100 * a['box_empty'] / a['n'] for k, a in E.items() if k.endswith('/qstep')], '.1f')
    with open(os.path.join(GEN, 'numbers_revision.tex'), 'w') as f:
        f.write('\\makeatletter\n% values added in revision (v4.4 and v4.7), generated by scripts/make_tex_revision.py\n')
        for k, v in V.items():
            f.write('\\expandafter\\def\\csname val@%s\\endcsname{%s}\n' % (k, v))
        f.write('\\makeatother\n')
    json.dump(V, open(os.path.join(GEN, 'numbers_revision.json'), 'w'), indent=0)
    print(len(V), 'values written to gen/numbers_revision.tex')


if __name__ == '__main__':
    main()
