"""Third study, analysis added in revision (v4.4): time of one control cycle of the complete design (R3), of its
variants and of the standalone disturbance-observer controller, and of the parts of one cycle, in this NumPy
implementation at batch size one (Table 3 of the article).

Cycle: wall-clock time of Sim.step() per sample over one episode of 2000 samples of the rigid servo with seat faults
(locked seed base of the third study + 7000), first 50 samples discarded; Sim.step() includes the simulation of the
plant and the recording of diagnostics.  Each rule is run three times and the run with the lowest median is kept.
Parts: 3000 repetitions each at the state reached after 300 samples of R3.  The audit is timed as implemented (cost of
all five nominations in one vectorized call) and as the verdict uses it (two commands).
The values depend on the machine; rerun on the target machine before quoting them.

usage:  python3 scripts/gate1_timing.py
output: results/gate1_timing.json  (read by scripts/make_tex_revision.py)
"""
import os, sys, json, time, platform
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import sim.teachers as TCH                                              # noqa: E402
from sim.core import P, admit, backup, elect_batch                       # noqa: E402
from sim.sim import Sim                                                  # noqa: E402
from sim.students import teacher_cfgs                                    # noqa: E402
from sim.gate1 import make, LOCKED                                       # noqa: E402
from sim.gov import load_gov                                             # noqa: E402
from sim.confirm import scenarios, cell_seed, FAULTS, load_tuned         # noqa: E402

OUT = os.path.join(ROOT, 'results', 'gate1_timing.json')


def stats(a):
    a = np.asarray(a) * 1e6                                              # microseconds
    return dict(median=float(np.median(a)), p99=float(np.quantile(a, 0.99)), max=float(a.max()), mean=float(a.mean()))


def cycle(name, sc, G, C, n=2000):
    rule, Bank, rep, nobc = make(name, G, C)
    TCH.TAU_AW = 1e12 if nobc else 0.02
    S = Sim(sc, Bank(1, teacher_cfgs()), rule, seed=0, diag=True, repair=rep); ts = []
    for _ in range(n):
        t = time.perf_counter(); S.step(); ts.append(time.perf_counter() - t)
    TCH.TAU_AW = 0.02
    return stats(ts[50:]), S


def main():
    plant, fault = 'servo', 'seat'
    G = load_gov(0); C = dict(load_tuned()[plant], plant=plant)
    sc = scenarios(cell_seed(LOCKED, plant, fault) + 7000, 1, plant=plant, **FAULTS[fault])
    out = {'machine': platform.processor() or platform.machine(), 'python': platform.python_version(), 'numpy': np.__version__,
           'episode': 'rigid servo, seat faults, one locked-seed episode of 2000 samples, batch size one'}
    for name in ('R3', 'R3_fixed4', 'R3_noaudit', 'R3_noscreen', 'residual_r', 'sar4', 'sa4'):
        for _ in range(3):                                               # keep the run with the lowest median
            st, S = cycle(name, sc, G, C)
            key = f'cycle_{name}'
            if key not in out or st['median'] < out[key]['median']:
                out[key] = st
        print(name, {k: round(v) for k, v in out[key].items()}, flush=True)
    # parts of one cycle, at one state of the complete design
    rule, Bank, rep, nobc = make('R3', G, C)
    S = Sim(sc, Bank(1, teacher_cfgs()), rule, seed=0, diag=True, repair=rep); S.run(300)
    o = S.obs(); est = S.est_ev; box = (S.est.q_lo, S.est.q_hi, S.est.v_lo, S.est.v_hi)
    cmd = np.array([[0.1, 0.2, 0.3, 0.4, 0.5]])

    def tm(f, n=3000):
        a = []
        for _ in range(n):
            t = time.perf_counter(); f(); a.append(time.perf_counter() - t)
        return stats(a)
    for i, seat in enumerate(S.bank.seats):
        out[f'seat_{i}'] = tm(lambda seat=seat: seat.command(o))
    out['repair_obs'] = tm(lambda: S.obs())
    out['estimator_raw'] = tm(lambda: S.est.copy_rows(np.array([0])).update(o['yq'], o['yv_raw'], S.u_prev))
    out['estimator_repaired'] = tm(lambda: est.copy_rows(np.array([0])).update(o['yq'], o['yv'], S.u_prev))
    out['admission5'] = tm(lambda: admit(tuple(b[:, None] for b in box), cmd))
    out['backup'] = tm(lambda: backup(box))
    out['election'] = tm(lambda: elect_batch(np.round(cmd / P.U_RES), np.ones((1, 5), bool), np.ones((1, 5), bool), np.zeros(1)))
    out['audit2'] = tm(lambda: S.audit.cost(est, cmd[:, :2], o['r'], o['rv'], o['ra_pre'][:, :P.H]))
    out['audit5'] = tm(lambda: S.audit.cost(est, cmd, o['r'], o['rv'], o['ra_pre'][:, :P.H]))
    json.dump(out, open(OUT, 'w'), indent=1)
    print('wrote', os.path.relpath(OUT, ROOT))


if __name__ == '__main__':
    main()
