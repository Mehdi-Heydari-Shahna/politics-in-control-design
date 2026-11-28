"""Third study, analysis added in revision (v4.4): identification error of the velocity repair, eq. (16) of the
article, on the rigid servo and on the two-mass drive.

At every sample the repair subtracts b_hat, the window-mean error of the velocity measurement identified from the
encoder record over the last n = 16 samples, from the measured velocity.  Here b_hat is compared with the true
trapezoidal window mean of (measured - true motor velocity) over the same samples.  On the rigid axis the identity
behind (16) is exact and the difference is bounded by 2 n_q / (n T) = 0.0125 rad/s; on the two-mass drive the motor
acceleration varies within a sample and the trapezoidal sum adds an error.  Episodes: n_episodes additional episodes
(locked seed base of the third study + 9000) of each cell without an encoder fault, run with R3.

usage:  python3 scripts/gate1_repair_error.py [n_episodes=30]
output: results/gate1_repair_error.json  (read by scripts/make_tex_revision.py)
"""
import os, sys, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sim.sim import Sim                                                  # noqa: E402
from sim.gate1 import run, LOCKED, REPAIR                                # noqa: E402
from sim.gov import load_gov                                             # noqa: E402
from sim.confirm import scenarios, cell_seed, FAULTS, load_tuned         # noqa: E402

OUT = os.path.join(ROOT, 'results', 'gate1_repair_error.json')


def cell(plant, fault, n):
    G = load_gov(0); C = dict(load_tuned()[plant], plant=plant)
    seed = cell_seed(LOCKED, plant, fault) + 9000
    sc = scenarios(seed, n, plant=plant, **FAULTS[fault])
    meas_err, errs, bias_true = [], [], []
    step0 = Sim.step

    def step(self, *a, **kw):                                            # read-only wrapper: record before and after a step
        v_true = self.v.copy()                                           # true motor velocity measured at this sample
        d = step0(self, *a, **kw)
        o = d['o']
        meas_err.append(o['yv_raw'] - v_true)                            # velocity measurement error (noise and fault)
        if len(meas_err) >= REPAIR['n'] + 1:
            h = np.stack(meas_err[-(REPAIR['n'] + 1):], 1)               # (episodes, n + 1), oldest first
            true_mean = 0.5 * (h[:, :-1] + h[:, 1:]).mean(1)             # trapezoidal window mean of the error
            b_hat = o['yv_raw'] - o['yv']                                # bias removed by the repair
            errs.append(b_hat - true_mean); bias_true.append(true_mean)
        return d
    Sim.step = step
    try:
        run('R3', sc, G, C, seed=seed)
    finally:
        Sim.step = step0
    E = np.abs(np.concatenate(errs)); Bt = np.abs(np.concatenate(bias_true))
    return dict(n_samples=int(E.size), err_median=float(np.median(E)), err_p99=float(np.quantile(E, 0.99)),
                err_max=float(E.max()), share_above_0p0125=float((E > 0.0125).mean()),
                true_bias_p99=float(np.quantile(Bt, 0.99)), true_bias_max=float(Bt.max()))


def main(n):
    out = {}
    for plant in ('servo', 'flex'):
        for fault in ('none', 'seat', 'vout', 'vin'):
            out[f'{plant}/{fault}'] = cell(plant, fault, n)
            print(plant, fault, {k: round(v, 5) for k, v in out[f'{plant}/{fault}'].items()}, flush=True)
    json.dump(dict(n_episodes=n, cells=out), open(OUT, 'w'), indent=1)
    print('wrote', os.path.relpath(OUT, ROOT))


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30)
