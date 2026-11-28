"""Third study, analysis added in revision (v4.7): two situations of the complete constitution (Figure 7) that the
block diagram does not show.

(1) Disqualification would remove every admitted command.  The residual screen (sim/confirm.py, screen_apply)
    disqualifies a flagged seat "unless that would leave no admitted seat"; in that sample no seat is disqualified,
    and the election and the audit proceed among all admitted commands.  The backup law is applied only when the
    admission check admits no command.
(2) The one-step prediction of the state box and the box of the raw measurements do not intersect.  The estimator of
    the safety layer (sim/core.py, Estimator.update) then resets the state box to the measurement box and counts the
    sample as inconsistent; admission and backup use the reset box.  An empty intersection is possible only when the
    declared model is violated, so that Theorem 1 does not apply to such a sample.

The script re-runs the repaired audit R3 on the locked episodes of every cell of the third study, exactly as
sim/gate1.py did (same seeds and batches), with read-only probes that count both situations at every sample and record
what was applied.  It also checks that the re-run reproduces the stored per-episode results in
results/gate1/locked_<plant>_<fault>_R3.npz.  No rule, plan, tuned component or stored result is changed.

usage:  python3 scripts/gate1_edge_cases.py [n_episodes_per_cell=400] [n_processes=2]
output: results/gate1_edge_cases.json  (read by scripts/make_tex_revision.py)
"""
import os, sys, json, time
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import sim.sim as SIMMOD                                                # noqa: E402
from sim.core import Estimator, accel_range                             # noqa: E402
from sim.gate1 import run, LOCKED                                       # noqa: E402
from sim.gov import load_gov                                            # noqa: E402
from sim.confirm import scenarios, cell_seed, CELLS, FAULTS, load_tuned  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'gate1_edge_cases.json')


class ProbeEstimator(Estimator):
    """Estimator of sim/core.py, unchanged, that also records whether the state-box intersection of this update was
    empty ('bad') and whether the update counted an inconsistency of any kind (state box or load cells)."""

    def update(self, yq, yv, u_prev):
        p = self.p; T = p.T; B = len(yq)
        if self.first:
            bad = np.zeros(B, bool)
        else:                                                          # the same intersection as Estimator.update
            a_lo, a_hi = accel_range(u_prev, p)
            pq_lo = self.q_lo + T * self.v_lo + 0.5 * T * T * a_lo; pq_hi = self.q_hi + T * self.v_hi + 0.5 * T * T * a_hi
            pv_lo = self.v_lo + T * a_lo; pv_hi = self.v_hi + T * a_hi
            bad = ((np.maximum(pq_lo, yq - p.NQ_BAR) > np.minimum(pq_hi, yq + p.NQ_BAR))
                   | (np.maximum(pv_lo, yv - p.NV_BAR) > np.minimum(pv_hi, yv + p.NV_BAR)))
        n0 = self.incons.copy()
        Estimator.update(self, yq, yv, u_prev)
        self.last_bad = bad; self.last_incons = (self.incons - n0) > 0
        self.last_meas = (yq - p.NQ_BAR, yq + p.NQ_BAR, yv - p.NV_BAR, yv + p.NV_BAR)


def cell_job(args):
    plant, fault, n = args
    SIMMOD.Estimator = ProbeEstimator                                   # the estimators of Sim are created from this name
    G = load_gov(0); C = dict(load_tuned()[plant], plant=plant)
    acc = dict(n=0, backup=0, none_admitted=0,
               screen_suspended=0, suspended_backup=0, suspended_flagged_winner=0, suspended_n_admitted=0,
               flagged_admitted=0,
               box_empty=0, box_empty_backup=0, box_empty_reset_ok=0, load_inconsistent=0, any_inconsistent=0)
    summ = {}
    for i0 in range(0, n, 100):                                         # batches of 100 episodes, as in sim/gate1.py job()
        m = min(100, n - i0); seed = cell_seed(LOCKED, plant, fault) + 1000 * (i0 // 100)
        sc = scenarios(seed, m, plant=plant, **FAULTS[fault])

        def hook(s, d):
            assert isinstance(s.est, ProbeEstimator)
            valid, adm, win, use_b = d['valid'], d['adm'], d['win'], d['use_b']
            flag = s.rule.st['flag']                                    # flags of this sample (residual screen)
            cand = valid & adm
            susp = cand.any(1) & ~(cand & ~flag).any(1)                 # every admitted seat flagged: screen suspended
            acc['n'] += len(win); acc['backup'] += int(use_b.sum()); acc['none_admitted'] += int((~cand.any(1)).sum())
            acc['screen_suspended'] += int(susp.sum()); acc['suspended_backup'] += int((susp & use_b).sum())
            ws = np.maximum(win, 0); ar = np.arange(len(win))
            acc['suspended_flagged_winner'] += int((susp & (win >= 0) & flag[ar, ws]).sum())
            acc['suspended_n_admitted'] += int(cand[susp].sum())
            acc['flagged_admitted'] += int((cand & flag).any(1).sum())
            e = s.est; bad = e.last_bad
            assert not (bad & ~e.last_incons).any(), 'an empty intersection was not counted as inconsistent'
            mq_lo, mq_hi, mv_lo, mv_hi = e.last_meas                    # after a reset the box is the measurement box
            reset_ok = (e.q_lo == mq_lo) & (e.q_hi == mq_hi) & (e.v_lo == mv_lo) & (e.v_hi == mv_hi)
            acc['box_empty'] += int(bad.sum()); acc['box_empty_backup'] += int((bad & use_b).sum())
            acc['box_empty_reset_ok'] += int((bad & reset_ok).sum())
            acc['load_inconsistent'] += int((e.last_incons & ~bad).sum()); acc['any_inconsistent'] += int(e.last_incons.sum())
        S = run('R3', sc, G, C, seed=seed, hook=hook)
        for key, v in S.items():
            summ.setdefault(key, []).append(np.asarray(v))
    summ = {key: np.concatenate(v) for key, v in summ.items()}
    stored = np.load(os.path.join(ROOT, 'results', 'gate1', f'locked_{plant}_{fault}_R3.npz'))
    keys = [key for key in stored.files if key in summ]
    same = all(np.array_equal(stored[key][:n], summ[key]) for key in keys)
    dmax = max(float(np.max(np.abs(stored[key][:n].astype(float) - summ[key].astype(float)))) for key in keys)
    acc['reproduces_stored'] = dict(identical=bool(same), max_abs_difference=dmax, n_fields=len(keys))
    acc['stored_incons_total'] = float(stored['incons'][:n].sum())
    return f'{plant}/{fault}', acc


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t0 = time.time(); out = {}
    with Pool(nproc) as pool:
        for key, acc in pool.imap_unordered(cell_job, [(p, f, n) for p, f in CELLS]):
            out[key] = acc
            print(f'{key:12s} screen suspended {acc["screen_suspended"]:6d}  empty box {acc["box_empty"]:6d}  backup {acc["backup"]}  '
                  f'reproduces stored: {acc["reproduces_stored"]["identical"]}  ({time.time() - t0:.0f} s)', flush=True)
    json.dump(dict(n_episodes=n, rule='R3', cells={k: out[k] for k in sorted(out)}), open(OUT, 'w'), indent=1)
    print('wrote', os.path.relpath(OUT, ROOT))
