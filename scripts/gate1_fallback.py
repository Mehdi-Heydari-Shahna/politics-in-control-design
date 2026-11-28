"""Third study, analysis added in revision (v4.4): how often the fixed-incumbent comparator falls back on the election.

The rule R3_fixed4 keeps the disturbance-observer seat (seat 4) in office whenever its nomination is a candidate, that
is, valid, admitted, and not disqualified by the residual test; otherwise the election winner holds office for that
sample (sim/sim.py, decide(), fixed incumbent).  The script re-runs R3_fixed4 on the locked episodes of every cell of
the third study, exactly as sim/gate1.py did (same seeds and batches), with a read-only hook that counts at every sample
whether the incumbent held office and, if not, why.  It also checks that the re-run reproduces the stored per-episode
results in results/gate1/locked_<plant>_<fault>_R3_fixed4.npz.

usage:  python3 scripts/gate1_fallback.py [n_episodes_per_cell=400] [n_processes=2]
output: results/gate1_fallback.json  (read by scripts/make_tex_revision.py)
"""
import os, sys, json, time
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sim.gate1 import run, LOCKED                                       # noqa: E402
from sim.gov import load_gov                                            # noqa: E402
from sim.confirm import scenarios, cell_seed, CELLS, FAULTS, load_tuned  # noqa: E402

INC = 4                                                                 # the fixed incumbent: disturbance-observer seat
OUT = os.path.join(ROOT, 'results', 'gate1_fallback.json')


def cell_job(args):
    plant, fault, n = args
    G = load_gov(0); C = dict(load_tuned()[plant], plant=plant)
    acc = dict(n=0, fb=0, fb_disq=0, fb_notadm=0, fb_abst=0, fb_nocand=0, fb_fault4=0, fault4=0, src_not4=0,
               heard=0, upheld=0, fb_upheld=0)
    summ = {}
    for i0 in range(0, n, 100):                                         # batches of 100 episodes, as in sim/gate1.py job()
        m = min(100, n - i0); seed = cell_seed(LOCKED, plant, fault) + 1000 * (i0 // 100)
        sc = scenarios(seed, m, plant=plant, **FAULTS[fault])

        def hook(s, d):
            k = s.k - 1
            win, valid, adm = d['win'], d['valid'], d['adm']
            fb = win != INC                                             # the incumbent did not hold office
            nocand = win == -1                                          # no candidate at all (backup law)
            f4 = np.abs(s.sc['fault'][:, k, INC]) > 0 if 'fault' in s.sc else np.zeros(len(win), bool)
            acc['n'] += len(win); acc['fb'] += int(fb.sum())
            acc['fb_disq'] += int((fb & adm[:, INC] & valid[:, INC] & ~nocand).sum())   # candidate removed by the residual test
            acc['fb_notadm'] += int((fb & ~adm[:, INC] & valid[:, INC]).sum())         # nomination refused by the admission check
            acc['fb_abst'] += int((fb & ~valid[:, INC]).sum())                          # incumbent abstained
            acc['fb_nocand'] += int(nocand.sum())
            acc['fb_fault4'] += int((fb & f4).sum()); acc['fault4'] += int(f4.sum())
            acc['src_not4'] += int((np.asarray(d['src']) != INC).sum())
            acc['heard'] += int(d['heard'].sum()); acc['upheld'] += int(d['upheld'].sum())
            acc['fb_upheld'] += int((fb & d['upheld']).sum())
        S = run('R3_fixed4', sc, G, C, seed=seed, hook=hook)
        for key, v in S.items():
            summ.setdefault(key, []).append(np.asarray(v))
    summ = {key: np.concatenate(v) for key, v in summ.items()}
    stored = np.load(os.path.join(ROOT, 'results', 'gate1', f'locked_{plant}_{fault}_R3_fixed4.npz'))
    keys = [key for key in stored.files if key in summ]
    same = all(np.array_equal(stored[key][:n], summ[key]) for key in keys)
    dmax = max(float(np.max(np.abs(stored[key][:n].astype(float) - summ[key].astype(float)))) for key in keys)
    acc['reproduces_stored'] = dict(identical=bool(same), max_abs_difference=dmax, n_fields=len(keys))
    return f'{plant}/{fault}', acc


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t0 = time.time(); out = {}
    with Pool(nproc) as pool:
        for key, acc in pool.imap_unordered(cell_job, [(p, f, n) for p, f in CELLS]):
            out[key] = acc
            print(f'{key:12s} fallback {100 * acc["fb"] / acc["n"]:.2f}% of samples, reproduces stored: '
                  f'{acc["reproduces_stored"]["identical"]}  ({time.time() - t0:.0f} s)', flush=True)
    json.dump(dict(n_episodes=n, cells={k: out[k] for k in sorted(out)}), open(OUT, 'w'), indent=1)
    print('wrote', os.path.relpath(OUT, ROOT))
