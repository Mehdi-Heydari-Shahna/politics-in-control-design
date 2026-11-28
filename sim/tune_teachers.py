"""Equal-budget tuning of the five teachers on development scenarios (seed 101).
Each seat: default + 32 log-uniform random configurations, scored as sole ruler by the
geometric-mean primary endpoint subject to a command-variation guard."""
import numpy as np, json, sys, time
from multiprocessing import Pool
import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
from sim.core import make_scenarios, SEATS
from sim.teachers import CLASSES
from sim.sim import Sim, TeacherBank, Rule

BUDGET = 32; TV_GUARD = 0.03; NDEV = 48

def score(args):
    seat, cfg = args
    sc = make_scenarios(101, NDEV)
    cfgs = [None] * 5; cfgs[seat] = cfg
    try:
        s = Sim(sc, TeacherBank(NDEV, cfgs), Rule('solo', seat=seat)).run()
    except Exception as e:
        return dict(seat=seat, cfg=cfg, gm=float('inf'), tv=float('inf'), err=str(e))
    S = s.summary()
    return dict(seat=seat, cfg=cfg, gm=float(np.exp(np.log(S['ebar']).mean())), tv=float(S['tv'].mean()),
                backup=float(S['backup'].mean()), abst=float(S['abst'].mean()), emax=float(S['emax'].max()))

if __name__ == '__main__':
    jobs = []
    for i, cls in enumerate(CLASSES):
        rng = np.random.default_rng([101, i])       # independent stream per seat
        jobs.append((i, dict(cls.default)))
        for _ in range(BUDGET):
            c = dict(cls.default)
            for k, (lo, hi) in cls.space.items():
                c[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            jobs.append((i, c))
    t = time.time()
    with Pool(2) as pool:
        res = pool.map(score, jobs, chunksize=4)
    out = {}
    for i, name in enumerate(SEATS):
        rs = [r for r in res if r['seat'] == i]
        ok = [r for r in rs if r['tv'] <= TV_GUARD and r.get('abst', 0) < 0.02]
        best = min(ok, key=lambda r: r['gm'])
        out[name] = dict(best=best, default=rs[0], n_eval=len(rs), n_pass=len(ok))
        print(name, 'default gm %.3e tv %.3f' % (rs[0]['gm'], rs[0]['tv']), '| best gm %.3e tv %.4f emax %.3f' % (best['gm'], best['tv'], best['emax']), 'pass', len(ok), best['cfg'])
    json.dump(out, open(_PKG + '/results/teacher_tuning.json', 'w'), indent=1)
    print('time', time.time() - t)
