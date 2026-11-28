"""Sensitivity analysis added after the second review round (post hoc, disclosed in plan/deviations.md).
(1) Sole rulers without back-calculation: a sole ruler needs no bumpless transfer, and back-calculation makes a
    seat follow its own injected output bias.  Teacher bank, the same locked episodes.
(2) Fault-free seat: each teacher as sole ruler on the fault conditions with the fault program removed
    (what a trusted, fault-immune controller would achieve; an upper bound for rules that select among faulty seats)."""
import numpy as np, json, sys
import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
import sim.teachers as T
from sim.core import make_scenarios
from sim.sim import Sim, TeacherBank, Rule
from sim.students import teacher_cfgs
from sim.experiments import CONDS, RES, RUNS

cf = teacher_cfgs(); out = {}
def run(seed, cond, seat, n=150):
    e = []
    for i0 in range(0, n, 100):
        m = min(100, n - i0)
        sc = make_scenarios(seed + 1000 * (i0 // 100), m, **cond)
        e.append(Sim(sc, TeacherBank(m, cf), Rule('solo', seat=seat), seed=seed).run().summary()['ebar'])
    return np.log(np.concatenate(e))
for cname, (seed, cond) in CONDS.items():
    T.TAU_AW = 1e12                                   # back-calculation off
    for seat in range(5):
        out[f'nobc_{cname}_solo{seat}'] = run(seed, cond, seat).tolist()
    T.TAU_AW = 0.02
    chk = run(seed, cond, 0); ref = np.log(np.load(RUNS + f'test_{cname}_s0_teacher_solo0.npz')['ebar'])
    out[f'check_{cname}'] = float(np.max(np.abs(chk - ref)))          # reproduces the stored locked result
    if 'fault_rate' in cond:
        c2 = {k: v for k, v in cond.items() if not k.startswith('fault')}
        for seat in range(5):
            out[f'faultfree_{cname}_solo{seat}'] = run(seed, c2, seat).tolist()
    print(cname, 'reproduction error', out[f'check_{cname}'], flush=True)
json.dump(out, open(RES + 'sens_backcalc.json', 'w'))
L = lambda c, r: np.log(np.load(RUNS + f'test_{c}_s0_teacher_{r}.npz')['ebar'])
for c in CONDS:
    best = min(range(5), key=lambda s: np.mean(out[f'nobc_{c}_solo{s}']))
    print(c, 'gm solo (stored, with bc):', [round(float(np.exp(L(c, f'solo{s}').mean())) * 1e6, 2) for s in range(5)],
          '| without bc:', [round(float(np.exp(np.mean(out[f'nobc_{c}_solo{s}']))) * 1e6, 2) for s in range(5)],
          '| appeal', round(float(np.exp(L(c, 'appeal').mean())) * 1e6, 2), 'republic_appeal', round(float(np.exp(L(c, 'republic_appeal').mean())) * 1e6, 2),
          '| fault-free:', [round(float(np.exp(np.mean(out[f'faultfree_{c}_solo{s}']))) * 1e6, 2) for s in range(5)] if f'faultfree_{c}_solo0' in out else '')
