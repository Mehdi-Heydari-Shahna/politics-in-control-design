"""Post hoc sensitivity analysis of the second study (added after its locked run, in response to internal review).

In the parliament every seat's observer and memory are driven by the command actually applied.  A standalone
controller run through that interface is therefore told the applied command including its own output fault, and
does not reject the fault as a disturbance.  Here each original controller is run as a truly standalone controller:
no back-calculation, and its memory is driven by its own (clipped, quantised) command, so that an output fault acts
as an unknown input disturbance.  Same locked episodes; no rule, plan or tuned component is changed.

usage: python3 scripts/sens_selffed.py [nproc]
"""
import numpy as np, sys, os
from multiprocessing import Pool
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
import sim.teachers as TCH
from sim.core import P, quantise
from sim.sim import Sim, TeacherBank, Rule, NS
from sim.students import teacher_cfgs
from sim.confirm import scenarios, cell_seed, CELLS, FAULTS, LOCKED, RUNS


class SelfFedBank(TeacherBank):
    def commands(self, o, x_in=None):
        u, valid = super().commands(o, x_in)
        self.own = quantise(u, self.p) * self.p.U_RES
        return u, valid

    def update(self, o, u):
        for i, s in enumerate(self.seats):
            s.update(o, self.own[:, i])


def job(a):
    plant, fault, seat = a
    path = RUNS + f'locked_{plant}_{fault}_teacher_self{seat}.npz'
    if os.path.exists(path):
        return path
    TCH.TAU_AW = 1e12
    out = {}
    for b in range(4):
        seed = cell_seed(LOCKED, plant, fault) + 1000 * b
        sc = scenarios(seed, 100, plant=plant, **FAULTS[fault])
        S = Sim(sc, SelfFedBank(100, teacher_cfgs()), Rule('solo', seat=seat), seed=seed, diag=True).run().summary()
        for k, v in S.items():
            out.setdefault(k, []).append(v)
    np.savez(path, **{k: np.concatenate(v) for k, v in out.items()})
    return path


if __name__ == '__main__':
    J = [(p, f, s) for p, f in CELLS for s in range(NS)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        for i, r in enumerate(pool.imap_unordered(job, J)):
            if i % 10 == 0:
                print(i, len(J), r, flush=True)
    L = lambda p, f, r: np.log(np.load(RUNS + f'locked_{p}_{f}_teacher_{r}.npz')['ebar'])
    for p, f in CELLS:
        gm = [float(np.exp(L(p, f, f'self{s}').mean()) * 1e6) for s in range(NS)]
        gn = [float(np.exp(L(p, f, f'nobc{s}').mean()) * 1e6) for s in range(NS)]
        b = int(np.argmin(gm))
        print(p, f, 'self-fed', np.round(gm, 2), '| applied-fed', np.round(gn, 2), '| R2/best self-fed (seat %d) %.2f' % (b, np.exp((L(p, f, 'weighted_audit_ev') - L(p, f, f'self{b}')).mean())),
              'viol', int(sum(np.load(RUNS + f'locked_{p}_{f}_teacher_self{s}.npz')['viol'].sum() for s in range(NS))))
