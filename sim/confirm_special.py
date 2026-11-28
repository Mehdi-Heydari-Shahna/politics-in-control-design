"""Event-aligned traces for the confirmatory study (figure only; no hypothesis depends on them).

For the first 100 episodes of each velocity-sensor-fault cell, the absolute tracking error of selected rules is
averaged over all sensor-fault events that last at least 150 samples (300 ms), aligned to fault onset.
Episodes and events are selected by this rule alone.

usage: python3 sim/confirm_special.py locked|pilot
"""
import numpy as np, sys, json
import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
import sim.teachers as TCH
from sim.confirm import (scenarios, conf_rule, cell_seed, FAULTS, LOCKED, DEV_PILOT, load_tuned, RES)
from sim.sim import Sim, TeacherBank
from sim.students import teacher_cfgs
from sim.gov import load_gov

PREFIX = sys.argv[1] if len(sys.argv) > 1 else 'locked'
BASE = LOCKED if PREFIX == 'locked' else DEV_PILOT
PRE, POST, MINDUR = 50, 200, 150
G = load_gov(0); T = load_tuned(); out = {}
for plant in ('servo', 'flex'):
    for fault in ('vout', 'vin'):
        B = 100 if PREFIX == 'locked' else 40
        seed = cell_seed(BASE, plant, fault)
        sc = scenarios(seed, B, plant=plant, **FAULTS[fault])
        ev = [(i, k, n) for i in range(B) for (k, n, off) in sc['ev_sens'][i] if n >= MINDUR and k >= PRE and k + POST < sc['tau'].shape[1]]
        rules = dict(R1='republic_appeal', R2='weighted_audit_ev', standalone=f"nobc{T[plant]['best_nobc']}",
                     fixed=f"fixedev{T[plant]['incumbent']}", residual='residual', tol='weighted_audit_ev')
        for tag, r in rules.items():
            TCH.TAU_AW = 1e12 if r.startswith('nobc') else 0.02
            over = dict(ev_gamma=0.15) if tag == 'tol' else {}
            S = Sim(sc, TeacherBank(B, teacher_cfgs()), conf_rule(r, G, T[plant], **over), seed=seed, diag=True)
            E = np.zeros((B, S.p.N)); BAR = np.zeros((B, S.p.N)); UP = np.zeros((B, S.p.N))

            def hook(s, d):
                k = s.k - 1
                E[:, k] = np.abs(d['o']['yq'] - s.sc['sens_q'][:, k] - s.sc['nq'][:, k] - s.sc['r'][:, k])   # true error
                BAR[:, k] = d.get('barred', 0); UP[:, k] = d['upheld']
            S.run(hook=hook)
            TCH.TAU_AW = 0.02
            al = lambda X: np.mean([X[i, k - PRE:k + POST] for i, k, n in ev], 0)
            out[f'{plant}_{fault}_{tag}_e'] = al(E); out[f'{plant}_{fault}_{tag}_barred'] = al(BAR); out[f'{plant}_{fault}_{tag}_upheld'] = al(UP)
        out[f'{plant}_{fault}_n_events'] = len(ev)
        print(plant, fault, 'events', len(ev), {t: round(float(out[f'{plant}_{fault}_{t}_e'][PRE:].mean() * 1e3), 2) for t in rules}, flush=True)
out['t_ms'] = (np.arange(-PRE, POST)) * 2.0
np.savez(RES + f'confirm_events_{PREFIX}.npz', **out)
