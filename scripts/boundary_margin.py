"""Post hoc analysis (added after the gate-1 locked run, in response to review): when does an error in the velocity
evidence reverse the verdict of the audit?

The verdict is the sign of the decision margin  D = J(incumbent) - J(challenger) - eta.  To first order an evidence
error delta changes the margin by S * delta, with S = dD/dv evaluated on fault-free evidence, so a reversal requires
|S delta| > |D| and a shift against the sign of D.  For every heard appeal during a velocity-sensor fault (frozen
second-study rule without evidence test, the locked episodes of sim/gate1.py boundary_locked) the script records the
fault-free margin D0, its sensitivity S, the actual margin D1 and the offset delta, and compares predicted with
actual reversals.  No rule, plan or tuned component is changed."""
import numpy as np, json, sys
import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
from sim.core import P, Estimator
from sim.sim import Sim, TeacherBank
from sim.students import teacher_cfgs
from sim.gov import load_gov
from sim.confirm import scenarios, cell_seed, FAULTS, PLANTS, load_tuned, conf_rule, RES
from sim.gate1 import LOCKED, KFILE
B = int(sys.argv[1]) if len(sys.argv) > 1 else 200
G = load_gov(0); K = json.load(open(KFILE))['kappa']; eta = G['eta']; rec = {k: [] for k in ('D0', 'D1', 'S', 'delta', 'sep', 'cell', 'up')}
for ci, (plant, fault) in enumerate([(p, f) for p in PLANTS for f in ('vout', 'vin')]):
    seed = cell_seed(LOCKED, plant, fault) + 500
    sc = scenarios(seed, B, plant=plant, **FAULTS[fault])
    S = Sim(sc, TeacherBank(B, teacher_cfgs()), conf_rule('republic_appeal', G, load_tuned()[plant]), seed=seed, diag=True)
    orc = Estimator(B, P); ar = np.arange(B); up = [np.zeros(B)]; allr = np.arange(B)

    def hook(s, d):
        k = s.k - 1; o = d['o']; dl = s.sc['sens_v'][:, k]
        orc.update(o['yq'] - s.sc['sens_q'][:, k], o['yv'] - dl, up[0]); up[0] = d['u'].copy()
        ch = d['chal']; w = d['win']; m = d['heard'] & (ch >= 0) & (w >= 0) & (dl != 0)
        if m.any():
            cm = d['cmd_q'] * P.U_RES; chc = np.maximum(ch, 0); wc = np.maximum(w, 0); H = s.audit.H
            a = (o['r'], o['rv'], o['ra_pre'][:, :H])
            J0 = s.audit.cost(orc, cm, *a); J1 = s.audit.cost(s.est, cm, *a)
            e2 = orc.copy_rows(allr); e2.v_lo = e2.v_lo + 0.02; e2.v_hi = e2.v_hi + 0.02; J2 = s.audit.cost(e2, cm, *a)
            D = lambda J: J[ar, wc] - J[ar, chc] - eta
            sep = np.abs(cm[ar, chc] - cm[ar, wc]); ok = m & (sep > 0)
            for kk, v in (('D0', D(J0)), ('D1', D(J1)), ('S', (D(J2) - D(J0)) / 0.02), ('delta', dl), ('sep', sep), ('cell', np.full(B, ci)), ('up', d['upheld'].astype(float))):
                rec[kk].append(v[ok])
    S.run(hook=hook); print(plant, fault, 'done', flush=True)
R = {k: np.concatenate(v) for k, v in rec.items()}
np.savez(RES + 'gate1_margin.npz', **R)
D0, D1, Sg, dl, sep = R['D0'], R['D1'], R['S'], R['delta'], R['sep']
flip = np.sign(D1) != np.sign(D0); pred = np.sign(D0 + Sg * dl) != np.sign(D0)
y = np.abs(Sg * dl) / np.maximum(np.abs(D0), 1e-300); x = K * np.abs(dl) / sep
out = dict(n=int(len(D0)), check_upheld=float(((D1 >= 0) == (R['up'] > 0.5)).mean()), flip_rate=float(flip.mean()), accuracy=float((pred == flip).mean()),
           flip_given_pred=float(flip[pred].mean()), flip_given_notpred=float(flip[~pred].mean()), share_pred=float(pred.mean()),
           flip_y_below1=float(flip[y < 1].mean()), n_y_below1=int((y < 1).sum()), flip_y_above1=float(flip[y > 1].mean()),
           flip_x_below_half=float(flip[x < 0.5].mean()), n_x_below_half=int((x < 0.5).sum()), bins_y=[], bins_x=[])
for name, z in (('bins_y', y), ('bins_x', x)):
    for lo, hi in zip([0, 0.125, 0.25, 0.5, 1, 2, 4, 8], [0.125, 0.25, 0.5, 1, 2, 4, 8, 1e30]):
        m = (z >= lo) & (z < hi)
        out[name].append(dict(lo=lo, hi=min(hi, 999), n=int(m.sum()), flip=float(flip[m].mean()) if m.any() else None, pred=float(pred[m].mean()) if m.any() else None))
json.dump(out, open(RES + 'gate1_margin.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if not k.startswith('bins')})); print('y:', [(b['lo'], b['n'], None if b['flip'] is None else round(b['flip'], 3)) for b in out['bins_y']])
print('x:', [(b['lo'], b['n'], None if b['flip'] is None else round(b['flip'], 3)) for b in out['bins_x']])
