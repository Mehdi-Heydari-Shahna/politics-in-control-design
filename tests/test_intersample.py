"""Step 4 of the proof of Theorem 1 (between samples).  For states in certified boxes and any command that is admitted
or is the backup command, position and velocity stay within their limits at every time inside the sample, for random
inertias and loads of the declared model.  Written for the IEEE Control Systems version; tests frozen code only."""
import sys
import numpy as np
import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
from sim.core import P, admit, backup, in_family


def test_limits_hold_between_samples():
    p = P; rng = np.random.default_rng(11); n = 300000
    v = rng.uniform(-p.V_BAR, p.V_BAR, n)
    edge = p.Q_BAR - (p.T * np.abs(v) + v**2 / (2 * p.A_B))
    q = np.where(rng.random(n) < 0.5, np.sign(v) * (edge - np.abs(rng.normal(0, 0.02, n))), rng.uniform(-p.Q_BAR, p.Q_BAR, n))
    wq = rng.uniform(0, 2 * p.NQ_BAR, n); wv = rng.uniform(0, 2 * p.NV_BAR, n)
    box = (q, q + wq, v, v + wv); inC = in_family(*box, p)
    u = rng.uniform(-p.U_BAR, p.U_BAR, n); ok, _ = admit(box, u, p)
    u = np.where(ok, u, backup(box, p))                       # admitted nomination, otherwise the backup command
    q0 = q + rng.random(n) * wq; v0 = v + rng.random(n) * wv  # a state consistent with the box
    a = rng.uniform(p.TH_LO, p.TH_HI, n) * (u - rng.uniform(-p.L_BAR, p.L_BAR, n))
    worst_q = np.zeros(n); worst_v = np.zeros(n)
    for t in np.linspace(0, p.T, 41):
        worst_q = np.maximum(worst_q, np.abs(q0 + v0 * t + 0.5 * a * t**2)); worst_v = np.maximum(worst_v, np.abs(v0 + a * t))
    ts = np.clip(np.where(a != 0, -v0 / np.where(a != 0, a, 1), 0), 0, p.T)   # velocity reversal inside the sample
    worst_q = np.maximum(worst_q, np.abs(q0 + v0 * ts + 0.5 * a * ts**2))
    assert inC.sum() > 100000
    assert np.all(worst_q[inC] <= p.Q_BAR + 1e-12) and np.all(worst_v[inC] <= p.V_BAR + 1e-12)
