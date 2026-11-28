"""The simulator extended for the second study must reproduce stored first-study locked runs bit-for-bit.
usage: python3 tests/test_regression.py"""
import sys, numpy as np
import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
from sim.core import make_scenarios
from sim.sim import Sim, StudentBank, TeacherBank
from sim.students import load_bank, teacher_cfgs
from sim.gov import load_gov
from sim.experiments import CONDS, make_rule, RUNS
G = load_gov(0); W = load_bank(_PKG + '/results/students_seed0.npz'); cf = teacher_cfgs()
worst = 0.0; n = 0
for c in ['envelope_faults', 'typical']:
    seed, cond = CONDS[c]
    sc = make_scenarios(seed, 100, **cond)
    for bank in ['student', 'teacher']:
        for r in ['solo0', 'vote', 'appeal', 'republic_appeal', 'context_appeal', 'switch_matched', 'selector', 'median', 'runnerup_review', 'lookahead_all']:
            b = StudentBank(100, W) if bank == 'student' else TeacherBank(100, cf)
            S = Sim(sc, b, make_rule(r, G), seed=seed).run().summary()
            ref = np.load(RUNS + f'test_{c}_s0_{bank}_{r}.npz')
            worst = max(worst, max(float(np.max(np.abs(S[k] - ref[k][:100]))) for k in ref.files)); n += 1
print('runs compared:', n, 'largest absolute difference in any stored metric:', worst)
assert worst == 0.0
print('PASS')
