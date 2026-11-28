"""Experiment driver.  Every job writes results/runs/<tag>.npz with per-episode metrics.
Jobs are idempotent (skipped if the file exists), so the driver can be resumed.

usage: python3 sim/experiments.py <stage> [nproc]
stages: test | phase | heldout | stress | ablate
"""
import numpy as np, json, sys, os, time, hashlib
from multiprocessing import Pool
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
from sim.core import make_scenarios, P, SEATS, Par
from sim.sim import Sim, StudentBank, TeacherBank, Rule, NS
from sim.students import load_bank, teacher_cfgs
from sim.gov import load_gov

RES = _PKG + '/results/'
RUNS = RES + 'runs/'
os.makedirs(RUNS, exist_ok=True)

FAULT = dict(fault_rate=1.0, fault_common=0.3)
CONDS = {                                   # locked test conditions (seeds 9001..9004)
    'typical': (9001, dict(profile='typical')),
    'envelope': (9002, dict(profile='envelope')),
    'typical_faults': (9003, dict(profile='typical', **FAULT)),
    'envelope_faults': (9004, dict(profile='envelope', **FAULT)),
}
RHO = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]      # ex-ante reliability of dissent (share of common-mode faults)
DUR = [5, 10, 25, 50, 100, 250]             # fault duration (samples)

RULES_ALL = ['solo0', 'solo1', 'solo2', 'solo3', 'solo4', 'vote', 'median', 'mean', 'trimmed', 'plurality',
             'republic', 'context', 'selector', 'mixture', 'appeal', 'republic_appeal', 'context_appeal',
             'switch_matched', 'switch_full', 'random_review', 'runnerup_review', 'eta0', 'always',
             'lookahead_all', 'minimax']
RULES_CORE = ['dictator', 'vote', 'republic', 'context', 'selector', 'appeal', 'switch_matched', 'random_review',
              'runnerup_review', 'lookahead_all']


def make_rule(name, G, **over):
    ap = dict(trigger='pred', challenger='pred', kappa=G['kappa'], eta=G['eta']); ap.update(over.get('appeal', {}))
    if name == 'dictator':
        name = f"solo{G['dictator']}"
    if name.startswith('solo'):
        return Rule('solo', seat=int(name[4:]))
    if name in ('median', 'mean', 'trimmed', 'plurality', 'lookahead_all', 'minimax'):
        return Rule(name)
    if name == 'vote':
        return Rule('vote', drop=over.get('drop'))
    if name == 'republic':
        return Rule('vote', weights=G['weights'])
    if name == 'context':
        return Rule('vote', gate=G['gate'])
    if name == 'selector':
        return Rule('selector', gate=G['gate'])
    if name == 'mixture':
        return Rule('mixture', gate=G['gate'])
    if name == 'appeal':
        return Rule('vote', appeal=ap, pred=G['pred'], drop=over.get('drop'))
    if name == 'republic_appeal':
        return Rule('vote', weights=G['weights'], appeal=ap, pred=G['pred'])
    if name == 'context_appeal':
        return Rule('vote', gate=G['gate'], appeal=ap, pred=G['pred'])
    if name == 'switch_matched':
        return Rule('switch', period=G['period'], eta_s=G['eta_s'])
    if name == 'switch_full':
        return Rule('switch', period=1, eta_s=G['eta_s_full'])
    if name == 'random_review':
        return Rule('vote', appeal=dict(ap, trigger='random', challenger='random', freq=G['freq']), pred=G['pred'])
    if name == 'runnerup_review':
        return Rule('vote', appeal=dict(ap, challenger='runnerup'), pred=G['pred'])
    if name == 'eta0':
        return Rule('vote', appeal=dict(ap, eta=0.0), pred=G['pred'])
    if name == 'always':
        return Rule('vote', appeal=dict(ap, trigger='always'), pred=G['pred'])
    if name == 'farthest_always':
        return Rule('vote', appeal=dict(ap, trigger='always', challenger='farthest'), pred=G['pred'])
    raise KeyError(name)


def job(a):
    tag, seed, cond, n, tseed, bank, rname, over = a
    path = RUNS + tag + '.npz'
    if os.path.exists(path):
        return tag
    W = load_bank(RES + f'students_seed{tseed}.npz'); G = load_gov(tseed)
    cond = dict(cond); extra = {k: cond.pop(k) for k in ('delay', 'stale', 'sabot', 'H') if k in cond}
    out = {}
    for i0 in range(0, n, 100):
        m = min(100, n - i0)
        sc = make_scenarios(seed + 1000 * (i0 // 100), m, **cond)
        if 'stale' in extra:
            rng = np.random.default_rng([seed, 5]); st = np.zeros((m, P.N, NS), bool)
            seat = rng.integers(0, NS, m)
            st[np.arange(m), :, seat] = rng.random((m, P.N)) < extra['stale']
            sc['stale'] = st
        if 'sabot' in extra:
            rng = np.random.default_rng([seed, 6]); sb = np.zeros((m, P.N, NS))
            seat = rng.integers(0, NS, m)
            sb[np.arange(m), :, seat] = rng.uniform(-1, 1, (m, P.N))
            sb[sb == 0] = 1e-9
            mask = np.zeros((m, P.N, NS), bool); mask[np.arange(m), :, seat] = True
            sc['sabot'] = np.where(mask, sb, 0.0)
        b = StudentBank(m, W) if bank == 'student' else TeacherBank(m, teacher_cfgs())
        rule = make_rule(rname, G, **(over or {}))
        aud = None
        if 'H' in extra:
            from sim.core import Audit
            aud = Audit(P, H=extra['H'])
        S = Sim(sc, b, rule, seed=seed, delay=extra.get('delay', 0), audit=aud).run().summary()
        for k, v in S.items():
            out.setdefault(k, []).append(v)
    np.savez(path, **{k: np.concatenate(v) for k, v in out.items()})
    return tag


def jobs_test(n=150, seeds=(0, 1, 2)):
    J = []
    for cname, (seed, cond) in CONDS.items():
        for ts in seeds:
            for r in RULES_ALL:
                J.append((f'test_{cname}_s{ts}_student_{r}', seed, cond, n, ts, 'student', r, None))
        for r in RULES_ALL:
            J.append((f'test_{cname}_s0_teacher_{r}', seed, cond, n, 0, 'teacher', r, None))
    return J


def jobs_phase(n=40, plant='servo', base=5000, seeds=(0,), rules=RULES_CORE, rho=RHO, dur=DUR):
    J = []
    for i, rh in enumerate(rho):
        for j, d in enumerate(dur):
            cond = dict(profile='typical', fault_rate=1.0, fault_common=rh, fault_dur=d, plant=plant)
            for ts in seeds:
                for r in rules:
                    J.append((f'phase_{plant}_r{i}_d{j}_s{ts}_{r}', base + 10 * i + j, cond, n, ts, 'student', r, None))
    return J


def jobs_heldout(n=150, seeds=(0, 1, 2)):
    J = []
    for cname, cond in [('link', dict(profile='typical', plant='link')), ('link_faults', dict(profile='typical', plant='link', **FAULT))]:
        for ts in seeds:
            for r in RULES_ALL:
                J.append((f'heldout_{cname}_s{ts}_student_{r}', 9300 + (cname == 'link_faults'), cond, n, ts, 'student', r, None))
        for r in RULES_ALL:
            J.append((f'heldout_{cname}_s0_teacher_{r}', 9300 + (cname == 'link_faults'), cond, n, 0, 'teacher', r, None))
    return J


STRESS = {
    'noise_x2': dict(profile='typical', noise_scale=2.0, **FAULT),
    'noise_x5': dict(profile='typical', noise_scale=5.0, **FAULT),
    'glitch_out': dict(profile='typical', glitch_amp=(1.5, 3.0), **FAULT),          # beyond the declared bound
    'glitch_freq': dict(profile='typical', glitch_rate=6.0, **FAULT),
    'load_freq': dict(profile='typical', load_rate=6.0, **FAULT),
    'delay1': dict(profile='typical', delay=1, **FAULT),                            # one-sample actuator delay
    'inertia_out': dict(profile='envelope', J_range=(1.4, 1.7), **FAULT),          # beyond the declared range
    'stale_seat': dict(profile='typical', stale=0.3),
    'saboteur': dict(profile='typical', sabot=1),
    'unanimous': dict(profile='typical', fault_rate=1.0, fault_common=1.0, fault_size=5),
    'majority3': dict(profile='typical', fault_rate=1.0, fault_common=1.0, fault_size=3),
    'fault_rate3': dict(profile='typical', fault_rate=3.0, fault_common=0.3),
}
RULES_STRESS = ['dictator', 'vote', 'median', 'republic', 'context', 'selector', 'appeal', 'switch_matched', 'lookahead_all', 'minimax']


def jobs_stress(n=100):
    return [(f'stress_{c}_s0_{r}', 9400 + i, cond, n, 0, 'student', r, None)
            for i, (c, cond) in enumerate(STRESS.items()) for r in RULES_STRESS]


def jobs_ablate(n=100):
    J = []; G = load_gov(0)
    seed, cond = 9500, dict(profile='typical', **FAULT)
    seedE, condE = 9501, dict(profile='envelope', **FAULT)
    for sd, cd, cn in [(seed, cond, 'tf'), (seedE, condE, 'ef')]:
        for e in [0.0, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4]:
            J.append((f'abl_{cn}_eta{e:g}', sd, cd, n, 0, 'student', 'appeal', dict(appeal=dict(eta=e))))
        q = [g[1] for g in G['appeal_grid']] + list(np.quantile([g[1] for g in G['appeal_grid'] if g[1] > -1e8], [1.0])) + [G['pred_quantiles'][-1] * 3]
        for kap in sorted(set(q)) + [1e9]:
            J.append((f'abl_{cn}_kappa{kap:.4g}', sd, cd, n, 0, 'student', 'appeal', dict(appeal=dict(kappa=kap))))
        for H in [5, 10, 15, 25]:
            c2 = dict(cd); c2['H'] = H
            for r in ['appeal', 'lookahead_all']:
                J.append((f'abl_{cn}_H{H}_{r}', sd, c2, n, 0, 'student', r, None))
        for trig in ['pred', 'random', 'always']:
            for ch in ['pred', 'runnerup', 'random', 'farthest']:
                J.append((f'abl_{cn}_trig{trig}_ch{ch}', sd, cd, n, 0, 'student', 'appeal',
                          dict(appeal=dict(trigger=trig, challenger=ch, freq=G['freq']))))
        for d in range(NS):
            for r in ['vote', 'appeal']:
                J.append((f'abl_{cn}_drop{d}_{r}', sd, cd, n, 0, 'student', r, dict(drop=[d])))
        for r in ['vote', 'appeal']:
            J.append((f'abl_{cn}_drop-_{r}', sd, cd, n, 0, 'student', r, None))
        J.append((f'abl_{cn}_precedent', sd, cd, n, 0, 'student', 'appeal', dict(appeal=dict(precedent=True))))
    return J


def load(tag):
    return dict(np.load(RUNS + tag + '.npz'))


if __name__ == '__main__':
    stage = sys.argv[1]; nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    J = dict(test=jobs_test, phase=jobs_phase, heldout=jobs_heldout, stress=jobs_stress, ablate=jobs_ablate,
             phase_link=lambda: jobs_phase(plant='link', base=6000, rho=[0.0, 0.25, 0.5, 1.0], dur=[5, 25, 100, 250]),
             )[stage]()
    if os.environ.get('DRY'):                 # development dry run of the whole pipeline: never touches test seeds
        J = [('dry_' + j[0], (j[1] - 2000 if j[1] >= 9000 else j[1] + 700), j[2], 20, 0) + j[5:] for j in J if j[4] == 0]
        assert all(j[1] < 9000 for j in J)
    J = [j for j in J if not os.path.exists(RUNS + j[0] + '.npz')]
    print(stage, len(J), 'jobs', flush=True); t = time.time()
    with Pool(nproc) as pool:
        for i, tag in enumerate(pool.imap_unordered(job, J)):
            if i % 25 == 0:
                print(i, tag, round(time.time() - t), flush=True)
    print('done', round(time.time() - t))
