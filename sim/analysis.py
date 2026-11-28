"""Analysis of the locked results according to plan/analysis_plan.md.
Writes results/summary.json (every number quoted in the paper) and source-data CSVs in results/source/.

usage: python3 sim/analysis.py [prefix]      (prefix 'dry_' analyses the development dry run)
"""
import numpy as np, json, sys, os, csv
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
from sim.experiments import (RUNS, RES, CONDS, RULES_ALL, RULES_CORE, RHO, DUR, STRESS, RULES_STRESS)
from sim.core import P, SEATS

PRE = sys.argv[1] if len(sys.argv) > 1 else ''
SEEDS = (0,) if PRE else (0, 1, 2)
SRC = RES + ('source_dry/' if PRE else 'source/')
os.makedirs(SRC, exist_ok=True)
NB = 10000
from sim.labels import LABEL, RIVALS, MECH, CTRL
rng = np.random.default_rng(20261122)


def L(tag):
    return dict(np.load(RUNS + PRE + tag + '.npz'))


def gov(ts):
    return json.load(open(RES + f'gov_seed{ts}.json'))


def run(cond, ts, bank, rule, kind='test'):
    if rule == 'dictator':
        rule = f"solo{gov(ts)['dictator']}"
    return L(f'{kind}_{cond}_s{ts}_{bank}_{rule}')


def logE(cond, rule, bank='student', seeds=SEEDS, kind='test'):
    """log endpoint per episode, averaged over training replicates."""
    return np.mean([np.log(run(cond, ts, bank, rule, kind)['ebar']) for ts in seeds], 0)


def boot(d, nb=NB):
    n = len(d); idx = rng.integers(0, n, (nb, n))
    m = d[idx].mean(1)
    return dict(est=float(d.mean()), lo=float(np.quantile(m, 0.025)), hi=float(np.quantile(m, 0.975)),
                up95=float(np.quantile(m, 0.95)), lo95=float(np.quantile(m, 0.05)), ratio=float(np.exp(d.mean())),
                ratio_lo=float(np.exp(np.quantile(m, 0.025))), ratio_hi=float(np.exp(np.quantile(m, 0.975))),
                p_gt0=float((m >= 0).mean()), n=int(n))


def contrast(a, b, conds=tuple(CONDS), bank='student', seeds=SEEDS, kind='test'):
    d = np.concatenate([logE(c, a, bank, seeds, kind) - logE(c, b, bank, seeds, kind) for c in conds])
    return boot(d)


def metric(cond, rule, key, bank='student', seeds=SEEDS, kind='test'):
    return np.mean([run(cond, ts, bank, rule, kind)[key] for ts in seeds], 0)


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.zeros(m); run_max = 0
    for r, i in enumerate(order):
        run_max = max(run_max, (m - r) * ps[i]); adj[i] = min(1.0, run_max)
    return adj.tolist()


S = {'prefix': PRE, 'seeds': list(SEEDS)}
conds = list(CONDS)

# ---------------------------------------------------------------- table of all rules
tab = {}
for bank in ['student', 'teacher']:
    for r in RULES_ALL + ['dictator']:
        seeds = SEEDS if bank == 'student' else (0,)
        row = {}
        for c in conds:
            le = logE(c, r, bank, seeds)
            row[c] = dict(gm=float(np.exp(le.mean())), rms_mrad=float(1e3 * metric(c, r, 'rms', bank, seeds).mean()),
                          emax=float(np.max([run(c, ts, bank, r)['emax'].max() for ts in seeds])))
        allE = np.concatenate([logE(c, r, bank, seeds) for c in conds])
        for c in conds:
            row[c].update(upheld=float(metric(c, r, 'upheld', bank, seeds).mean()), backup=float(metric(c, r, 'backup', bank, seeds).mean()), abst=float(metric(c, r, 'abst', bank, seeds).mean()))
        row['pooled'] = dict(gm=float(np.exp(allE.mean())),
                             rms_mrad=float(1e3 * np.mean([metric(c, r, 'rms', bank, seeds).mean() for c in conds])))
        g = {}
        for k in ['viol', 'unsound', 'out_family', 'incons']:
            g[k] = float(sum(run(c, ts, bank, r)[k].sum() for c in conds for ts in seeds))
        for k in ['tv', 'effort', 'backup', 'heard', 'upheld', 'n_eval', 'rej', 'abst', 'noadm']:
            g[k] = float(np.mean([metric(c, r, k, bank, seeds).mean() for c in conds]))
        row['guards'] = g
        tab[f'{bank}/{r}'] = row
S['table'] = tab
S['dictator_seat'] = [gov(ts)['dictator'] for ts in SEEDS]
S['gov'] = {ts: {k: gov(ts)[k] for k in ['kappa', 'eta', 'freq', 'period', 'eta_s', 'weights', 'solo_dev', 'vote_dev', 'pred_corr',
                                         'pred_sign_acc', 'gate_val_loss', 'n_points', 'label_best_share', 'pilot_sd_appeal_vs_vote']}
            for ts in SEEDS}
ev = tab['student/vote']['guards']['effort']
S['guard_pass'] = {r: bool(tab[f'student/{r}']['guards']['viol'] == 0 and tab[f'student/{r}']['guards']['unsound'] == 0
                           and tab[f'student/{r}']['guards']['tv'] <= 0.05 and tab[f'student/{r}']['guards']['effort'] <= 1.2 * ev)
                   for r in RULES_ALL}
S['n_samples_total'] = int(sum(len(run(c, ts, 'student', 'appeal')['ebar']) for c in conds for ts in SEEDS) * P.N)

# ---------------------------------------------------------------- H1, H2
H1 = {}
for r in RIVALS + MECH + CTRL + [f'solo{i}' for i in range(5)]:
    c = contrast('appeal', r)
    c['per_cond'] = {cd: contrast('appeal', r, (cd,)) for cd in conds}
    c['per_seed'] = {ts: contrast('appeal', r, seeds=(ts,))['est'] for ts in SEEDS}
    # sensitivity: ratio of arithmetic means and of 90th percentiles of the endpoint
    ea = np.concatenate([np.exp(logE(cd, 'appeal')) for cd in conds]); eb = np.concatenate([np.exp(logE(cd, r)) for cd in conds])
    c['ratio_arith'] = float(ea.mean() / eb.mean()); c['ratio_p90'] = float(np.quantile(ea, 0.9) / np.quantile(eb, 0.9))
    c['teacher'] = contrast('appeal', r, bank='teacher', seeds=(0,))
    H1[r] = c
S['contrasts'] = H1
S['H1'] = dict(margin=float(np.log(0.95)), per_rival={r: bool(H1[r]['up95'] < np.log(0.95)) for r in RIVALS},
               holds=bool(all(H1[r]['up95'] < np.log(0.95) for r in RIVALS) and S['guard_pass']['appeal']))
ps = [H1[r]['p_gt0'] for r in MECH]; adj = holm(ps)
S['H2'] = {r: dict(p=ps[i], p_holm=adj[i], superior=bool(adj[i] < 0.05),
                   equivalent=bool(H1[r]['lo95'] > np.log(0.95) and H1[r]['up95'] < -np.log(0.95))) for i, r in enumerate(MECH)}
S['appeal_vs_vote_superior'] = bool(H1['vote']['up95'] < 0)
S['factorial'] = {b: dict(contrast(a, b), per_cond={cd: contrast(a, b, (cd,)) for cd in conds}, teacher=contrast(a, b, bank='teacher', seeds=(0,)))
                  for a, b in [('appeal', 'vote'), ('republic_appeal', 'republic'), ('context_appeal', 'context')]}
S['best_vs'] = {r: contrast('republic_appeal', r) for r in ['appeal', 'context_appeal', 'switch_matched', 'lookahead_all', 'selector', 'dictator', 'republic']}
best_rival = min(RIVALS, key=lambda r: tab[f'student/{r}']['pooled']['gm'])
S['best_rival'] = best_rival
with open(SRC + 'fig4_contrasts.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['rule', 'label', 'group', 'log_ratio', 'ci_lo', 'ci_hi', 'ratio', 'ratio_lo', 'ratio_hi'] + conds)
    for r in RIVALS + MECH[1:] + CTRL:
        grp = 'rival' if r in RIVALS else ('mechanism' if r in MECH else 'control')
        w.writerow([r, LABEL[r], grp, H1[r]['est'], H1[r]['lo'], H1[r]['hi'], H1[r]['ratio'], H1[r]['ratio_lo'], H1[r]['ratio_hi']]
                   + [H1[r]['per_cond'][c]['est'] for c in conds])
with open(SRC + 'table_rules.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['bank', 'rule', 'label'] + [f'gm_{c}' for c in conds] + ['gm_pooled', 'rms_mrad_pooled', 'tv', 'effort', 'n_eval', 'heard', 'upheld', 'backup', 'viol', 'unsound'])
    for k, row in tab.items():
        b, r = k.split('/'); g = row['guards']
        w.writerow([b, r, LABEL.get(r, r)] + [row[c]['gm'] for c in conds] + [row['pooled']['gm'], row['pooled']['rms_mrad'], g['tv'], g['effort'],
                                                                                 g['n_eval'], g['heard'], g['upheld'], g['backup'], g['viol'], g['unsound']])

# ---------------------------------------------------------------- phase maps (H3)
def phase(plant, rho, dur, ts=0):
    out = {}
    for r in RULES_CORE:
        A = np.zeros((len(rho), len(dur), 0)).tolist()
        arr = []
        for i in range(len(rho)):
            row = []
            for j in range(len(dur)):
                row.append(np.log(L(f'phase_{plant}_r{i}_d{j}_s{ts}_{r}')['ebar']))
            arr.append(row)
        out[r] = np.array(arr)                     # (rho, dur, n)
    return out


def phase_effects(Pm, rho, dur, rival):
    d = Pm['appeal'] - Pm[rival]
    eff = d.mean(2); n = d.shape[2]
    idx = rng.integers(0, n, (2000, n))
    bs = np.stack([d[:, :, ix].mean(2) for ix in idx])                 # (nb, rho, dur)
    X = np.column_stack([np.ones(eff.size), np.repeat(rho, len(dur)), np.tile(np.log(dur), len(rho))])
    beta = np.linalg.lstsq(X, eff.ravel(), rcond=None)[0]
    bb = np.stack([np.linalg.lstsq(X, b.ravel(), rcond=None)[0] for b in bs])
    return dict(effect=eff.tolist(), lo=np.quantile(bs, 0.025, 0).tolist(), hi=np.quantile(bs, 0.975, 0).tolist(),
                beta=beta.tolist(), beta_lo=np.quantile(bb, 0.025, 0).tolist(), beta_hi=np.quantile(bb, 0.975, 0).tolist()), beta


try:
    Pm = phase('servo', RHO, DUR)
    S['phase'] = {'rho': RHO, 'dur': DUR}
    betas = {}
    for rv in ['vote', 'dictator', 'republic', 'selector', 'switch_matched', 'runnerup_review', 'random_review', 'lookahead_all', 'context']:
        S['phase'][rv], betas[rv] = phase_effects(Pm, np.array(RHO), np.array(DUR), rv)
    S['phase']['gm'] = {r: np.exp(Pm[r].mean(2)).tolist() for r in RULES_CORE}
    # best non-audit rule per cell (description only)
    na = ['dictator', 'vote', 'republic', 'context', 'selector']
    S['phase']['best_nonaudit'] = [[na[int(np.argmin([Pm[r][i, j].mean() for r in na]))] for j in range(len(DUR))] for i in range(len(RHO))]
    rho_l, dur_l = [0.0, 0.25, 0.5, 1.0], [5, 25, 100, 250]
    Pl = phase('link', rho_l, dur_l)
    S['phase_link'] = {'rho': rho_l, 'dur': dur_l}
    for rv in ['vote', 'dictator', 'republic', 'selector', 'switch_matched']:
        e, _ = phase_effects(Pl, np.array(rho_l), np.array(dur_l), rv)
        Xl = np.column_stack([np.ones(16), np.repeat(rho_l, 4), np.tile(np.log(dur_l), 4)])
        pred = Xl @ betas[rv]; obs = np.array(e['effect']).ravel()
        # prediction from the same cell of the servo map
        same = np.array(S['phase'][rv]['effect'])[np.ix_([RHO.index(x) for x in rho_l], [DUR.index(x) for x in dur_l])].ravel()
        maj = np.sign(np.sum(np.sign(same)))
        from scipy.stats import binomtest
        kfit = int(np.sum(np.sign(pred) == np.sign(obs))); ci = binomtest(kfit, 16).proportion_ci(0.95, method='exact')
        e.update(fit_k=kfit, fit_ci=[float(ci.low), float(ci.high)], maj_fit=int(max(np.sum(np.sign(obs) < 0), np.sum(np.sign(obs) > 0))))
        e.update(pred_fit=pred.tolist(), sign_acc_fit=float(np.mean(np.sign(pred) == np.sign(obs))),
                 sign_acc_cell=float(np.mean(np.sign(same) == np.sign(obs))), sign_acc_majority=float(np.mean(maj == np.sign(obs))),
                 corr_cell=float(np.corrcoef(same, obs)[0, 1]), n_cells=16)
        S['phase_link'][rv] = e
    S['phase_link']['gm'] = {r: np.exp(Pl[r].mean(2)).tolist() for r in RULES_CORE}
except FileNotFoundError as e:
    print('phase maps missing:', e)

# ---------------------------------------------------------------- held-out plant, stress, ablations
try:
    ho = {}
    for cname in ['link', 'link_faults']:
        ho[cname] = {r: float(np.exp(logE(cname, r, kind='heldout').mean())) for r in RULES_ALL + ['dictator']}
        ho[cname + '_teacher'] = {r: float(np.exp(logE(cname, r, 'teacher', (0,), kind='heldout').mean())) for r in RULES_ALL + ['dictator']}
        ho[cname + '_contrast'] = {r: contrast('appeal', r, (cname,), kind='heldout') for r in RIVALS + MECH + CTRL}
        ho[cname + '_guards'] = {r: {k: float(sum(run(cname, ts, 'student', r, 'heldout')[k].sum() for ts in SEEDS)) for k in ['viol', 'unsound', 'incons']}
                                 for r in ['appeal', 'vote', 'dictator']}
    S['heldout'] = ho
except FileNotFoundError as e:
    print('heldout missing:', e)
try:
    st = {}
    for c in STRESS:
        st[c] = {}
        for r in RULES_STRESS:
            d = L(f'stress_{c}_s0_{r}')
            st[c][r] = dict(gm=float(np.exp(np.log(d['ebar']).mean())), viol=float(d['viol'].sum()), unsound=float(d['unsound'].sum()),
                            incons=float(d['incons'].sum()), backup=float(d['backup'].mean()), emax=float(d['emax'].max()),
                            abst=float(d['abst'].mean()))
        for r in ['vote', 'dictator', 'switch_matched', 'republic', 'lookahead_all']:
            st[c]['appeal_vs_' + r] = boot(np.log(L(f'stress_{c}_s0_appeal')['ebar']) - np.log(L(f'stress_{c}_s0_{r}')['ebar']))
    S['stress'] = st
except FileNotFoundError as e:
    print('stress missing:', e)
try:
    ab = {}
    import glob
    for f in sorted(glob.glob(RUNS + PRE + 'abl_*.npz')):
        t = os.path.basename(f)[len(PRE):-4]; d = dict(np.load(f))
        ab[t] = dict(gm=float(np.exp(np.log(d['ebar']).mean())), heard=float(d['heard'].mean()), upheld=float(d['upheld'].mean()),
                     n_eval=float(d['n_eval'].mean()), tv=float(d['tv'].mean()), loge=np.log(d['ebar']).tolist())
    for cn in ['tf', 'ef']:
        base = np.array(ab[f'abl_{cn}_drop-_vote']['loge'])
        for t in list(ab):
            if t.startswith(f'abl_{cn}_'):
                ab[t]['vs_vote'] = boot(np.array(ab[t]['loge']) - base)
    for t in ab:
        del ab[t]['loge']
    S['ablate'] = ab
except (FileNotFoundError, KeyError) as e:
    print('ablations missing:', e)

# ---------------------------------------------------------------- fidelity, timing, natural
SUF = '_dry' if PRE else ''
if os.path.exists(RES + f'timing{SUF}.json'):
    S['timing'] = json.load(open(RES + f'timing{SUF}.json'))
fid = {}
for ts in SEEDS:
    fpath = RES + f'fidelity{SUF}_seed{ts}.json'
    if os.path.exists(fpath):
        F = json.load(open(fpath))
        for c in ['typical', 'envelope']:
            F[c + '_equiv_summary'] = []
            for i in range(5):
                b = boot(np.array(F[c + '_equiv'][i]['logratio']))
                b['tost_equiv'] = bool(b['lo95'] > -np.log(1.25) and b['up95'] < np.log(1.25))
                F[c + '_equiv_summary'].append(b)
            del F[c + '_equiv']
        fid[ts] = F
S['fidelity'] = fid
nat = {}
for ts in SEEDS:
    if os.path.exists(RES + f'natural{SUF}_seed{ts}.json'):
        nat[ts] = json.load(open(RES + f'natural{SUF}_seed{ts}.json'))
S['natural'] = nat
if os.path.exists(RES + f'envelope_test{SUF}.json'):
    E_ = json.load(open(RES + f'envelope_test{SUF}.json'))
    S['envelope_test'] = {k: {a: b for a, b in v.items() if a not in ('q', 'v')} for k, v in E_.items()}
if not PRE and os.path.exists(RES + 'sens_backcalc.json'):
    Z = json.load(open(RES + 'sens_backcalc.json')); Lt = lambda c, r: np.log(run(c, 0, 'teacher', r)['ebar'])
    nob = lambda c, st: np.array(Z[f'nobc_{c}_solo{st}'])
    best = min(range(5), key=lambda st: np.mean([nob(c, st).mean() for c in conds]))
    fc = ['typical_faults', 'envelope_faults']
    ffbest = min(range(5), key=lambda st: np.mean([np.mean(Z[f'faultfree_{c}_solo{st}']) for c in fc]))
    cat = lambda f: np.concatenate([f(c) for c in conds]); catf = lambda f: np.concatenate([f(c) for c in fc])
    S['sens'] = dict(best_seat_nobc=best, faultfree_best=ffbest, reproduction_error=max(Z[f'check_{c}'] for c in conds),
                     appeal_vs_solo_nobc=boot(cat(lambda c: Lt(c, 'appeal') - nob(c, best))),
                     appeal_vs_solo_bc=boot(cat(lambda c: Lt(c, 'appeal') - Lt(c, f'solo{best}'))),
                     republic_appeal_vs_solo_nobc=boot(cat(lambda c: Lt(c, 'republic_appeal') - nob(c, best))),
                     vote_vs_solo_nobc=boot(cat(lambda c: Lt(c, 'vote') - nob(c, best))),
                     switch_vs_solo_nobc=boot(cat(lambda c: Lt(c, 'switch_matched') - nob(c, best))),
                     solo_nobc_vs_bc_faults=boot(catf(lambda c: nob(c, best) - Lt(c, f'solo{best}'))),
                     appeal_vs_solo_nobc_faults=boot(catf(lambda c: Lt(c, 'appeal') - nob(c, best))),
                     appeal_vs_solo_nobc_nofaults=boot(np.concatenate([Lt(c, 'appeal') - nob(c, best) for c in ['typical', 'envelope']])),
                     appeal_vs_faultfree=boot(catf(lambda c: Lt(c, 'appeal') - np.array(Z[f'faultfree_{c}_solo{ffbest}']))),
                     republic_appeal_vs_faultfree=boot(catf(lambda c: Lt(c, 'republic_appeal') - np.array(Z[f'faultfree_{c}_solo{ffbest}']))),
                     vote_vs_faultfree=boot(catf(lambda c: Lt(c, 'vote') - np.array(Z[f'faultfree_{c}_solo{ffbest}']))),
                     solo_nobc_vs_faultfree=boot(catf(lambda c: nob(c, best) - np.array(Z[f'faultfree_{c}_solo{ffbest}']))))
json.dump(S, open(RES + ('summary_dry.json' if PRE else 'summary.json'), 'w'), indent=1)

# ---------------------------------------------------------------- console digest
print('pooled geometric-mean endpoint (student bank):')
for r in sorted(RULES_ALL, key=lambda r: tab[f'student/{r}']['pooled']['gm']):
    t = tab[f'student/{r}']; print(f"  {LABEL.get(r, r):38s} {t['pooled']['gm']:.3e}  " + ' '.join(f"{t[c]['gm']:.2e}" for c in conds)
                                   + f"  tv {t['guards']['tv']:.3f} ne {t['guards']['n_eval']:.2f} guard {S['guard_pass'][r]}")
print('H1 holds:', S['H1']['holds'], '| best rival:', best_rival)
for r in RIVALS + MECH[1:] + CTRL:
    c = H1[r]; print(f"  appeal vs {LABEL[r]:36s} ratio {c['ratio']:.3f} [{c['ratio_lo']:.3f}, {c['ratio_hi']:.3f}]  per-seed {np.round(np.exp(list(c['per_seed'].values())), 2)}  teacher {c['teacher']['ratio']:.2f}")
print('H2:', {r: (round(v['p_holm'], 4), v['superior'], v['equivalent']) for r, v in S['H2'].items()})
