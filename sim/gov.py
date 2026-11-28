"""Fitting of every learned or tuned political component on development data only.

For one training seed s (student bank results/students_seed{s}.npz):
  1. paired-branch labels along equal-vote rollouts of the frozen student bank;
  2. gating network (context weights, selector, mixture) and petition predictor;
  3. closed-loop tuning with one allowance (<= 40 development evaluations per rule):
     fixed weights; trigger kappa and margin eta of the appeal; margin of the switching supervisor.
Development distribution: 'typical' profile with seat faults (rate 1/s, 30% common-mode).
Seeds: labels 300+, tuning 400+, validation 450+ (all disjoint from test seeds >= 9000).
"""
import numpy as np, json, sys, time
import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
import torch, torch.nn as nn
from sim.core import make_scenarios, P, SEATS, elect_batch
from sim.sim import Sim, StudentBank, TeacherBank, Rule, NS, NF, mlp
from sim.students import load_bank, teacher_cfgs

DEV = dict(profile='typical', fault_rate=1.0, fault_common=0.3)
HOLD, HC, EVERY = 5, 60, 25
RES = _PKG + '/results/'


def branch_labels(seed, B, W):
    sc = make_scenarios(seed, B, **DEV)
    sim = Sim(sc, StudentBank(B, W), Rule('vote'), seed=seed)
    rng = np.random.default_rng([seed, 5]); off = int(rng.integers(0, EVERY))
    out = dict(feat=[], cmd=[], valid=[], adm=[], win=[], cost=[])
    allr = np.arange(B)
    for k in range(P.N):
        if k > 20 and k % EVERY == off and k < P.N - HC - 1:
            costs = np.full((B, NS), np.nan)
            for j in range(NS):
                c = sim.clone(allr); base = c.acc['se'].copy()
                c.rule = Rule('rowseat'); c.rule.init(B, np.random.default_rng(0))
                c.rule.rowseat = np.full(B, j); c.rule.offset = np.zeros(B)
                for h in range(HOLD):
                    d = c.step()
                    if h == 0:
                        ok0 = d['valid'][:, j] & d['adm'][:, j]
                        if j == 0:
                            ctx = d['ctx']; f = ctx['feat']().copy()
                            win, _, _, _ = elect_batch(d['cmd_q'], d['valid'], d['adm'], ctx['uprev_q'])
                            out['feat'].append(f); out['cmd'].append(d['cmd_q'].copy()); out['valid'].append(d['valid'].copy())
                            out['adm'].append(d['adm'].copy()); out['win'].append(win)
                c.rule = Rule('vote'); c.rule.init(B, np.random.default_rng(0))
                c.run(HC - HOLD)
                costs[:, j] = np.where(ok0, c.acc['se'] - base, np.nan)
            out['cost'].append(costs)
        sim.step()
    return {k: np.concatenate(v) for k, v in out.items()}


def pred_design(D, scale):
    """Rows: (point, challenger seat j != winner, both candidates).  Mirrors Sim.pred_inputs."""
    s = P.U_RES / P.U_BAR
    X, y = [], []
    n = len(D['win']); ar = np.arange(n)
    cw = D['cmd'][ar, np.maximum(D['win'], 0)] * s; costw = D['cost'][ar, np.maximum(D['win'], 0)]
    for j in range(NS):
        ok = (D['win'] >= 0) & (D['win'] != j) & np.isfinite(D['cost'][:, j]) & np.isfinite(costw) \
            & (D['cmd'][:, j] != D['cmd'][ar, np.maximum(D['win'], 0)])
        cj = D['cmd'][:, j] * s
        x = np.hstack([D['feat'], cj[:, None], cw[:, None], (cj - cw)[:, None],
                       np.tile(np.eye(NS)[j], (n, 1)), np.eye(NS)[np.maximum(D['win'], 0)]])
        X.append(x[ok]); y.append(((costw - D['cost'][:, j]) / scale)[ok])
    return np.concatenate(X).astype(np.float32), np.concatenate(y).astype(np.float32)


def fit_mlp(X, y, out_dim, loss, seed, epochs=60, hid=32):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(X.shape[1], hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, out_dim))
    Xt = torch.from_numpy(X); yt = torch.from_numpy(y)
    n = len(X); nv = n // 10; perm = torch.randperm(n)
    tr, va = perm[nv:], perm[:nv]
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state = np.inf, None
    for ep in range(epochs):
        p = tr[torch.randperm(len(tr))]
        for i in range(0, len(p), 256):
            idx = p[i:i + 256]
            l = loss(net(Xt[idx]), yt[idx]); opt.zero_grad(); l.backward(); opt.step()
        sched.step()
        with torch.no_grad():
            lv = float(loss(net(Xt[va]), yt[va]))
        if lv < best:
            best, best_state = lv, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    W = [(m.weight.detach().numpy().astype(float), m.bias.detach().numpy().astype(float)) for m in net if isinstance(m, nn.Linear)]
    return W, best


def evaluate(rule, W, seed, B=48, bank='student', **kw):
    cond = dict(DEV); cond.update(kw)
    sc = make_scenarios(seed, B, **cond)
    b = StudentBank(B, W) if bank == 'student' else TeacherBank(B, teacher_cfgs())
    S = Sim(sc, b, rule, seed=seed).run().summary()
    return float(np.log(S['ebar']).mean()), S


def main(s):
    t0 = time.time()
    W = load_bank(RES + f'students_seed{s}.npz')
    G = {}
    import os
    if os.path.exists(RES + f'gov_nets_seed{s}.npz'):
        z = np.load(RES + f'gov_nets_seed{s}.npz'); G = json.load(open(RES + f'gov_nets_seed{s}.json'))
        gate = [(z[f'gate{i}W'], z[f'gate{i}b']) for i in range(3)]; pred = [(z[f'pred{i}W'], z[f'pred{i}b']) for i in range(3)]
        qs = G['pred_quantiles']
    else:
        # ---- 1. labels ---------------------------------------------------
        D = [branch_labels(300 + 10 * s + i, 64, W) for i in range(5)]
        D = {k: np.concatenate([d[k] for d in D]) for k in D[0]}
        print('labels', D['cost'].shape, 'time', round(time.time() - t0), flush=True)
        cand = np.isfinite(D['cost'])
        best = np.where(cand, D['cost'], np.inf).argmin(1)
        G['label_best_share'] = (np.bincount(best, minlength=NS) / len(best)).tolist()
        ar = np.arange(len(best))
        adv = D['cost'][ar, np.maximum(D['win'], 0)][:, None] - D['cost']
        scale = float(np.nanmedian(np.abs(adv[np.abs(adv) > 0])))
        G['adv_scale'] = scale
        # ---- 2. networks -------------------------------------------------
        keep = cand.any(1)
        gate, gl = fit_mlp(D['feat'][keep].astype(np.float32), best[keep].astype(np.int64), NS, nn.CrossEntropyLoss(), s)
        Xp, yp = pred_design(D, scale)
        yp = np.clip(yp, -50, 50)
        pred, pl = fit_mlp(Xp, yp[:, None], 1, nn.HuberLoss(delta=2.0), s + 1)
        yhat = mlp(Xp.astype(float), pred)[:, 0]
        G['pred_corr'] = float(np.corrcoef(yhat, yp)[0, 1]); G['pred_sign_acc'] = float(np.mean((yhat > 0) == (yp > 0)))
        G['gate_val_loss'] = gl; G['n_points'] = int(len(best)); G['n_pred_rows'] = int(len(yp))
        qs = np.quantile(yhat, [0.5, 0.7, 0.85, 0.95]).tolist(); G['pred_quantiles'] = qs
        np.savez(RES + f'gov_nets_seed{s}.npz', **{f'gate{i}{n}': a for i, l in enumerate(gate) for n, a in zip('Wb', l)},
                 **{f'pred{i}{n}': a for i, l in enumerate(pred) for n, a in zip('Wb', l)})
        json.dump(G, open(RES + f'gov_nets_seed{s}.json', 'w'), indent=1)
        print('nets: gate CE %.3f, pred corr %.3f sign acc %.3f' % (gl, G['pred_corr'], G['pred_sign_acc']), 'time', round(time.time() - t0), flush=True)
    # ---- 3. closed-loop tuning (development), at most 40 evaluations per rule ----
    tune = 400 + 10 * s
    solo = [evaluate(Rule('solo', seat=i), W, tune)[0] for i in range(NS)]
    G['solo_dev'] = solo; G['dictator'] = int(np.argmin(solo))
    base, S0 = evaluate(Rule('vote'), W, tune); G['vote_dev'] = base
    rng = np.random.default_rng([s, 3]); cands = [np.ones(NS)]
    inv = np.exp(-(np.array(solo) - min(solo))); cands.append(inv / inv.mean())
    while len(cands) < 40:
        cands.append(rng.dirichlet(np.ones(NS) * rng.choice([0.3, 1.0, 3.0])) * NS)
    sc_w = [evaluate(Rule('vote', weights=w), W, tune)[0] for w in cands]
    G['weights'] = cands[int(np.argmin(sc_w))].tolist(); G['weights_dev'] = float(min(sc_w))
    print('weights', np.round(G['weights'], 2), 'dev %.3f vs vote %.3f solo %s' % (min(sc_w), base, np.round(solo, 3)), 'time', round(time.time() - t0), flush=True)
    # appeal: trigger kappa (always, or one of four quantiles of the predicted advantage) x margin eta (rad^2)
    grid = []
    for kap in [-1e9] + list(qs):
        for eta in [0.0, 3e-6, 1e-5, 3e-5]:
            r = Rule('vote', appeal=dict(trigger='pred', challenger='pred', kappa=float(kap), eta=eta), pred=pred)
            v, S = evaluate(r, W, tune)
            grid.append((v, float(kap), eta, float(S['heard'].mean()), float(S['upheld'].mean()), float(S['tv'].mean())))
            if kap == -1e9 and eta == 0.0:
                G['pilot_sd_appeal_vs_vote'] = float(np.std(np.log(S['ebar']) - np.log(S0['ebar']), ddof=1))
    grid.sort(); G['appeal_grid'] = grid
    G['kappa'], G['eta'], G['freq'] = grid[0][1], grid[0][2], grid[0][3]
    print('appeal best', grid[0], flush=True)
    per = max(int(round(1.0 / max(G['freq'], 1e-3))), 1); G['period'] = per
    sw = [(evaluate(Rule('switch', period=per, eta_s=e), W, tune)[0], e) for e in [0.0, 3e-6, 1e-5, 3e-5, 1e-4]]
    G['eta_s'] = min(sw)[1]; G['switch_grid'] = sw
    if per == 1:
        G['eta_s_full'] = G['eta_s']
    else:
        swf = [(evaluate(Rule('switch', period=1, eta_s=e), W, tune)[0], e) for e in [0.0, 3e-6, 1e-5, 3e-5, 1e-4]]
        G['eta_s_full'] = min(swf)[1]
    print('switch', min(sw), 'period', per, 'time', round(time.time() - t0), flush=True)
    json.dump(G, open(RES + f'gov_seed{s}.json', 'w'), indent=1)
    print('done', round(time.time() - t0))


def load_gov(s):
    z = np.load(RES + f'gov_nets_seed{s}.npz'); G = json.load(open(RES + f'gov_seed{s}.json'))
    G['gate'] = [(z[f'gate{i}W'], z[f'gate{i}b']) for i in range(3)]
    G['pred'] = [(z[f'pred{i}W'], z[f'pred{i}b']) for i in range(3)]
    return G


if __name__ == '__main__':
    torch.set_num_threads(1)
    main(int(sys.argv[1]))
