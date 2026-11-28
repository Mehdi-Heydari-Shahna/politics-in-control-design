"""Students: five GRUs with one architecture, trained by imitation with aggregation.

Data: every history is labelled by all five teachers running in shadow mode (their
memories are driven by the applied command).  Round 0 uses teacher rollouts (each
seat as sole ruler, and a random seat per segment); later rounds use rollouts of the
current students governed the same way, with perturbed applied commands.
All seats get the same data, optimiser, epochs and architecture.
"""
import numpy as np, json, sys, time
import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
import torch, torch.nn as nn
from sim.core import make_scenarios, P, SEATS, quantise
from sim.sim import Sim, TeacherBank, StudentBank, Rule, SIN, NS

HID = 32


def teacher_cfgs():
    t = json.load(open(_PKG + '/results/teacher_tuning.json'))
    return [t[s]['best']['cfg'] for s in SEATS]


def collect(seed, B, W=None, perturb=0.02, solo_frac=0.0):
    """Rollouts with a random governing seat per segment.  Returns inputs (B,N,SIN), labels (B,N,5)."""
    rng = np.random.default_rng([seed, 7])
    sc = make_scenarios(seed, B, load_rate=rng.choice([0.5, 1.5, 3.0]), glitch_rate=rng.choice([0.5, 1.5, 3.0]), profile='typical')
    N = P.N
    cf = teacher_cfgs()
    teach = TeacherBank(B, cf)
    gov = teach if W is None else StudentBank(B, W)
    sim = Sim(sc, gov, Rule('solo', seat=0), shadow=None if W is None else teach, seed=seed)
    seat = rng.integers(0, NS, B); nxt = rng.integers(50, 400, B)
    solo = rng.random(B) < solo_frac
    X = np.zeros((B, N, SIN), np.float32); Y = np.zeros((B, N, NS), np.float32)
    burst = np.zeros(B, int); off = np.zeros(B)
    ar = np.arange(B)
    for k in range(N):
        sw = (k >= nxt) & ~solo
        seat = np.where(sw, rng.integers(0, NS, B), seat); nxt = np.where(sw, k + rng.integers(50, 400, B), nxt)
        # peek at the nominations to build the forced command of the governing seat
        start = (burst == 0) & (rng.random(B) < perturb / 3)
        burst = np.where(start, rng.integers(1, 6, B), burst)
        off = np.where(start, rng.normal(0, 0.3 * P.U_BAR, B), off)
        sim.rule.seat = 0
        # run the step with a hook: we need the governing seat's own command -> two-phase via force
        d = _step_with_seat(sim, seat, np.where(burst > 0, off, 0.0))
        burst = np.maximum(burst - 1, 0)
        X[:, k] = d['x_in']
        Y[:, k] = (d['cmd_q'] if W is None else d['shadow_q']) * P.U_RES / P.U_BAR
    return X, Y


def _step_with_seat(sim, seat, offset):
    """One step in which seat[b] governs row b, plus an additive perturbation of the applied command."""
    # the rule is 'solo' with a per-row seat: emulate by a custom decide through force_uq
    p = sim.p
    # compute nominations without advancing: clone-free trick -> use rule kind 'rowseat'
    sim.rule.kind = 'rowseat'; sim.rule.rowseat = seat; sim.rule.offset = offset
    return sim.step()


class Net(nn.Module):
    """Five independent GRU(SIN, HID) students held in one GRU(SIN, 5*HID) whose recurrent
    and output weights are block-diagonal (masked), which makes the bank fast to train on a CPU."""

    def __init__(self, hid=HID):
        super().__init__()
        self.hid = hid
        self.g = nn.GRU(SIN, NS * hid, batch_first=True)
        self.o = nn.Linear(NS * hid, NS)
        blk = torch.block_diag(*[torch.ones(hid, hid) for _ in range(NS)])
        self.register_buffer('mh', blk.repeat(3, 1))
        self.register_buffer('mo', torch.block_diag(*[torch.ones(1, hid) for _ in range(NS)]))
        self.project()

    def project(self):
        with torch.no_grad():
            self.g.weight_hh_l0 *= self.mh; self.o.weight *= self.mo

    def forward(self, x, h=None):
        y, h = self.g(x, h)
        return self.o(y), h


def export(net):
    H = net.hid; g = net.g
    def blk(w, cols=None):   # (3*NS*H, C) -> (NS, 3H, C or H)
        w = w.detach().numpy().astype(float).reshape(3, NS, H, -1)
        out = []
        for s in range(NS):
            x = w[:, s].reshape(3 * H, -1)
            out.append(x if cols is None else x[:, s * H:(s + 1) * H])
        return np.stack(out)
    def bias(b):
        b = b.detach().numpy().astype(float).reshape(3, NS, H)
        return np.stack([b[:, s].reshape(3 * H) for s in range(NS)])
    Wo = net.o.weight.detach().numpy().astype(float)
    return dict(Wih=blk(g.weight_ih_l0), Whh=blk(g.weight_hh_l0, True), bih=bias(g.bias_ih_l0), bhh=bias(g.bias_hh_l0),
                Wo=np.stack([Wo[s, s * H:(s + 1) * H] for s in range(NS)]), bo=net.o.bias.detach().numpy().astype(float))


def fit(net, X, Y, epochs, lr, seed, bs=64, chunk=500, log=None):
    torch.manual_seed(seed)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    steps = epochs * int(np.ceil(len(X) / bs)) * (X.shape[1] // chunk)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    lossf = nn.HuberLoss(delta=0.02, reduction='none')
    n = len(X); g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g); tot = np.zeros(NS)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]; h = None
            for c in range(0, X.shape[1], chunk):          # truncated back-propagation, hidden state carried
                y, h = net(Xt[idx, c:c + chunk], h); h = h.detach()
                l = lossf(y, Yt[idx, c:c + chunk]).mean((0, 1))
                opt.zero_grad(); l.sum().backward(); opt.step(); sched.step(); net.project()
                tot += l.detach().numpy() * len(idx) * chunk / X.shape[1]
        if log and (ep % 10 == 0 or ep == epochs - 1):
            mae = np.abs(_pred(net, X[:64]) - Y[:64]).mean((0, 1))
            print(f'  ep {ep} loss {tot.sum()/n:.3e} mae/ubar {np.round(mae, 4)}', flush=True)
    return net


def train_bank(train_seed, rounds=3, B0=320, Br=160, ep0=60, epr=30, log=True, out=None):
    t = time.time()
    X, Y = collect(2000 + 100 * train_seed, B0, None, solo_frac=0.4)
    torch.manual_seed(train_seed); net = Net()
    if log: print('round 0 data', X.shape, 'time', round(time.time() - t), flush=True)
    fit(net, X, Y, ep0, 4e-3, train_seed, log=log)
    for r in range(1, rounds + 1):
        Xr, Yr = collect(2000 + 100 * train_seed + r, Br, export(net), solo_frac=0.4)
        X, Y = np.concatenate([X, Xr]), np.concatenate([Y, Yr])
        if log: print(f'round {r} data', X.shape, 'on-policy mae/ubar', np.round(np.abs(_pred(net, Xr) - Yr).mean((0, 1)), 4), 'time', round(time.time() - t), flush=True)
        fit(net, X, Y, epr, 2e-3, train_seed + r, log=log)
    W = export(net)
    if out:
        np.savez(out, **W)
    return W


def _pred(net, X):
    with torch.no_grad():
        return net(torch.from_numpy(X))[0].numpy()


def load_bank(path):
    return dict(np.load(path))


if __name__ == '__main__':
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    s = int(sys.argv[1])
    train_bank(s, out=f'{_PKG}/results/students_seed{s}.npz')
