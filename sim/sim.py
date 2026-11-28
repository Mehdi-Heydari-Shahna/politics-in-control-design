"""Closed-loop simulator: banks of seats, constitutions (rules) and logging.

One sample:  measurement -> information set -> five nominations -> quantise ->
admission -> rule (election / appeal / comparator) -> backup if nothing admitted ->
plant -> every seat's memory updated with the applied command.
"""
from __future__ import annotations
import numpy as np
from .core import (P, Estimator, Audit, admit, backup, elect_batch, quantise, sub_scen, in_family)
from .teachers import make_bank

NS = 5
FW = 8          # feature window (samples)
NF = 3 * FW + 4 + 2 * NS + 2
SIN = 12        # student input size


# ----------------------------------------------------------------------------
# Banks
# ----------------------------------------------------------------------------
class TeacherBank:
    def __init__(self, B, cfgs=None, p=P):
        self.seats = make_bank(B, cfgs, p); self.p = p

    def commands(self, o, x_in=None):
        u = np.stack([s.command(o) for s in self.seats], 1)
        valid = np.isfinite(u)
        for i, s in enumerate(self.seats):
            v = s.valid()
            if v is not None:
                valid[:, i] &= v
        return np.where(np.isfinite(u), u, 0.0), valid

    def update(self, o, u):
        for s in self.seats:
            s.update(o, u)

    def copy_rows(self, idx):
        c = TeacherBank.__new__(TeacherBank); c.p = self.p
        c.seats = [s.copy_rows(idx) for s in self.seats]
        return c


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class StudentBank:
    """Five GRU students, weights stacked over seats: one forward pass for the bank."""

    def __init__(self, B, W, p=P):
        self.W = W; self.p = p
        self.h = np.zeros((B, NS, W["Whh"].shape[2]))

    def commands(self, o, x_in):
        W = self.W; h = self.h; Hd = h.shape[2]
        gi = np.einsum("sij,bj->bsi", W["Wih"], x_in) + W["bih"]
        gh = np.einsum("sij,bsj->bsi", W["Whh"], h) + W["bhh"]
        r = sigmoid(gi[..., :Hd] + gh[..., :Hd])
        z = sigmoid(gi[..., Hd:2 * Hd] + gh[..., Hd:2 * Hd])
        n = np.tanh(gi[..., 2 * Hd:] + r * gh[..., 2 * Hd:])
        self.h = (1 - z) * n + z * h
        u = (np.einsum("sj,bsj->bs", W["Wo"], self.h) + W["bo"]) * self.p.U_BAR
        return u, np.ones_like(u, bool)

    def update(self, o, u):
        pass

    def copy_rows(self, idx):
        c = StudentBank.__new__(StudentBank); c.W = self.W; c.p = self.p; c.h = self.h[idx].copy()
        return c


def mlp(x, W):
    for i, (A, b) in enumerate(W):
        x = x @ A.T + b
        if i < len(W) - 1:
            x = np.tanh(x)
    return x


# ----------------------------------------------------------------------------
# Rules
# ----------------------------------------------------------------------------
class Rule:
    """A constitution or comparator.  kind in:
    solo, vote, selector, mixture, median, mean, trimmed, plurality, lookahead_all, minimax, switch.
    """

    def __init__(self, kind, name=None, seat=None, weights=None, gate=None, appeal=None,
                 pred=None, period=1, eta_s=0.0, drop=None, incumbent=None, cfg=None):
        self.kind = kind; self.name = name or kind; self.seat = seat
        self.weights = None if weights is None else np.asarray(weights, float)
        self.gate = gate              # gating network (list of layers) for context weights / selector / mixture
        self.appeal = appeal          # dict(trigger, challenger, kappa, eta, freq)
        self.pred = pred              # petition predictor network
        self.period = period; self.eta_s = eta_s
        self.drop = drop              # seats removed from the parliament (ablation)
        self.incumbent = incumbent    # confirmatory study: fixed incumbent seat in place of the election winner
        self.cfg = cfg                # confirmatory study: settings of an extension rule (see EXT)
        self.screen = None            # confirmatory study: name of a disqualification test (see SCREENS)
        self.st = {}

    def init(self, B, rng):
        self.st = dict(ruler=np.zeros(B, int), ptr=np.ones(B, int), mandate=np.full(B, -1))
        self.rng = rng
        if self.kind in EXT:
            EXT[self.kind][0](self, B)
        if getattr(self, "screen", None) is not None:
            SCREENS[self.screen][0](self, B)
        if self.appeal is not None and "gate" in self.appeal:      # e.g. an admissibility test of the evidence
            GATES[self.appeal["gate"]][0](self, B)

    def copy_rows(self, idx):
        c = Rule.__new__(Rule); c.__dict__.update(self.__dict__)
        c.st = {k: v[idx].copy() for k, v in self.st.items()}
        return c


SCREENS = {}    # tests that remove seats from the ballot: name -> (init(rule, B), screen(rule, c, valid) -> valid)
GATES = {}      # tests that decide whether an appeal may be heard: name -> (init(rule, B), admissible(rule, c) -> (B,) bool)
EXT = {}        # extension rules added after the first study: kind -> (init(rule, B), decide(rule, c, out, from_seat))


def nearest_admitted(target_q, cmd_q, cand):
    d = np.where(cand, np.abs(cmd_q - target_q[:, None]), np.inf)
    j = d.argmin(1)
    return np.where(cand.any(1), j, -1)


def decide(rule, c):
    """Returns dict(uq (B,) grid units or NaN -> backup, src (B,) seat index or -1/-2,
    heard, upheld, n_eval, win)."""
    B = c["cmd_q"].shape[0]; ar = np.arange(B)
    cmd_q, valid, adm = c["cmd_q"], c["valid"], c["adm"]
    if rule.drop is not None:
        valid = valid.copy(); valid[:, rule.drop] = False
    if getattr(rule, "screen", None) is not None:      # disqualification of seats before the election (extension)
        valid = SCREENS[rule.screen][1](rule, c, valid)
    cand = valid & adm
    out = dict(heard=np.zeros(B, bool), upheld=np.zeros(B, bool), n_eval=np.zeros(B), win=np.full(B, -1),
               chal=np.full(B, -1), Jw=np.full(B, np.nan), Jc=np.full(B, np.nan))
    k = rule.kind

    def from_seat(j):
        uq = np.where(j >= 0, cmd_q[ar, np.maximum(j, 0)], np.nan)
        out.update(uq=uq, src=j); return out

    if k == "solo":
        j = np.where(cand[:, rule.seat], rule.seat, -1)
        return from_seat(j)
    if k in EXT:
        return EXT[k][1](rule, c, out, from_seat)
    if k == "rowseat":            # data collection: a given seat per row, plus a perturbation
        j = rule.rowseat
        uq = np.round(np.clip(cmd_q[ar, j] * P.U_RES + rule.offset, -P.U_BAR, P.U_BAR) / P.U_RES)
        ok, _ = admit(c["box"], uq * P.U_RES)
        out.update(uq=np.where(ok & valid[ar, j], uq, np.nan), src=j); return out
    if k in ("median", "mean", "trimmed"):
        x = np.where(valid, cmd_q, np.nan)
        if k == "median":
            t = np.nanmedian(x, 1)
        elif k == "mean":
            t = np.nanmean(x, 1)
        else:
            xs = np.sort(x, 1); n = valid.sum(1)
            t = np.where(n >= 5, np.nanmean(xs[:, 1:4], 1), np.nanmedian(x, 1))
        t = np.round(np.where(np.isfinite(t), t, 0.0))
        ok, _ = admit(c["box"], t * P.U_RES)
        ok &= valid.any(1)
        j = nearest_admitted(t, cmd_q, cand)
        uq = np.where(ok, t, np.where(j >= 0, cmd_q[ar, np.maximum(j, 0)], np.nan))
        out.update(uq=uq, src=np.where(ok, -3, j)); return out
    if k == "plurality":
        d = np.where(cand[:, None, :], np.abs(cmd_q[:, :, None] - cmd_q[:, None, :]), np.inf)   # voter i, cand j
        first = d.argmin(2)
        votes = np.zeros((B, NS))
        for i in range(NS):
            np.add.at(votes, (ar, first[:, i]), valid[:, i] & cand.any(1))
        # merge duplicates onto the lowest-index sponsor
        same = (cmd_q[:, :, None] == cmd_q[:, None, :]) & cand[:, :, None] & cand[:, None, :]
        tot = (same * votes[:, None, :]).sum(2)
        tot = np.where(cand, tot, -1)
        tied = cand & (tot >= tot.max(1, keepdims=True))
        prox = np.where(tied, np.abs(cmd_q - c["uprev_q"][:, None]), np.inf)
        tied &= prox <= prox.min(1, keepdims=True)
        j = np.where(cand.any(1), np.where(tied, cmd_q, np.inf).argmin(1), -1)
        return from_seat(j)
    if k == "lookahead_all":
        J = c["J_all"]()
        J = np.where(cand, J, np.inf)
        j = np.where(cand.any(1), J.argmin(1), -1)
        out["n_eval"] += cand.sum(1)
        return from_seat(j)
    if k == "minimax":
        a = np.round(c["a_star"]() / P.U_RES)
        ok, _ = admit(c["box"], a * P.U_RES)
        j = nearest_admitted(a, cmd_q, cand)
        uq = np.where(ok, a, np.where(j >= 0, cmd_q[ar, np.maximum(j, 0)], np.nan))
        out.update(uq=uq, src=np.where(ok, -3, j), n_eval=np.full(B, 41.0)); return out

    probs = None
    if rule.gate is not None:
        lg = mlp(c["feat"](), rule.gate)
        lg = lg - lg.max(1, keepdims=True)
        probs = np.exp(lg); probs /= probs.sum(1, keepdims=True)
    if k == "selector":
        pr = np.where(cand, probs, -1)
        j = np.where(cand.any(1), pr.argmax(1), -1)
        return from_seat(j)
    if k == "mixture":
        pr = probs * valid; s = pr.sum(1, keepdims=True)
        t = np.round((pr * cmd_q).sum(1) / np.maximum(s[:, 0], 1e-12))
        ok, _ = admit(c["box"], t * P.U_RES); ok &= s[:, 0] > 0
        prc = np.where(cand, probs, -1); j = np.where(cand.any(1), prc.argmax(1), -1)
        uq = np.where(ok, t, np.where(j >= 0, cmd_q[ar, np.maximum(j, 0)], np.nan))
        out.update(uq=uq, src=np.where(ok, -3, j)); return out

    # ---- elections -------------------------------------------------------
    w = None
    if rule.weights is not None:
        w = np.broadcast_to(rule.weights, (B, NS))
    elif k == "vote" and rule.gate is not None:
        w = probs * NS
    win, scores, rep, _ = elect_batch(cmd_q, valid, adm, c["uprev_q"], w)
    if getattr(rule, "incumbent", None) is not None:
        # fixed incumbent: the named seat holds the mandate whenever its nomination is admitted; every other
        # step (petitioners, challenger selection, audit, margin) is the one used after an election
        win = np.where(cand[:, rule.incumbent], rule.incumbent, win)
    out["win"] = win

    if k == "switch":
        st = rule.st
        ruler = st["ruler"]; due = (c["k"] % rule.period) == 0
        ch = (ruler + st["ptr"]) % NS
        both = due & cand[ar, ruler] & cand[ar, ch]
        if both.any():
            J = c["J_all"]()
            better = both & (J[ar, ch] + rule.eta_s <= J[ar, ruler])
            st["ruler"] = np.where(better, ch, ruler)
            out["upheld"] = better
        # an inadmissible ruler is replaced by the next admissible seat in order
        st["ptr"] = np.where(due, st["ptr"] % (NS - 1) + 1, st["ptr"])
        out["heard"] = both; out["n_eval"] = 2.0 * both
        ruler = st["ruler"]
        j = np.where(cand[ar, ruler], ruler, win)
        return from_seat(j)

    j = win.copy()
    ap = rule.appeal
    if ap is not None:
        st = rule.st; prec = ap.get("precedent", False)
        wq = cmd_q[ar, np.maximum(win, 0)]
        busy = np.zeros(B, bool)
        if prec:
            # precedent: a seat whose appeal was upheld keeps a mandate; each sample it is weighed against
            # the newly elected majority, which now carries the burden of proof.
            m = st["mandate"]; mi = np.maximum(m, 0)
            live = (m >= 0) & cand[ar, mi] & (win >= 0)
            st["mandate"] = np.where(live, m, -1)
            conflict = live & (cmd_q[ar, mi] != wq)
            if conflict.any():
                J = c["J_all"]()
                Jm = J[ar, mi]; Jw = J[ar, np.maximum(win, 0)]
                lapse = conflict & (Jw + ap.get("eta", 0.0) + ap.get("eta_rel", 0.0) * Jm <= Jm)
                st["mandate"] = np.where(lapse, -1, st["mandate"])
                keep = conflict & ~lapse
                j = np.where(keep, mi, j)
                out["heard"] |= conflict; out["upheld"] |= keep; out["n_eval"] += 2.0 * conflict
                out["Jw"] = np.where(conflict, Jw, out["Jw"]); out["Jc"] = np.where(conflict, Jm, out["Jc"])
                out["chal"] = np.where(conflict, mi, out["chal"])
            busy = live                       # the audit slot of this sample is used (or not needed)
        pet = rep & (np.arange(NS)[None, :] != win[:, None]) & (win[:, None] >= 0)
        has = pet.any(1) & ~busy
        if "gate" in ap:                       # appeals are heard only while the audit's evidence is admissible
            okev = GATES[ap["gate"]][1](rule, c)
            out["barred"] = has & ~okev; has = has & okev
        if has.any():
            trig = ap.get("trigger", "pred"); chs = ap.get("challenger", "pred")
            score = None
            if trig == "pred" or chs == "pred":
                score = c["pred_scores"](rule.pred, win, pet)                # (B, NS)
            if chs == "pred":
                ch = np.where(pet, score, -np.inf).argmax(1)
            elif chs == "runnerup":
                sc = np.where(pet, scores, -np.inf)
                top = pet & (sc >= sc.max(1, keepdims=True) - 1e-9)
                prox = np.where(top, np.abs(cmd_q - c["uprev_q"][:, None]), np.inf)
                ch = prox.argmin(1)
            elif chs == "random":
                ch = np.where(pet, rule.rng.random((B, NS)), -1).argmax(1)
            elif chs == "farthest":
                ch = np.where(pet, np.abs(cmd_q - wq[:, None]), -1).argmax(1)
            if trig == "pred":
                heard = has & (score[ar, ch] > ap["kappa"])
            elif trig == "random":
                heard = has & (rule.rng.random(B) < ap["freq"])
            else:
                heard = has
            if "standing" in ap:               # gate-1 study: a dispute smaller than the evidence can resolve is not heard
                heard = heard & (np.abs(cmd_q[ar, ch] - wq) * P.U_RES >= ap["standing"] * c["o"]["ev_eps"])
            if heard.any():
                J = c["J_all"]()
                Jw = J[ar, np.maximum(win, 0)]; Jc = J[ar, ch]
                up = heard & (Jc + ap.get("eta", 0.0) + ap.get("eta_rel", 0.0) * Jw <= Jw)
                j = np.where(up, ch, j)
                out["upheld"] |= up
                out["Jw"] = np.where(heard, Jw, out["Jw"]); out["Jc"] = np.where(heard, Jc, out["Jc"])
                if prec:
                    st["mandate"] = np.where(up, ch, st["mandate"])
            out["heard"] |= heard; out["n_eval"] += 2.0 * heard; out["chal"] = np.where(heard, ch, out["chal"])
    return from_seat(j)


# ----------------------------------------------------------------------------
# Simulator
# ----------------------------------------------------------------------------
class Sim:
    def __init__(self, sc, bank, rule, p=P, shadow=None, seed=0, audit=None, delay=0, diag=False, repair=None):
        self.p = p; self.sc = sc; B = len(sc["J"]); self.B = B
        self.bank, self.rule, self.shadow = bank, rule, shadow
        self.est = Estimator(B, p); self.audit = audit or Audit(p)
        self.q = sc["q0"].copy(); self.v = np.zeros(B); self.u_prev = np.zeros(B)
        self.ql = sc["q0"].copy(); self.vl = np.zeros(B)      # load side of the two-mass plant (if present)
        self.l_last = np.full(B, np.nan)
        self.repair = repair               # gate-1 study: dict(n=window) -> velocity measurement repaired from the encoder record
        if repair:
            self.rp_q = np.zeros((B, repair["n"] + 1)); self.rp_v = np.zeros((B, repair["n"] + 1)); self.rp_k = 0
            self.est_ev = Estimator(B, p)  # information set built on the repaired velocity; used by the audit only
        self.k = 0; self.delay = delay; self.u_pipe = np.zeros(B)
        self.win_e = np.zeros((B, FW)); self.win_v = np.zeros((B, FW)); self.win_u = np.zeros((B, FW))
        rule.init(B, np.random.default_rng([seed, 99]))
        z = lambda: np.zeros(B)
        self.acc = dict(se=z(), su=z(), tv=z(), nb=z(), emax=z(), viol=z(), unsound=z(), heard=z(),
                        upheld=z(), n_eval=z(), rej=z(), out_family=z(), n=z(), abst=z(), noadm=z())
        if diag:                               # extra diagnostics (confirmatory study)
            self.acc.update(lviol=z(), rviol=z(), sel=z(), se_sens=z(), n_sens=z(), se_seat=z(), n_seat=z(), barred=z(),
                            src=np.zeros((B, NS + 2)))

    def clone(self, idx):
        c = Sim.__new__(Sim); c.__dict__.update(self.__dict__)
        c.sc = sub_scen(self.sc, idx); c.B = len(idx)
        c.bank = self.bank.copy_rows(idx); c.rule = self.rule.copy_rows(idx)
        c.shadow = None if self.shadow is None else self.shadow.copy_rows(idx)
        c.est = self.est.copy_rows(idx)
        for k in ("q", "v", "u_prev", "win_e", "win_v", "win_u", "u_pipe", "ql", "vl", "l_last"):
            setattr(c, k, getattr(self, k)[idx].copy())
        c.acc = {k: v[idx].copy() for k, v in self.acc.items()}
        if self.repair:
            c.rp_q = self.rp_q[idx].copy(); c.rp_v = self.rp_v[idx].copy(); c.est_ev = self.est_ev.copy_rows(idx)
        return c

    def obs(self):
        sc, k, p = self.sc, self.k, self.p
        sl = slice(k, k + p.PREVIEW + 1)
        o = dict(yq=self.q + sc["nq"][:, k], yv=self.v + sc["nv"][:, k], r=sc["r"][:, k], rv=sc["rv"][:, k],
                 ra=sc["ra"][:, k], r_pre=sc["r"][:, sl], rv_pre=sc["rv"][:, sl], ra_pre=sc["ra"][:, sl])
        if "sens_v" in sc:                     # shared sensor fault: reaches seats, estimator, audit and supervisor
            o["yv"] = o["yv"] + sc["sens_v"][:, k]; o["yq"] = o["yq"] + sc["sens_q"][:, k]
        if self.repair:
            # Between samples q_{j+1} - q_j = T (v_j + v_{j+1}) / 2, so over a window of m samples the mean error of
            # the velocity measurement equals (trapezoid sum of yv - encoder increment) / (m T) up to 2 NQ_BAR / (m T).
            n = self.repair["n"]; T = p.T
            self.rp_q = np.roll(self.rp_q, 1, 1); self.rp_q[:, 0] = o["yq"]
            self.rp_v = np.roll(self.rp_v, 1, 1); self.rp_v[:, 0] = o["yv"]; self.rp_k += 1
            m = min(n, self.rp_k - 1)

            def bias(w):
                tr = 0.5 * (self.rp_v[:, :w] + self.rp_v[:, 1:w + 1]).sum(1) * T
                return (tr - (self.rp_q[:, 0] - self.rp_q[:, w])) / (w * T)
            if m >= 2:
                b = bias(m); bs = bias(max(m // 4, 1))
            else:
                b = bs = np.zeros(self.B)
            o["yv_raw"] = o["yv"]; o["yv"] = o["yv"] - b
            o["ev_eps"] = np.abs(bs - b) + 2 * p.NQ_BAR / (max(m, 1) * T)       # uncertainty of the repaired velocity
        return o

    def student_input(self, o):
        p = self.p
        eq = o["yq"] - o["r"]; ev = o["yv"] - o["rv"]
        return np.stack([np.clip(eq / 0.002, -10, 10), np.clip(ev / 0.2, -10, 10),
                         np.clip(eq / 0.05, -5, 5), np.clip(ev / 3.0, -5, 5),
                         o["rv"] / 10, o["ra"] / 250, o["ra_pre"][:, 5] / 250, o["ra_pre"][:, 10] / 250,
                         o["yq"] / 3, o["yv"] / 10, self.u_prev / p.U_BAR, o["r_pre"][:, 10] / 3], 1)

    def features(self, o, cmd_q, valid):
        p = self.p
        l_lo, l_hi = self.est.load_hull()
        return np.hstack([np.clip(self.win_e / 0.02, -5, 5), np.clip(self.win_v, -5, 5), self.win_u / p.U_BAR,
                          np.stack([o["rv"] / 10, o["ra"] / 250, o["ra_pre"][:, 10] / 250, o["ra_pre"][:, 20] / 250], 1),
                          cmd_q * p.U_RES / p.U_BAR, valid.astype(float),
                          np.stack([0.5 * (l_lo + l_hi) / p.L_BAR, (l_hi - l_lo) / p.L_BAR], 1)])

    def pred_inputs(self, feat, cmd_q, win, pet):
        """Predictor input for every (row, seat): challenger = seat's candidate, incumbent = winner."""
        p = self.p; B = self.B; ar = np.arange(B)
        s = p.U_RES / p.U_BAR
        cw = cmd_q[ar, np.maximum(win, 0)] * s
        X = np.concatenate([np.repeat(feat[:, None, :], NS, 1), (cmd_q * s)[..., None],
                            np.repeat(cw[:, None, None], NS, 1), (cmd_q * s - cw[:, None])[..., None],
                            np.repeat(np.eye(NS)[None], B, 0),
                            np.repeat(np.eye(NS)[np.maximum(win, 0)][:, None, :], NS, 1)], 2)
        return X

    def step(self, force_uq=None, rec=None):
        p, sc, k = self.p, self.sc, self.k; B = self.B; ar = np.arange(B)
        o = self.obs()
        self.est.update(o["yq"], o.get("yv_raw", o["yv"]), self.u_prev)      # admission and backup: raw measurements
        if self.repair:
            self.est_ev.update(o["yq"], o["yv"], self.u_prev)
        self.win_e = np.roll(self.win_e, 1, 1); self.win_e[:, 0] = o["yq"] - o["r"]
        self.win_v = np.roll(self.win_v, 1, 1); self.win_v[:, 0] = o["yv"] - o["rv"]
        x_in = self.student_input(o)
        u_raw, valid = self.bank.commands(o, x_in)
        if "fault" in sc:                      # seat-output faults (additive bias on the affected seats)
            u_raw = u_raw + sc["fault"][:, k, :]
        cmd_q = quantise(u_raw, p)
        if "stale" in sc:                      # stress test: a seat's nomination is missing
            valid = valid & ~sc["stale"][:, k, :]
        if "sabot" in sc:                      # stress test: a seat nominates an adversarial command
            cmd_q = np.where(sc["sabot"][:, k, :] != 0, np.round(sc["sabot"][:, k, :] * p.U_BAR / p.U_RES), cmd_q)
        est = self.est
        box = (est.q_lo, est.q_hi, est.v_lo, est.v_hi)
        adm, marg = admit(tuple(b[:, None] for b in box), cmd_q * p.U_RES, p)
        cache = {}
        est_a = self.est_ev if self.repair else est

        def J_all():
            if "J" not in cache:
                cache["J"] = self.audit.cost(est_a, cmd_q * p.U_RES, o["r"], o["rv"], o["ra_pre"][:, :self.audit.H])
            return cache["J"]

        def a_star():
            return self.audit.best_command(est_a, o["r"], o["rv"], o["ra_pre"][:, :self.audit.H])

        def feat():
            if "f" not in cache:
                cache["f"] = self.features(o, cmd_q, valid)
            return cache["f"]

        def pred_scores(net, win, pet):
            X = self.pred_inputs(feat(), cmd_q, win, pet)
            return mlp(X.reshape(B * NS, -1), net).reshape(B, NS)

        ctx = dict(cmd_q=cmd_q, valid=valid, adm=adm, box=box, uprev_q=np.round(self.u_prev / p.U_RES), k=k,
                   J_all=J_all, a_star=a_star, feat=feat, pred_scores=pred_scores, o=o, est=est_a)
        d = decide(self.rule, ctx)
        uq = d["uq"]
        if force_uq is not None:
            uq = np.where(np.isfinite(force_uq), force_uq, uq)
        ub = backup(box, p)
        use_b = ~np.isfinite(uq)
        u = np.where(use_b, ub, uq * p.U_RES)
        # ---- plant ----
        u_act = u if self.delay == 0 else self.u_pipe
        l = sc["tau"][:, k] + sc["d"][:, k] + sc["b"] * self.v + sc["grav"] * np.sin(self.q) \
            + sc["coul"] * np.tanh(self.v / 0.05)
        acc = (u_act - l) / sc["J"]
        flex = "flex_Ad" in sc
        if flex:                               # two-mass flexible drive, exact zero-order-hold discretisation
            x = np.stack([self.q, self.v, self.ql, self.vl], 1)
            w = np.stack([u_act - sc["d"][:, k], sc["tau"][:, k]], 1)
            xn = np.einsum("bij,bj->bi", sc["flex_Ad"], x) + np.einsum("bij,bj->bi", sc["flex_Bd"], w)
            l = u_act - sc["J"] * (xn[:, 1] - self.v) / p.T        # lumped load seen at the motor (sample mean)
        e_true = self.q - sc["r"][:, k]
        A = self.acc
        if rec is not None:
            rec.append(dict(k=k, q=self.q.copy(), v=self.v.copy(), e=e_true, u=u.copy(), cmd=cmd_q * p.U_RES,
                            valid=valid.copy(), adm=adm.copy(), win=d["win"].copy(), src=d["src"].copy(),
                            heard=d["heard"].copy(), upheld=d["upheld"].copy(), chal=d["chal"].copy(),
                            Jw=d["Jw"].copy(), Jc=d["Jc"].copy(), backup=use_b.copy(), l=l.copy(),
                            l_lo=est.load_hull()[0], l_hi=est.load_hull()[1], yv=o["yv"].copy(),
                            v_lo=est.v_lo.copy(), v_hi=est.v_hi.copy(), marg=marg.copy()))
            if getattr(self, 'log_J', False):
                rec[-1]['J5'] = J_all().copy()
        A["se"] += e_true**2; A["su"] += u**2; A["tv"] += np.abs(u - self.u_prev); A["nb"] += use_b
        A["emax"] = np.maximum(A["emax"], np.abs(e_true))
        A["viol"] += (np.abs(self.q) > p.Q_BAR) | (np.abs(self.v) > p.V_BAR)
        l_lo, l_hi = est.load_hull()
        A["unsound"] += ((self.q < est.q_lo - 1e-12) | (self.q > est.q_hi + 1e-12) | (self.v < est.v_lo - 1e-12)
                         | (self.v > est.v_hi + 1e-12) | (l < l_lo - 1e-9) | (l > l_hi + 1e-9))
        A["out_family"] += ~in_family(*box, p)
        A["heard"] += d["heard"]; A["upheld"] += d["upheld"]; A["n_eval"] += d["n_eval"]
        A["rej"] += (valid & ~adm).sum(1); A["abst"] += (~valid).sum(1); A["noadm"] += ~(valid & adm).any(1)
        A["n"] += 1
        if "lviol" in A:                       # diagnostics of the confirmatory study
            A["lviol"] += np.abs(l) > p.L_BAR
            A["rviol"] += np.abs(l - np.where(np.isfinite(self.l_last), self.l_last, l)) > p.R_BAR
            if "barred" in d: A["barred"] += d["barred"]
            A["sel"] += (self.ql - sc["r"][:, k])**2 if flex else e_true**2
            if "sens_mask" in sc:
                m = sc["sens_mask"][:, k]; A["se_sens"] += e_true**2 * m; A["n_sens"] += m
            if "fault" in sc:
                m = np.abs(sc["fault"][:, k, :]).max(1) > 0; A["se_seat"] += e_true**2 * m; A["n_seat"] += m
            sr = np.asarray(d["src"]); A["src"][ar, np.where(use_b, NS, np.where((sr >= 0) & (sr < NS), sr, NS + 1)).astype(int)] += 1
        self.l_last = l
        if flex:
            self.q, self.v, self.ql, self.vl = xn[:, 0], xn[:, 1], xn[:, 2], xn[:, 3]
        else:
            self.q = self.q + p.T * self.v + 0.5 * p.T**2 * acc
            self.v = self.v + p.T * acc
        self.u_pipe = u
        self.bank.update(o, u)
        if self.shadow is not None:
            us, vs = self.shadow.commands(o, x_in)
            self.shadow.update(o, u)
            d["shadow_q"] = quantise(us, p); d["shadow_valid"] = vs
            if rec is not None:
                rec[-1]["shadow"] = d["shadow_q"] * p.U_RES; rec[-1]["shadow_valid"] = vs
        self.win_u = np.roll(self.win_u, 1, 1); self.win_u[:, 0] = u
        self.u_prev = u; self.k += 1
        d.update(cmd_q=cmd_q, valid=valid, adm=adm, u=u, x_in=x_in, o=o, ctx=ctx, use_b=use_b)
        return d

    def run(self, n=None, rec=None, hook=None):
        n = self.p.N - self.k if n is None else n
        for _ in range(n):
            d = self.step(rec=rec)
            if hook is not None:
                hook(self, d)
        return self

    def endpoint(self):
        """Primary endpoint: mean squared tracking error normalised by the reference scale."""
        sc = self.sc; n = int(self.acc["n"][0])
        r = sc["r"][:, :self.p.N]
        sref = np.maximum(np.sqrt(((r - r.mean(1, keepdims=True))**2).mean(1)), 0.05)
        return self.acc["se"] / np.maximum(self.acc["n"], 1) / sref**2

    def summary(self):
        A = self.acc; n = np.maximum(A["n"], 1)
        S = dict(ebar=self.endpoint(), rms=np.sqrt(A["se"] / n), effort=np.sqrt(A["su"] / n), tv=A["tv"] / n,
                    backup=A["nb"] / n, emax=A["emax"], viol=A["viol"], unsound=A["unsound"], heard=A["heard"] / n,
                    upheld=A["upheld"] / n, n_eval=A["n_eval"] / n, rej=A["rej"] / n, out_family=A["out_family"],
                    abst=A["abst"] / n, noadm=A["noadm"] / n, incons=self.est.incons.astype(float))
        if "lviol" in A:
            S.update(lviol=A["lviol"] / n, rviol=A["rviol"] / n, rms_load=np.sqrt(A["sel"] / n),
                     se_sens=A["se_sens"], n_sens=A["n_sens"], se_seat=A["se_seat"], n_seat=A["n_seat"],
                     src=A["src"] / n[:, None], barred=A["barred"] / n)
        return S


def stack_rec(rec, keys=None):
    keys = keys or [k for k in rec[0] if k != "k"]
    return {k: np.stack([r[k] for r in rec], 1) for k in keys}
