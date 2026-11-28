"""The five source controllers (teachers), batched, with shadow-mode state updates.

Interface of every seat:
    u = seat.command(obs)            nomination from its own state and the current measurement
    seat.update(obs, u_applied)      internal state driven by the command actually applied
    seat.copy_rows(idx)              clone for counterfactual branches
obs is a dict with yq, yv, r, rv, ra (B,), and previews r_pre, rv_pre, ra_pre (B, PREVIEW+1).
Commands are returned unsaturated; the caller clips and quantises.
"""
from __future__ import annotations
import numpy as np
import scipy.linalg as sla
from .core import P


TAU_AW = 0.02   # back-calculation time constant (s), common to all seats with integral states


class Seat:
    names: tuple = ()

    def copy_rows(self, idx):
        c = self.__class__.__new__(self.__class__)
        c.__dict__.update(self.__dict__)
        for k in self.names:
            setattr(c, k, getattr(self, k)[idx].copy())
        return c

    def valid(self):
        return None

    def update(self, obs, u):
        pass


# ----------------------------------------------------------------------------
# 1. H-infinity output feedback (Doyle, Glover, Khargonekar & Francis 1989)
# ----------------------------------------------------------------------------
def care_indef(A, R, Q):
    """Stabilising solution of A'X + XA + X R X + Q = 0 (R may be indefinite)."""
    n = A.shape[0]
    Ham = np.block([[A, R], [-Q, -A.T]])
    T_, Z, sdim = sla.schur(Ham, sort="lhp")
    if sdim != n:
        raise np.linalg.LinAlgError("no stabilising solution")
    X = Z[n:, :n] @ np.linalg.inv(Z[:n, :n])
    return 0.5 * (X + X.T)


def hinf_plant(cfg, p=P):
    th = 1.0 / p.J0
    A = np.array([[0, 1, 0], [0, -th * p.b0, 0], [1, 0, -cfg["leak"]]])
    B1 = np.array([[0, 0, 0], [th * cfg["wd"], 0, 0], [0, 0, 0]])           # w = [dist, n_q, n_v]
    B2 = np.array([[0], [th], [0]]) / cfg["rho"]                            # input scaled so D12'D12 = I
    C1 = np.array([[0, 0, cfg["cw"]], [cfg["cq"], 0, 0], [0, cfg["cv"], 0], [0, 0, 0]])
    C2 = np.array([[1 / cfg["sq"], 0, 0], [0, 1 / cfg["sv"], 0]])           # outputs scaled so D21 D21' = I
    return A, B1, B2, C1, C2


def hinf_synth(cfg, gamma, p=P):
    A, B1, B2, C1, C2 = hinf_plant(cfg, p)
    g2 = gamma**-2
    X = care_indef(A, g2 * B1 @ B1.T - B2 @ B2.T, C1.T @ C1)
    Y = care_indef(A.T, g2 * C1.T @ C1 - C2.T @ C2, B1 @ B1.T)
    if np.min(np.linalg.eigvalsh(X)) < -1e-8 or np.min(np.linalg.eigvalsh(Y)) < -1e-8:
        raise np.linalg.LinAlgError("X or Y not PSD")
    if np.max(np.abs(np.linalg.eigvals(X @ Y))) >= gamma**2:
        raise np.linalg.LinAlgError("spectral radius condition fails")
    F = -B2.T @ X; L = -Y @ C2.T; Z = np.linalg.inv(np.eye(3) - g2 * Y @ X)
    Aobs = A + g2 * B1 @ B1.T @ X + Z @ L @ C2          # observer part (shadow mode)
    return dict(A=A, B1=B1, B2=B2, C1=C1, C2=C2, X=X, Y=Y, F=F, ZL=Z @ L, Aobs=Aobs)


def hinf_gamma_opt(cfg, p=P):
    lo, hi = 1e-3, 1e3
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        try:
            hinf_synth(cfg, mid, p); hi = mid
        except np.linalg.LinAlgError:
            lo = mid
    return hi


def hinf_norm(s, n_w=400):
    """Closed-loop norm of T_zw by a frequency sweep (release check)."""
    A, B1, B2, C1, C2, F, ZL, Aobs = (s[k] for k in ("A", "B1", "B2", "C1", "C2", "F", "ZL", "Aobs"))
    Ak = Aobs + B2 @ F
    D12 = np.zeros((4, 1)); D12[3, 0] = 1.0
    D21 = np.zeros((2, 3)); D21[0, 1] = 1.0; D21[1, 2] = 1.0
    Acl = np.block([[A, B2 @ F], [-ZL @ C2, Ak]])
    Bcl = np.vstack([B1, -ZL @ D21])
    Ccl = np.hstack([C1, D12 @ F])
    if np.max(np.linalg.eigvals(Acl).real) >= 0:
        return np.inf
    best = 0.0
    for w in np.logspace(-3, 5, n_w):
        G = Ccl @ np.linalg.solve(1j * w * np.eye(6) - Acl, Bcl)
        best = max(best, np.linalg.svd(G, compute_uv=False)[0])
    return best


class Hinf(Seat):
    names = ("xk",)
    default = dict(leak=0.5, wd=1.0, cw=60.0, cq=40.0, cv=0.4, rho=1.0, sq=2e-3, sv=0.05, gfac=1.2)
    space = dict(cw=(50, 5000), cq=(5, 400), cv=(0.05, 3.0), wd=(0.2, 3.0), sq=(5e-4, 1e-2), sv=(0.05, 1.0))

    def __init__(self, B, cfg=None, p=P):
        self.p = p; self.cfg = dict(self.default if cfg is None else cfg)
        self.gopt = hinf_gamma_opt(self.cfg, p)
        self.gamma = self.cfg["gfac"] * self.gopt
        s = hinf_synth(self.cfg, self.gamma, p); self.syn = s
        # shadow-mode observer: xk' = Aobs xk + B2 u_fb/rho_scaled - ZL y_scaled ; zero-order hold
        n = 3
        Bc = np.hstack([s["B2"], -s["ZL"]])
        M = sla.expm(np.block([[s["Aobs"], Bc], [np.zeros((3, n + 3))]]) * p.T)
        self.Ad, self.Bd = M[:n, :n], M[:n, n:]
        self.F = s["F"]
        self.xk = np.zeros((B, 3))

    def command(self, o):
        p = self.p
        return p.J0 * o["ra"] + p.b0 * o["rv"] + (self.xk @ self.F.T)[:, 0] / self.cfg["rho"]

    def update(self, o, u):
        p = self.p; c = self.cfg
        own = np.clip(self.command(o), -p.U_BAR, p.U_BAR)
        ufb = (u - p.J0 * o["ra"] - p.b0 * o["rv"]) * c["rho"]
        inp = np.stack([ufb, (o["yq"] - o["r"]) / c["sq"], (o["yv"] - o["rv"]) / c["sv"]], 1)
        self.xk = self.xk @ self.Ad.T + inp @ self.Bd.T
        # back-calculation on the integral (weight) state: the seat's own output follows the applied command
        self.xk[:, 2] += (p.T / TAU_AW) * (u - own) * c["rho"] / self.F[0, 2]


# ----------------------------------------------------------------------------
# 2. Sliding-mode tracking with a boundary layer (Utkin 1977; Slotine & Sastry 1983)
# ----------------------------------------------------------------------------
class SMC(Seat):
    """Integral sliding surface s = de + 2 lam e + lam^2 z, z = int(e) (Slotine & Li form), equivalent
    control on the nominal model and a switching term k sat(s / phi).  The integrator runs only inside
    the boundary layer and is clamped (conditional integration); it is driven by the measured error,
    so it is the same whoever's command is applied.  cfg['integral'] = 0 gives the classical surface."""
    names = ("z",)
    default = dict(lam=40.0, k=1.0, phi=1.5, integral=1.0)
    space = dict(lam=(15, 120), k=(0.4, 1.6), phi=(0.3, 6.0))

    def __init__(self, B, cfg=None, p=P):
        self.p = p; self.cfg = dict(self.default if cfg is None else cfg)
        self.z = np.zeros(B)

    def _s(self, o):
        c = self.cfg
        e = o["yq"] - o["r"]; ed = o["yv"] - o["rv"]
        if c["integral"]:
            return e, ed, ed + 2 * c["lam"] * e + c["lam"]**2 * self.z
        return e, ed, ed + c["lam"] * e

    def command(self, o):
        p = self.p; c = self.cfg
        e, ed, s = self._s(o)
        acc = o["ra"] - (2 * c["lam"] * ed + c["lam"]**2 * e if c["integral"] else c["lam"] * ed)
        return p.J0 * acc + p.b0 * o["yv"] - c["k"] * np.clip(s / c["phi"], -1, 1)

    def update(self, o, u):
        c = self.cfg
        if c["integral"]:
            e, ed, s = self._s(o)
            zmax = c["phi"] / c["lam"]**2
            own = np.clip(self.command(o), -self.p.U_BAR, self.p.U_BAR)
            dz = np.where(np.abs(s) <= c["phi"], self.p.T * e, 0.0) \
                - (self.p.T / TAU_AW) * (u - own) * c["phi"] / (c["k"] * c["lam"]**2)     # back-calculation
            self.z = np.clip(self.z + dz, -zmax, zmax)


# ----------------------------------------------------------------------------
# 3. Tube MPC (Mayne, Seron & Rakovic 2005), tracking form with previewed feedforward
# ----------------------------------------------------------------------------
class TubeMPC(Seat):
    names = ("x", "z", "y", "res", "lh", "lh_new", "yv_last", "u_last", "has")
    default = dict(w1=40.0, w2=120.0, qq=1.0, qv=3e-4, R=2e-3, dbar=0.3, N=10, iters=40, gobs=60.0)
    space = dict(w1=(15, 80), w2=(60, 250), qv=(3e-5, 3e-3), R=(1e-4, 3e-2), dbar=(0.1, 0.5), gobs=(10, 300))

    def __init__(self, B, cfg=None, p=P):
        self.p = p; c = self.cfg = dict(self.default if cfg is None else cfg)
        T = p.T; th = 1.0 / p.J0; N = int(c["N"]); self.N = N
        A = np.array([[1, T], [0, 1 - T * th * p.b0]]); Bn = th * np.array([0.5 * T * T, T])
        self.A, self.Bn = A, Bn
        # ancillary gain by pole placement at two real, distinct poles
        pd = np.exp(-np.array([c["w1"], c["w2"]]) * T)
        Ctr = np.column_stack([Bn, A @ Bn])
        phiA = (A - pd[0] * np.eye(2)) @ (A - pd[1] * np.eye(2))
        K = -np.array([0, 1.0]) @ np.linalg.inv(Ctr) @ phiA
        AK = A + np.outer(Bn, K)
        lam, V = np.linalg.eig(AK); lam, V = lam.real, V.real
        Vi = np.linalg.inv(V)
        zeta = np.abs(Vi @ Bn) * c["dbar"] / (1 - np.abs(lam))      # invariant parallelotope |Vi x| <= zeta
        self.K, self.V, self.Vi, self.zeta, self.lam = K, V, Vi, zeta, lam
        self.kZ = float(np.abs(K @ V) @ zeta)                       # max |K x| over the tube
        self.zq = float(np.abs(V[0]) @ zeta)                        # position extent of the tube
        # condensed prediction  xbar_i = Sx_i x0 + Su_i v
        Q = np.diag([c["qq"], c["qv"]]); R = c["R"]
        Pf = sla.solve_discrete_are(A, Bn[:, None], Q, np.array([[R]]))
        nv = 2 + N
        Sx = [np.eye(2)]; Su = [np.zeros((2, N))]
        for i in range(N):
            Sx.append(A @ Sx[-1]); s = A @ Su[-1]; s[:, i] += Bn; Su.append(s)
        Hm = np.zeros((nv, nv))
        for i in range(N + 1):
            Mi = np.hstack([Sx[i], Su[i]]); W = Pf if i == N else Q
            Hm += Mi.T @ W @ Mi
        Hm[2:, 2:] += R * np.eye(N)
        # constraints: rows = [Vi x0 (2), v (N), position of xbar_1..N (N)]
        Ac = np.zeros((2 + 2 * N, nv))
        Ac[:2, :2] = Vi
        Ac[2:2 + N, 2:] = np.eye(N)
        for i in range(1, N + 1):
            Ac[1 + N + i] = np.hstack([Sx[i][0], Su[i][0]])
        self.rs = 1.0 / np.linalg.norm(Ac, axis=1)                  # row scaling
        Ac = Ac * self.rs[:, None]
        self.Ac = Ac; self.Hm = Hm
        self.rho, self.sig = 0.1, 1e-6
        sc = np.trace(Hm) / nv
        self.Hs = Hm / sc                                           # cost scaling
        self.Minv = np.linalg.inv(self.Hs + self.sig * np.eye(nv) + self.rho * Ac.T @ Ac)
        self.x = np.zeros((B, nv)); self.z = np.zeros((B, 2 + 2 * N)); self.y = np.zeros((B, 2 + 2 * N))
        self.res = np.zeros(B)
        self._ok = np.ones(B, bool)
        # input-disturbance observer for offset-free tracking (cfg['gobs'] = 0 switches it off)
        self.phi = np.exp(-c["gobs"] * T) if c["gobs"] > 0 else 1.0
        self.lh = np.zeros(B); self.lh_new = np.zeros(B); self.yv_last = np.zeros(B); self.u_last = np.zeros(B)
        self.has = np.zeros(B, bool)

    def bounds(self, o):
        p = self.p; N = self.N
        e = np.stack([o["yq"] - o["r"], o["yv"] - o["rv"]], 1)
        c0 = e @ self.Vi.T
        one = self.u_last - p.b0 * self.yv_last - p.J0 * (o["yv"] - self.yv_last) / p.T
        self.lh_new = np.where(self.has & (self.phi < 1.0), self.phi * self.lh + (1 - self.phi) * one, self.lh)
        uff = p.J0 * o["ra_pre"][:, :N] + p.b0 * o["rv_pre"][:, :N] + np.clip(self.lh_new, -p.L_BAR, p.L_BAR)[:, None]
        lo = np.hstack([c0 - self.zeta, -p.U_BAR + self.kZ - uff, -p.Q_BAR + self.zq - o["r_pre"][:, 1:N + 1]])
        hi = np.hstack([c0 + self.zeta, p.U_BAR - self.kZ - uff, p.Q_BAR - self.zq - o["r_pre"][:, 1:N + 1]])
        return e, uff, lo * self.rs, hi * self.rs

    def solve(self, lo, hi, iters):
        x, z, y = self.x, self.z, self.y
        for _ in range(iters):
            x = (self.sig * x + (self.rho * z - y) @ self.Ac) @ self.Minv
            Ax = x @ self.Ac.T
            z = np.clip(Ax + y / self.rho, lo, hi)
            y = y + self.rho * (Ax - z)
        self.x, self.z, self.y = x, z, y
        self.res = np.max(np.abs(Ax - z), axis=1)

    def command(self, o):
        e, uff, lo, hi = self.bounds(o)
        self._ok = np.all(lo <= hi + 1e-12, axis=1)
        lo = np.minimum(lo, hi)
        self.solve(lo, hi, int(self.cfg["iters"]))
        self._ok &= self.res < 1e-3
        x0 = self.x[:, :2]; v0 = self.x[:, 2]
        return uff[:, 0] + v0 + (e - x0) @ self.K

    def valid(self):
        return self._ok

    def update(self, o, u):
        self.lh = self.lh_new.copy(); self.yv_last = o["yv"].copy(); self.u_last = u.copy()
        self.has = np.ones_like(self.has)


# ----------------------------------------------------------------------------
# 4. Adaptive tracking (Slotine & Li 1987)
# ----------------------------------------------------------------------------
class Adaptive(Seat):
    names = ("a",)
    default = dict(lam=50.0, kd=0.12, gJ=2e-6, gb=2e-5, gt=6.0)
    space = dict(lam=(20, 120), kd=(0.03, 0.4), gJ=(1e-7, 2e-5), gb=(1e-6, 2e-4), gt=(0.5, 40.0))

    def __init__(self, B, cfg=None, p=P):
        self.p = p; self.cfg = dict(self.default if cfg is None else cfg)
        self.a = np.tile(np.array([p.J0, p.b0, 0.0]), (B, 1))

    def _Y(self, o):
        c = self.cfg
        e = o["yq"] - o["r"]; ed = o["yv"] - o["rv"]
        s = ed + c["lam"] * e
        Y = np.stack([o["ra"] - c["lam"] * ed, o["rv"] - c["lam"] * e, np.ones_like(e)], 1)
        return Y, s

    def command(self, o):
        Y, s = self._Y(o)
        return (Y * self.a).sum(1) - self.cfg["kd"] * s

    def update(self, o, u):
        p = self.p; c = self.cfg
        Y, s = self._Y(o)
        own = np.clip(self.command(o), -p.U_BAR, p.U_BAR)
        a = self.a - p.T * np.array([c["gJ"], c["gb"], c["gt"]]) * Y * s[:, None]
        a[:, 2] += (p.T / TAU_AW) * (u - own)                                          # back-calculation
        a[:, 0] = np.clip(a[:, 0], p.J_LO, p.J_HI)
        a[:, 1] = np.clip(a[:, 1], 0.0, p.B_HI)
        a[:, 2] = np.clip(a[:, 2], -p.L_BAR, p.L_BAR)
        self.a = a


# ----------------------------------------------------------------------------
# 5. Disturbance-observer-based tracking (Ohnishi, Shibata & Murakami 1996)
# ----------------------------------------------------------------------------
class DOB(Seat):
    """Lumped-load estimate  lhat' = g (l - lhat)  with  l = u - b0 v - J0 dv/dt,
    discretised exactly for a load held over the sample:
        lhat_k = phi lhat_{k-1} + (1 - phi) (u_{k-1} - b0 v_{k-1} - J0 (v_k - v_{k-1}) / T).
    The estimate is driven by the applied command u_{k-1}."""
    names = ("lh", "lh_new", "yv_last", "u_last", "has")
    default = dict(wn=50.0, zeta=0.9, g=150.0)
    space = dict(wn=(20, 120), zeta=(0.5, 1.5), g=(30, 500))

    def __init__(self, B, cfg=None, p=P):
        self.p = p; self.cfg = dict(self.default if cfg is None else cfg)
        self.phi = np.exp(-self.cfg["g"] * p.T)
        self.lh = np.zeros(B); self.lh_new = np.zeros(B); self.yv_last = np.zeros(B); self.u_last = np.zeros(B)
        self.has = np.zeros(B, bool)

    def lhat(self, o):
        p = self.p
        one = self.u_last - p.b0 * self.yv_last - p.J0 * (o["yv"] - self.yv_last) / p.T
        self.lh_new = np.where(self.has, self.phi * self.lh + (1 - self.phi) * one, self.lh)
        return self.lh_new

    def command(self, o):
        p = self.p; c = self.cfg
        e = o["yq"] - o["r"]; ed = o["yv"] - o["rv"]
        return p.J0 * (o["ra"] - 2 * c["zeta"] * c["wn"] * ed - c["wn"]**2 * e) + p.b0 * o["yv"] + self.lhat(o)

    def update(self, o, u):
        self.lh = self.lh_new.copy(); self.yv_last = o["yv"].copy(); self.u_last = u.copy()
        self.has = np.ones_like(self.has)


CLASSES = [Hinf, SMC, TubeMPC, Adaptive, DOB]


def make_bank(B, cfgs=None, p=P):
    return [cls(B, None if cfgs is None else cfgs[i], p) for i, cls in enumerate(CLASSES)]
