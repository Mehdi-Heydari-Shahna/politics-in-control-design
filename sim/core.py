"""Core of the benchmark: parameters, scenarios, plant, set-membership estimator,
admission check, certified backup, exact audit and the vectorised election.

Everything is batched over episodes (leading dimension B) so that a full study
runs on a CPU.  All quantities are SI.  The plant is the sampled-data servo

    v+ = v + T*theta*(u - l),   q+ = q + T*v + 0.5*T^2*theta*(u - l),
    l  = tau + d + b*v          (lumped load, held over the sample),

with theta = 1/J.  The declared uncertainty model used by the verifier is
theta in [TH_LO, TH_HI], |l| <= L_BAR, |l_{k+1} - l_k| <= R_BAR, and bounded
measurement errors |n_q| <= NQ_BAR, |n_v| <= NV_BAR.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


# ----------------------------------------------------------------------------
# Frozen parameters
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Par:
    T: float = 0.002                 # sample period (s)
    N: int = 2000                    # samples per episode (4 s)
    J0: float = 2.0e-3               # nominal inertia (kg m^2)
    J_LO: float = 1.4e-3             # declared inertia range
    J_HI: float = 2.8e-3
    b0: float = 2.0e-3               # nominal viscous friction (N m s/rad)
    B_LO: float = 1.0e-3
    B_HI: float = 4.0e-3
    U_BAR: float = 2.0               # actuator limit (N m)
    U_RES: float = 2.0 / 2048        # actuator resolution (N m) - 12 bit
    L_BAR: float = 0.8               # bound on lumped load (N m)
    R_BAR: float = 0.075             # bound on lumped-load change per sample (N m)
    TAU_MAX: float = 0.7             # external load range (N m)
    TAU_RATE: float = 0.045          # max external-load change per sample
    D_BAR: float = 0.005             # torque noise bound (N m)
    NQ_BAR: float = 2.0e-4           # declared position error bound (rad)
    NV_BAR: float = 0.30             # declared velocity error bound (rad/s)
    NV_SIG: float = 0.02             # typical velocity noise s.d. (rad/s)
    Q_BAR: float = 3.0               # travel limit (rad)
    V_BAR: float = 20.0              # velocity limit (rad/s)
    R_POS: float = 2.6               # reference position range (rad)
    R_VEL: float = 10.0              # reference velocity bound (rad/s)
    R_ACC: float = 250.0             # reference acceleration bound (rad/s^2)
    PREVIEW: int = 25                # reference preview (samples)
    NCELL: int = 6                   # inertia cells of the estimator
    WINS: tuple = (1, 2, 4, 8, 16)   # load-estimation windows (samples)
    # audit (frozen after development)
    H: int = 25                      # audit horizon (samples)
    WC: float = 50.0                 # continuation-law bandwidth (rad/s)
    ZC: float = 1.0                  # continuation-law damping
    WV: float = 1.0 / 60.0           # velocity-error weight in audit cost (s)

    @property
    def TH_LO(self): return 1.0 / self.J_HI
    @property
    def TH_HI(self): return 1.0 / self.J_LO
    @property
    def A_B(self):   # guaranteed braking deceleration
        return self.TH_LO * (self.U_BAR - self.L_BAR)
    @property
    def A_S(self):   # largest possible acceleration magnitude
        return self.TH_HI * (self.U_BAR + self.L_BAR)


P = Par()
SEATS = ["Hinf", "SMC", "TubeMPC", "Adaptive", "DOB"]


# ----------------------------------------------------------------------------
# Scenario generation
# ----------------------------------------------------------------------------
def _minjerk_acc(t, dur, amp):
    """Acceleration of a minimum-jerk move of size amp and duration dur at time t."""
    s = np.clip(t / dur, 0.0, 1.0)
    return amp / dur**2 * (60 * s - 180 * s**2 + 120 * s**3) * ((t >= 0) & (t <= dur))


def make_reference(rng, N, p=P, kind=None):
    """Reference as a piecewise-constant acceleration sequence, integrated exactly."""
    T = p.T
    acc = np.zeros(N + p.PREVIEW + 1)
    if kind is None:
        kind = "p2p" if rng.random() < 0.7 else "sine"
    if kind == "p2p":
        k = int(rng.integers(20, 80)); pos = 0.0
        while k < N:
            tgt = rng.uniform(-p.R_POS, p.R_POS)
            amp = tgt - pos
            if abs(amp) < 0.05:
                k += 20; continue
            dmin = max(1.875 * abs(amp) / (0.9 * p.R_VEL), np.sqrt(5.7735 * abs(amp) / (0.9 * p.R_ACC)))
            dur = dmin * rng.uniform(1.0, 2.5)
            n = int(np.ceil(dur / T))
            tt = (np.arange(n) + 0.5) * T
            seg = _minjerk_acc(tt, n * T, amp)
            m = min(n, len(acc) - k)
            acc[k:k + m] += seg[:m]
            pos = tgt
            k += n + int(rng.integers(25, 200))
    else:
        t = (np.arange(len(acc)) + 0.5) * T
        tot = np.zeros_like(t)
        for _ in range(int(rng.integers(2, 4))):
            f = rng.uniform(0.3, 3.0); w = 2 * np.pi * f
            a = rng.uniform(0.1, 1.0) * min(p.R_POS / 3, 0.3 * p.R_VEL / w, 0.3 * p.R_ACC / w**2)
            ph = rng.uniform(0, 2 * np.pi)
            tot += -a * w**2 * np.sin(w * t + ph)
        ramp = np.clip(t / 0.3, 0, 1)
        acc = tot * ramp
    # integrate exactly from rest; remove drift so that |r| stays inside R_POS
    vel = np.concatenate([[0.0], np.cumsum(acc[:-1]) * T])
    if kind == "sine":
        vel = vel - np.linspace(0, 1, len(vel)) * 0 - vel.mean() * np.clip(np.arange(len(vel)) * T / 0.3, 0, 1) * 0
    pos = np.concatenate([[0.0], np.cumsum(vel[:-1] * T + 0.5 * T * T * acc[:-1])])
    if np.max(np.abs(pos)) > p.R_POS:       # rescale (keeps the consistency acc->vel->pos)
        s = p.R_POS / np.max(np.abs(pos)); acc, vel, pos = acc * s, vel * s, pos * s
    if np.max(np.abs(vel)) > p.R_VEL:
        s = p.R_VEL / np.max(np.abs(vel)); acc, vel, pos = acc * s, vel * s, pos * s
    return pos, vel, acc


def make_load(rng, N, rate_hz, dur_s=None, p=P, level0=None):
    """External load torque: levels joined by rate-limited ramps.

    rate_hz : mean number of load events per second.
    dur_s   : if given, each event is a pulse that returns to the previous level
              after dur_s seconds (the 'regime duration' of the phase map).
    Returns tau (N,), event start indices and a 0/1 array marking 'changed regime'.
    """
    tau = np.zeros(N); events = []
    lvl = rng.uniform(-0.4, 0.4) if level0 is None else level0
    tgt = np.full(N, lvl)
    k = int(rng.exponential(1.0 / max(rate_hz, 1e-9)) / p.T) + 30
    while k < N - 5:
        new = rng.uniform(-p.TAU_MAX, p.TAU_MAX)
        while abs(new - lvl) < 0.25:
            new = rng.uniform(-p.TAU_MAX, p.TAU_MAX)
        events.append(k)
        if dur_s is None:
            tgt[k:] = new; lvl = new
            k += int(rng.exponential(1.0 / rate_hz) / p.T) + 40
        else:
            n = max(int(round(dur_s / p.T)), 1)
            tgt[k:k + n] = new
            k += n + int(rng.exponential(1.0 / rate_hz) / p.T) + 40
    cur = tgt[0]
    for i in range(N):                       # rate limiter
        cur += np.clip(tgt[i] - cur, -p.TAU_RATE, p.TAU_RATE)
        tau[i] = cur
    return tau, np.array(events, int)


def make_glitch(rng, N, rate_hz, p=P, amp=(0.6, 0.95)):
    """Velocity-sensor bursts inside the declared bound: constant offset for a few samples."""
    off = np.zeros(N); events = []
    if rate_hz <= 0:
        return off, np.array(events, int)
    k = int(rng.exponential(1.0 / rate_hz) / p.T) + 30
    while k < N - 20:
        n = int(rng.integers(3, 13))
        off[k:k + n] = rng.choice([-1, 1]) * rng.uniform(*amp) * p.NV_BAR
        events.append(k)
        k += n + int(rng.exponential(1.0 / rate_hz) / p.T) + 40
    return off, np.array(events, int)


def make_scenarios(seed, B, load_rate=1.5, glitch_rate=1.5, dur_s=None, p=P, N=None,
                   plant="servo", noise_scale=1.0, glitch_amp=(0.6, 0.95), ref_kind=None,
                   J_range=None, profile="envelope", fault_rate=0.0, fault_common=0.3, fault_dur=None,
                   fault_size=4):
    """Batch of B scenarios.  All randomness of an episode comes from (seed, index)."""
    N = p.N if N is None else N
    sc = dict(r=np.zeros((B, N + p.PREVIEW + 1)), rv=np.zeros((B, N + p.PREVIEW + 1)),
              ra=np.zeros((B, N + p.PREVIEW + 1)), tau=np.zeros((B, N)), d=np.zeros((B, N)),
              nq=np.zeros((B, N)), nv=np.zeros((B, N)), glitch=np.zeros((B, N)),
              J=np.zeros(B), b=np.zeros(B), q0=np.zeros(B),
              ev_load=[], ev_glitch=[], seed=np.zeros(B, np.int64),
              grav=np.zeros(B), coul=np.zeros(B))
    for i in range(B):
        rng = np.random.default_rng([seed, i])
        r, rv, ra = make_reference(rng, N, p, ref_kind)
        sc["r"][i], sc["rv"][i], sc["ra"][i] = r, rv, ra
        tau, ev = make_load(rng, N, load_rate, dur_s, p)
        sc["tau"][i] = tau; sc["ev_load"].append(ev)
        sc["d"][i] = rng.uniform(-p.D_BAR, p.D_BAR, N)
        g, evg = make_glitch(rng, N, glitch_rate, p, glitch_amp)
        sc["glitch"][i] = g; sc["ev_glitch"].append(evg)
        nv = np.clip(rng.normal(0, p.NV_SIG * noise_scale, N), -0.3 * p.NV_BAR, 0.3 * p.NV_BAR)
        nv = np.clip(rng.normal(0, p.NV_SIG, N) * noise_scale, -0.3 * p.NV_BAR * max(noise_scale, 1.0), 0.3 * p.NV_BAR * max(noise_scale, 1.0)) if noise_scale != 1.0 else nv
        # the declared bound is respected unless the glitch amplitude itself exceeds it (stress test)
        sc["nv"][i] = np.clip(nv + g, -p.NV_BAR, p.NV_BAR) if max(glitch_amp) <= 1.0 else nv + g
        sc["nq"][i] = rng.uniform(-0.5, 0.5, N) * p.NQ_BAR
        if profile == "typical":              # the distribution the learned parts are trained on
            sc["tau"][i] *= 0.4 / p.TAU_MAX
        lo, hi = ((0.85, 1.15) if profile == "typical" else (0.72, 1.38)) if J_range is None else J_range
        sc["J"][i] = p.J0 * rng.uniform(lo, hi)
        sc["b"][i] = p.b0 * rng.uniform(0.5, 2.0)
        sc["seed"][i] = i
        if plant == "link":                   # held-out plant: gravity-loaded link + Coulomb friction
            sc["grav"][i] = rng.uniform(0.15, 0.35)   # m g l (N m)
            sc["coul"][i] = rng.uniform(0.01, 0.04)   # Coulomb friction (N m)
            sc["tau"][i] *= 0.45                       # keeps |l| <= L_BAR with gravity
    if fault_rate > 0:
        sc["fault"] = np.zeros((B, N, 5)); sc["ev_fault"] = []; sc["fault_common"] = np.zeros((B, N), bool)
        for i in range(B):
            rng = np.random.default_rng([seed, i, 77])
            f, ev, cm = make_faults(rng, N, fault_rate, fault_common, fault_dur, fault_size, p)
            sc["fault"][i] = f; sc["ev_fault"].append(ev); sc["fault_common"][i] = cm
    return sc


def make_faults(rng, N, rate_hz, p_common, dur=None, size=4, p=P):
    """Seat-output faults: for a burst, an additive bias on the commands of the affected seats.
    With probability p_common the fault is common-mode and hits `size` seats with the same bias
    (the healthy seat is then a correct lone dissenter); otherwise it hits one seat (a wrong lone
    dissenter).  p_common is the ex-ante reliability of dissent; dur (samples) the regime duration."""
    f = np.zeros((N, 5)); ev = []; cm = np.zeros(N, bool)
    k = int(rng.exponential(1.0 / rate_hz) / p.T) + 50
    while k < N - 10:
        n = int(rng.integers(10, 101)) if dur is None else int(dur)
        common = rng.random() < p_common
        seats = rng.choice(5, size if common else 1, replace=False)
        bias = rng.choice([-1, 1]) * rng.uniform(0.2, 0.6)
        f[k:k + n, seats] = bias; cm[k:k + n] = common
        ev.append((k, n, common, tuple(int(x) for x in seats), bias))
        k += n + int(rng.exponential(1.0 / rate_hz) / p.T) + 50
    return f, ev, cm


def sub_scen(sc, idx):
    """Rows idx of a scenario batch."""
    out = {}
    for k, v in sc.items():
        if isinstance(v, list):
            out[k] = [v[i] for i in idx]
        else:
            out[k] = v[idx]
    return out


# ----------------------------------------------------------------------------
# Set-membership estimator (information set) -- sound under the declared model
# ----------------------------------------------------------------------------
class Estimator:
    """Box in (q, v), and per-inertia-cell interval of the current lumped load.

    Soundness: every constraint used is implied by the declared bounds.
      * (q, v) box = one-step prediction of the previous box  INTERSECT  measurement box.
      * load, for each window n and inertia cell [Jlo, Jhi]:
            l_k in  mean(u over window) - J * (dv_meas +/- 2 NV_BAR)/(n T)  +/- R_BAR (n+1)/2
        because v_k - v_{k-n} = T/J * sum(u_j - l_j) and |l_k - l_j| <= R_BAR (k - j).
        Here l_k is the load acting from sample k to k+1; the intervals are also
        intersected with the previous interval inflated by R_BAR and with [-L_BAR, L_BAR].
      * a cell whose interval becomes empty is falsified for the rest of the episode.
    If every cell is falsified or the (q, v) box is empty, the data contradict the
    declared model: the estimator resets and raises the 'inconsistent' flag.
    """

    def __init__(self, B, p=P):
        self.p = p; self.B = B
        W = max(p.WINS)
        self.yv_hist = np.zeros((B, W + 1)); self.u_hist = np.zeros((B, W))
        self.count = np.zeros(B, int)
        edges = np.linspace(p.J_LO, p.J_HI, p.NCELL + 1)
        self.Jlo, self.Jhi = edges[:-1], edges[1:]
        self.Jmid = 0.5 * (self.Jlo + self.Jhi)
        self.alive = np.ones((B, p.NCELL), bool)
        self.l_lo = np.full((B, p.NCELL), -p.L_BAR); self.l_hi = np.full((B, p.NCELL), p.L_BAR)
        self.q_lo = np.zeros(B); self.q_hi = np.zeros(B)
        self.v_lo = np.zeros(B); self.v_hi = np.zeros(B)
        self.incons = np.zeros(B, int)
        self.first = True

    def copy_rows(self, idx):
        e = Estimator.__new__(Estimator)
        e.p = self.p; e.B = len(idx); e.first = self.first
        e.Jlo, e.Jhi, e.Jmid = self.Jlo, self.Jhi, self.Jmid
        for k in ("yv_hist", "u_hist", "count", "alive", "l_lo", "l_hi", "q_lo", "q_hi",
                  "v_lo", "v_hi", "incons"):
            setattr(e, k, getattr(self, k)[idx].copy())
        return e

    def update(self, yq, yv, u_prev):
        """Measurement y_k has arrived; u_prev was applied over the last sample."""
        p = self.p; T = p.T
        mq_lo, mq_hi = yq - p.NQ_BAR, yq + p.NQ_BAR
        mv_lo, mv_hi = yv - p.NV_BAR, yv + p.NV_BAR
        if self.first:
            self.q_lo, self.q_hi, self.v_lo, self.v_hi = mq_lo, mq_hi, mv_lo, mv_hi
            self.yv_hist[:, 0] = yv
            self.first = False
            return
        a_lo, a_hi = accel_range(u_prev, p)
        pq_lo = self.q_lo + T * self.v_lo + 0.5 * T * T * a_lo
        pq_hi = self.q_hi + T * self.v_hi + 0.5 * T * T * a_hi
        pv_lo = self.v_lo + T * a_lo; pv_hi = self.v_hi + T * a_hi
        q_lo, q_hi = np.maximum(pq_lo, mq_lo), np.minimum(pq_hi, mq_hi)
        v_lo, v_hi = np.maximum(pv_lo, mv_lo), np.minimum(pv_hi, mv_hi)
        bad = (q_lo > q_hi) | (v_lo > v_hi)
        q_lo = np.where(bad, mq_lo, q_lo); q_hi = np.where(bad, mq_hi, q_hi)
        v_lo = np.where(bad, mv_lo, v_lo); v_hi = np.where(bad, mv_hi, v_hi)
        self.q_lo, self.q_hi, self.v_lo, self.v_hi = q_lo, q_hi, v_lo, v_hi
        # histories: yv_hist[:, 0] is newest
        self.yv_hist = np.roll(self.yv_hist, 1, axis=1); self.yv_hist[:, 0] = yv
        self.u_hist = np.roll(self.u_hist, 1, axis=1); self.u_hist[:, 0] = u_prev
        self.count += 1
        # load intervals: previous interval inflated by the rate bound
        lo = np.maximum(self.l_lo - p.R_BAR, -p.L_BAR); hi = np.minimum(self.l_hi + p.R_BAR, p.L_BAR)
        cu = np.cumsum(self.u_hist, axis=1)
        for n in p.WINS:
            ok = self.count >= n
            dv = self.yv_hist[:, 0] - self.yv_hist[:, n]
            ubar = cu[:, n - 1] / n
            d_lo = (dv - 2 * p.NV_BAR) / (n * T); d_hi = (dv + 2 * p.NV_BAR) / (n * T)
            # interval product J * [d_lo, d_hi], J in [Jlo, Jhi] > 0
            prod_lo = np.minimum(d_lo[:, None] * self.Jlo, d_lo[:, None] * self.Jhi)
            prod_hi = np.maximum(d_hi[:, None] * self.Jlo, d_hi[:, None] * self.Jhi)
            # the window gives the mean of l_{k-n..k-1}; l_k (current) differs by <= R_BAR (n+1)/2
            sl = p.R_BAR * (n + 1) / 2
            c_lo = ubar[:, None] - prod_hi - sl; c_hi = ubar[:, None] - prod_lo + sl
            lo = np.where(ok[:, None], np.maximum(lo, c_lo), lo)
            hi = np.where(ok[:, None], np.minimum(hi, c_hi), hi)
        self.alive &= (lo <= hi)
        dead = ~self.alive.any(axis=1)
        if dead.any():                        # data contradict the declared model
            self.alive[dead] = True
            lo[dead] = -p.L_BAR; hi[dead] = p.L_BAR
        self.incons += (bad | dead)
        self.l_lo, self.l_hi = lo, hi

    def load_hull(self):
        lo = np.where(self.alive, self.l_lo, np.inf).min(axis=1)
        hi = np.where(self.alive, self.l_hi, -np.inf).max(axis=1)
        return lo, hi


def accel_range(u, p=P):
    """Range of theta*(u - l) over the declared theta and load ranges."""
    hi_arg = u + p.L_BAR; lo_arg = u - p.L_BAR
    a_hi = np.where(hi_arg >= 0, p.TH_HI * hi_arg, p.TH_LO * hi_arg)
    a_lo = np.where(lo_arg <= 0, p.TH_HI * lo_arg, p.TH_LO * lo_arg)
    return a_lo, a_hi


# ----------------------------------------------------------------------------
# Certified envelope, admission check and backup
# ----------------------------------------------------------------------------
def h_plus(q, v, p=P):
    vp = np.maximum(v, 0.0)
    return q + p.T * vp + vp * vp / (2 * p.A_B)


def h_minus(q, v, p=P):
    vm = np.maximum(-v, 0.0)
    return q - p.T * vm - vm * vm / (2 * p.A_B)


def in_family(q_lo, q_hi, v_lo, v_hi, p=P):
    """Membership of the box in the certified family C."""
    return ((h_plus(q_hi, v_hi, p) <= p.Q_BAR) & (h_minus(q_lo, v_lo, p) >= -p.Q_BAR)
            & (v_hi <= p.V_BAR) & (v_lo >= -p.V_BAR))


def admit(est_box, u, p=P):
    """Admission check of commands u (broadcast against the box arrays).

    Returns (admitted, margin).  The successor box is the one-step prediction; the
    next information set is a subset of it, and C is closed under taking subsets.
    The margin is the smallest constraint slack, in units of travel (rad) for the
    position barriers and scaled by T for the velocity bounds.
    """
    q_lo, q_hi, v_lo, v_hi = est_box
    T = p.T
    a_lo, a_hi = accel_range(u, p)
    nq_hi = q_hi + T * v_hi + 0.5 * T * T * a_hi; nv_hi = v_hi + T * a_hi
    nq_lo = q_lo + T * v_lo + 0.5 * T * T * a_lo; nv_lo = v_lo + T * a_lo
    m = np.minimum.reduce([p.Q_BAR - h_plus(nq_hi, nv_hi, p), h_minus(nq_lo, nv_lo, p) + p.Q_BAR,
                           (p.V_BAR - nv_hi) * T, (nv_lo + p.V_BAR) * T,
                           (p.U_BAR - np.abs(u)) + 0 * nq_hi + 1e-12])
    return m >= 0, m


def backup_params(p=P):
    """Band widths of the backup law (Supplementary Proposition 2):
    dv = largest one-sample change of velocity; dh = largest one-sample increase of the barrier h+."""
    dv = p.T * p.A_S
    dh = p.T * p.V_BAR * (1 + p.A_S / p.A_B) + 1.5 * p.T**2 * p.A_S + (p.T * p.A_S)**2 / (2 * p.A_B)
    return dv, dh


def envelope_conditions(p=P):
    """Parameter conditions (P1)-(P3) under which the backup is admissible on the whole certified family."""
    dv, dh = backup_params(p)
    psiV = p.T * p.V_BAR + p.V_BAR**2 / (2 * p.A_B)
    return dict(P1=p.U_BAR > p.L_BAR, P2=p.V_BAR >= 2 * dv + 2 * p.NV_BAR,
                P3=2 * p.Q_BAR >= 2 * dh + 2 * p.NQ_BAR + psiV, dv=dv, dh=dh, psiV=psiV, a_b=p.A_B, a_s=p.A_S)


def backup(est_box, p=P):
    """Certified backup law beta: a function of the information set only."""
    q_lo, q_hi, v_lo, v_hi = est_box
    dv, dh = backup_params(p)
    vc = 0.5 * (v_lo + v_hi)
    u = np.clip(-0.2 * vc, -p.U_BAR, p.U_BAR)                    # gentle braking in the interior
    u = np.where(h_minus(q_lo, v_lo, p) < -p.Q_BAR + dh, p.U_BAR, u)
    u = np.where(h_plus(q_hi, v_hi, p) > p.Q_BAR - dh, -p.U_BAR, u)
    u = np.where(v_lo < -p.V_BAR + dv, p.U_BAR, u)
    u = np.where(v_hi > p.V_BAR - dv, -p.U_BAR, u)
    return u


# ----------------------------------------------------------------------------
# Exact audit: worst-case H-step cost under the declared audit model
# ----------------------------------------------------------------------------
class Audit:
    """J(a) = max over the audit model of sum_{j=1..H} e_q^2 + (WV e_v)^2.

    Audit model: inertia in the midpoints of the surviving cells; (q, v) in the
    information box; lumped load constant over the horizon, in the interval that
    is compatible with that cell.  First command a, then the fixed affine
    continuation u = J0 (ra - kp e_q - kd e_v) + l_c, with l_c the midpoint of the
    load hull.  For a fixed inertia the trajectory is affine in (q, v, load) and
    the cost is convex, so the maximum over the box is attained at a vertex:
    enumeration is exact (L = U = J).
    """

    def __init__(self, p=P, H=None, Jmid=None):
        self.p = p; H = p.H if H is None else H; self.H = H
        T = p.T
        edges = np.linspace(p.J_LO, p.J_HI, p.NCELL + 1)
        self.Jmid = 0.5 * (edges[:-1] + edges[1:]) if Jmid is None else Jmid
        th = 1.0 / self.Jmid; M = len(th)
        kp, kd = p.WC**2, 2 * p.ZC * p.WC
        g = np.array([0.5 * T * T, T])
        A = np.array([[1, T], [0, 1.0]])
        W2 = np.diag([1.0, p.WV**2])
        self.A, self.g, self.th = A, g, th
        self.Q = np.zeros((M, 2, 2)); self.G = np.zeros((M, H, 2)); self.Sv = np.zeros((M, 2))
        self.N1 = np.zeros((M, H, H)); self.n2 = np.zeros((M, H)); self.n3 = np.zeros(M)
        for m in range(M):
            Phi = A - np.outer(g, [kp, kd]) * th[m] * p.J0
            Pj = [np.eye(2)]
            for j in range(1, H):
                Pj.append(Phi @ Pj[-1])
            # e_j = Pj[j-1] e_1 + sum_{i=1}^{j-1} Pj[j-1-i] g f_i,   j = 1..H
            Rm = np.zeros((H, 2, H))            # R_j as a linear map of ra_{0..H-1} (index i)
            for j in range(1, H + 1):
                for i in range(1, j):
                    Rm[j - 1, :, i] = Pj[j - 1 - i] @ g
            Sm = Rm[:, :, 1:].sum(axis=2)       # S_j
            self.Q[m] = sum(Pj[j].T @ W2 @ Pj[j] for j in range(H))
            self.G[m] = np.einsum("jba,bc,jci->ia", np.stack(Pj), W2, Rm)   # sum_j Pj' W2 R_j  -> (H,2)
            self.Sv[m] = np.einsum("jba,bc,jc->a", np.stack(Pj), W2, Sm)
            self.N1[m] = np.einsum("jai,ab,jbk->ik", Rm, W2, Rm)
            self.n2[m] = np.einsum("jai,ab,jb->i", Rm, W2, Sm)
            self.n3[m] = np.einsum("ja,ab,jb->", Sm, W2, Sm)

    def cost(self, est, a, eq_c, ev_c, ra_prev, return_all=False):
        """est: Estimator; a: (B, C) candidate commands; eq_c, ev_c: (B,) offsets so that
        e_q = q - eq_c, e_v = v - ev_c (the current reference position and velocity);
        ra_prev: (B, H) previewed reference acceleration ra_k .. ra_{k+H-1}.
        Returns J (B, C)."""
        p = self.p; th = self.th; M = len(th)
        l_lo, l_hi = est.load_hull()
        lc = 0.5 * (l_lo + l_hi)
        # vertices
        e0q = np.stack([est.q_lo, est.q_hi], 1) - eq_c[:, None]        # (B,2)
        e0v = np.stack([est.v_lo, est.v_hi], 1) - ev_c[:, None]        # (B,2)
        ls = np.stack([np.where(est.alive, est.l_lo, lc[:, None]),
                       np.where(est.alive, est.l_hi, lc[:, None])], 2)  # (B,M,2)
        T = p.T
        # e1 = A e0 + g (th (a - l) - ra_0);   shape (B, C, M, 2q, 2v, 2l, 2)
        f = th[None, None, :, None] * (a[:, :, None, None] - ls[:, None, :, :]) - ra_prev[:, 0][:, None, None, None]
        e1q = (e0q[:, None, None, :, None, None] + T * e0v[:, None, None, None, :, None]
               + 0.5 * T * T * f[:, :, :, None, None, :])
        e1v = e0v[:, None, None, None, :, None] + T * f[:, :, :, None, None, :] + 0 * e1q
        rho = (th * p.J0 - 1.0)                                            # (M,)
        sig = ls - lc[:, None, None]                                      # (B,M,2)
        pR = np.einsum("mia,bi->bma", self.G, ra_prev)                    # (B,M,2)
        pv = rho[None, :, None, None] * pR[:, :, None, :] - (th[None, :, None] * sig)[..., None] * self.Sv[None, :, None, :]
        rN = np.einsum("bi,mik,bk->bm", ra_prev, self.N1, ra_prev)
        rn2 = np.einsum("mi,bi->bm", self.n2, ra_prev)
        const = (rho**2)[None, :, None] * rN[:, :, None] - 2 * rho[None, :, None] * th[None, :, None] * sig * rn2[:, :, None] \
            + (th**2)[None, :, None] * sig**2 * self.n3[None, :, None]    # (B,M,2)
        Q = self.Q
        quad = (Q[None, None, :, None, None, None, 0, 0] * e1q**2 + 2 * Q[None, None, :, None, None, None, 0, 1] * e1q * e1v
                + Q[None, None, :, None, None, None, 1, 1] * e1v**2)
        lin = 2 * (e1q * pv[:, None, :, None, None, :, 0] + e1v * pv[:, None, :, None, None, :, 1])
        c = quad + lin + const[:, None, :, None, None, :]
        c = np.where(est.alive[:, None, :, None, None, None], c, -np.inf)
        J = c.max(axis=(2, 3, 4, 5))
        return J

    def best_command(self, est, eq_c, ev_c, ra_prev, n_grid=41):
        """Minimiser of the convex function J over the actuator range (grid + parabola)."""
        p = self.p
        grid = np.linspace(-p.U_BAR, p.U_BAR, n_grid)
        Jg = self.cost(est, np.broadcast_to(grid, (est.B, n_grid)).copy(), eq_c, ev_c, ra_prev)
        i = np.clip(Jg.argmin(1), 1, n_grid - 2); r = np.arange(est.B)
        y0, y1, y2 = Jg[r, i - 1], Jg[r, i], Jg[r, i + 1]
        den = y0 - 2 * y1 + y2
        off = np.where(den > 1e-18, 0.5 * (y0 - y2) / np.where(den > 1e-18, den, 1.0), 0.0)
        return np.clip(grid[i] + np.clip(off, -1, 1) * (grid[1] - grid[0]), -p.U_BAR, p.U_BAR)


# ----------------------------------------------------------------------------
# Vectorised rank-score election (matches constitution_ref.election.elect)
# ----------------------------------------------------------------------------
def elect_batch(cmd_q, valid, admitted, u_prev_q, weights=None, tie_tol=0.0):
    """cmd_q: (B, n) quantised commands (integer grid units, as float);
    valid: (B, n) seat nominations valid;  admitted: (B, n) candidate admitted;
    u_prev_q: (B,) previous applied command in grid units; weights: (B, n) or None.
    Returns winner seat index (B,) (lowest-index sponsor of the winning candidate, -1 if none),
    scores (B, n) (NaN for non-representatives), rep mask (B, n).
    """
    B, n = cmd_q.shape
    cand = valid & admitted
    same = cmd_q[:, :, None] == cmd_q[:, None, :]                       # (B,j,k)
    lower = np.tril(np.ones((n, n), bool), -1)                         # k < j
    dup = (same & cand[:, None, :] & lower[None]).any(axis=2)          # an earlier seat has it
    rep = cand & ~dup
    d = np.abs(cmd_q[:, :, None] - cmd_q[:, None, :])                  # (B, voter i, cand j)
    gap = d[:, :, None, :] - d[:, :, :, None]                          # d_ik - d_ij  -> (B,i,j,k)
    s = np.where(gap > tie_tol, 1.0, np.where(gap < -tie_tol, 0.0, 0.5))
    pair = rep[:, None, :, None] & rep[:, None, None, :] & ~np.eye(n, dtype=bool)[None, None]
    pts = (s * pair).sum(axis=3)                                       # (B,i,j)
    w = valid.astype(float) if weights is None else weights * valid
    scores = (w[:, :, None] * pts).sum(axis=1)                         # (B,j)
    scores = np.where(rep, scores, -np.inf)
    best = scores.max(axis=1, keepdims=True)
    tied = rep & (scores >= best - 1e-9)
    prox = np.where(tied, np.abs(cmd_q - u_prev_q[:, None]), np.inf)
    tied2 = tied & (prox <= prox.min(axis=1, keepdims=True) + tie_tol)
    key = np.where(tied2, cmd_q, np.inf)
    win = key.argmin(axis=1)
    win = np.where(rep.any(axis=1), win, -1)
    return win, np.where(rep, scores, np.nan), rep, pts


def quantise(u, p=P):
    return np.round(np.clip(u, -p.U_BAR, p.U_BAR) / p.U_RES)
