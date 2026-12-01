"""UB-0: exact per-slot upper bound on the number of successful tasks (docs/lin2025_spec.md Section 15.2).

Why it is an upper bound (env-v3.1, A-46, A-47). An offloaded task n on UAV k succeeds only if (i) its rate
R_n >= R_0, and R_n <= Rmax_nk = B_m log2(1 + |h_nk|^2 p_max / sigma^2) (full power, full carrier, no co-channel
user: interference and a smaller power or bandwidth can only lower the rate); (ii) it completes no earlier than
T0_n + p_n >= t_nk + p_n with t_nk = C_n / Rmax_nk, so t_nk + p_n <= D_n is necessary (eligibility e_nk); (iii) the
set of tasks completed on time on one non-preemptive CPU is feasible for EDF with a common release time 0
(delaying arrivals and removing idle time only helps feasibility), and that test is the cumulative-sum
constraint below. A locally computed task succeeds iff T^l_n <= D_n (l_n). Energy is never binding (test T-13)
and is ignored, which can only raise the bound. So every policy's number of successes in a slot is <= UB-0.
The assignment problem (each task: local or one UAV; maximise the number of successes) is solved exactly as a
MILP with scipy.optimize.milp; `ub0_bruteforce` enumerates all (K+1)^N assignments for tests.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

DEFAULT_TIME_LIMIT_S = 120.0  # spec 16.2: solver limit per MILP


def _solve(cost, constraints, integrality, bounds, *, time_limit, offset, trivial, what):
    """Solve one MILP with a time limit. Returns (bound on the number of successes, optimal: bool).

    `offset - fun` is the number of successes (offset = number of locally feasible tasks for UB-0, 0 for UB-H).
    Optimal: round(offset - fun). Stopped at the limit (status 1): the dual bound db is a lower bound on the
    minimised `fun`, so offset - db is a valid upper bound and floor(offset - db + 1e-9) is returned (spec 16.2;
    never the incumbent); with no usable dual bound the trivial bound `trivial` is returned. Flagged optimal=False.
    """
    res = milp(cost, constraints=constraints, integrality=integrality, bounds=bounds,
               options={"time_limit": float(time_limit)})
    if res.success:
        return round(offset - float(res.fun)), True
    if getattr(res, "status", None) == 1:
        db = getattr(res, "mip_dual_bound", None)
        if db is not None and np.isfinite(db):
            return int(np.floor(offset - float(db) + 1e-9)), False
        return int(trivial), False
    raise RuntimeError(f"{what} MILP failed: {res.message}")


def _prepare(sizes, deadlines, gains, *, c_cyc, f_sensor_hz, f_c, bw_hz, p_max_w, noise_w, rate_req_bps):
    c = np.asarray(sizes, dtype=float)
    d = np.asarray(deadlines, dtype=float)
    g = np.asarray(gains, dtype=float)
    local = (c * c_cyc / f_sensor_hz <= d).astype(float)  # l_n
    rmax = bw_hz * np.log2(1.0 + g * p_max_w / noise_w)  # Rmax_nk
    t_nk = c[:, None] / rmax
    proc = c * c_cyc / f_c  # p_n
    elig = (rmax >= rate_req_bps) & (t_nk + proc[:, None] <= d[:, None])  # e_nk
    order = sorted(range(c.size), key=lambda i: (d[i], i))  # EDF key (D_i, i)
    return local, proc, d, elig, order


def ub0_arrays_flag(sizes, deadlines, gains, *, c_cyc, f_sensor_hz, f_c, bw_hz, p_max_w, noise_w, rate_req_bps,
                    time_limit=DEFAULT_TIME_LIMIT_S) -> tuple[int, bool]:
    """UB-0 of one slot as (value, optimal). gains has shape (N, K). f_c may be inf (processing time exactly 0,
    regime R-A of spec 16.1). If HiGHS stops at `time_limit` before proving optimality, value is
    floor(dual bound + 1e-9), still a valid upper bound, and optimal is False (spec 16.2)."""
    local, proc, d, elig, order = _prepare(
        sizes, deadlines, gains, c_cyc=c_cyc, f_sensor_hz=f_sensor_hz, f_c=f_c, bw_hz=bw_hz,
        p_max_w=p_max_w, noise_w=noise_w, rate_req_bps=rate_req_bps,
    )
    n, k = elig.shape
    nv = n * k  # x[i, u] at index i * k + u
    cost = np.zeros(nv)  # maximise sum l_n (1 - sum_u x) + sum_u x -> minimise -(1 - l_n) x
    for i in range(n):
        cost[i * k:(i + 1) * k] = -(1.0 - local[i])
    ub = elig.astype(float).ravel()
    rows, hi = [], []
    for i in range(n):  # one place per task
        r = np.zeros(nv)
        r[i * k:(i + 1) * k] = 1.0
        rows.append(r)
        hi.append(1.0)
    big_m = float(proc.sum())
    for u in range(k):  # EDF feasibility, common release 0
        for pos, j in enumerate(order):
            r = np.zeros(nv)
            for i in order[:pos + 1]:
                r[i * k + u] += proc[i]
            r[j * k + u] += big_m  # sum p_i x_iu + M x_ju <= D_j + M
            rows.append(r)
            hi.append(float(d[j]) + big_m)
    return _solve(cost, LinearConstraint(np.array(rows), -np.inf, np.array(hi)), np.ones(nv),
                  Bounds(np.zeros(nv), ub), time_limit=time_limit, offset=float(local.sum()), trivial=n,
                  what="UB-0")


def ub0_arrays(sizes, deadlines, gains, *, c_cyc, f_sensor_hz, f_c, bw_hz, p_max_w, noise_w, rate_req_bps,
               time_limit=DEFAULT_TIME_LIMIT_S) -> int:
    """UB-0 of one slot (number of tasks); see ub0_arrays_flag for the time limit and f_c = inf."""
    return ub0_arrays_flag(sizes, deadlines, gains, c_cyc=c_cyc, f_sensor_hz=f_sensor_hz, f_c=f_c, bw_hz=bw_hz,
                           p_max_w=p_max_w, noise_w=noise_w, rate_req_bps=rate_req_bps, time_limit=time_limit)[0]


def ub0_bruteforce(sizes, deadlines, gains, *, c_cyc, f_sensor_hz, f_c, bw_hz, p_max_w, noise_w, rate_req_bps) -> int:
    """Reference: enumerate all (K+1)^N assignments (0 = local) with the EDF cumulative test. For tests only."""
    local, proc, d, elig, order = _prepare(
        sizes, deadlines, gains, c_cyc=c_cyc, f_sensor_hz=f_sensor_hz, f_c=f_c, bw_hz=bw_hz,
        p_max_w=p_max_w, noise_w=noise_w, rate_req_bps=rate_req_bps,
    )
    n, k = elig.shape
    best = 0
    for assign in itertools.product(range(k + 1), repeat=n):
        if any(a > 0 and not elig[i, a - 1] for i, a in enumerate(assign)):
            continue
        ok = True
        for u in range(1, k + 1):
            acc = 0.0
            for i in order:
                if assign[i] == u:
                    acc += proc[i]
                    if acc > d[i]:
                        ok = False
                        break
            if not ok:
                break
        if ok:
            best = max(best, sum(1 if a > 0 else int(local[i]) for i, a in enumerate(assign)))
    return best


def ub0_slot(env) -> int:
    """UB-0 of the env's current slot (call before step; uses env.channel_gain, which includes A-44)."""
    cfg = env.cfg
    if cfg.uav_compute_hz is None:
        raise ValueError("UB-0 needs uav_compute_hz (env-v3.1)")
    return ub0_arrays(
        env.task_sizes, env.task_deadlines, env.channel_gain, c_cyc=cfg.c_cyc, f_sensor_hz=cfg.f_sensor_hz,
        f_c=cfg.uav_compute_hz, bw_hz=cfg.subcarrier_bw_hz, p_max_w=cfg.p_max_w, noise_w=cfg.noise_w,
        rate_req_bps=cfg.rate_req_bps,
    )


def ub0_slot_flag(env, *, f_c=None, time_limit=DEFAULT_TIME_LIMIT_S) -> tuple[int, bool]:
    """(UB-0, optimal) of the env's current slot. Without UAV compute (v1.x, regime R-A) pass f_c=inf: v1.x has
    no UAV processing time, so the bound is exact for it (spec 16.2). Uses env.channel_gain (A-44 included)."""
    cfg = env.cfg
    fc = cfg.uav_compute_hz if cfg.uav_compute_hz is not None else f_c
    if fc is None:
        raise ValueError("UB-0 needs uav_compute_hz or an explicit f_c (inf for v1.x)")
    return ub0_arrays_flag(
        env.task_sizes, env.task_deadlines, env.channel_gain, c_cyc=cfg.c_cyc, f_sensor_hz=cfg.f_sensor_hz,
        f_c=fc, bw_hz=cfg.subcarrier_bw_hz, p_max_w=cfg.p_max_w, noise_w=cfg.noise_w,
        rate_req_bps=cfg.rate_req_bps, time_limit=time_limit,
    )


# --------------------------------------------------------------------------------------------------------------
# UB-H: per-episode (cycle) bound with a per-sensor energy budget (docs/extension_design.md Section 11.3).
#
# Validity. Fix one episode of H slots; the task streams and channels do not depend on actions. For every policy the
# set of tasks that succeed gives a feasible point of the MILP below:
#  (a) a locally computed task succeeds only if T^l <= D (l) and then costs exactly eL = kappa F^2 c_cyc C;
#  (b) an offloaded task on UAV k succeeds only if it passes the UB-0 eligibility (Rmax >= R_0, t_nk + p_n <= D) and,
#      per slot and UAV, the EDF cumulative test (UB-0 argument); completion >= T^0 + p_n, so its rate satisfies
#      R >= R_req = max(R_0, C / (D - p_n)); R <= B log2(1 + g p / sigma^2) (no interference, full carrier) gives
#      p >= p_min = (2^(R_req/B) - 1) sigma^2 / g; since p / log2(1 + a p) increases in p, its energy
#      p C / R >= p_min C / R_req = eO;
#  (c) a failed or skipped task is charged 0 (the environment charges >= 0);
#  (d) every sensor spends at most its budget, so the sum of eL / eO over its successes is <= budget (A-20 only
#      lets the environment spend less than the requirement, never more than the battery).
# Hence every policy's successes in an episode are <= the MILP optimum. The bound is per episode, not per slot:
# energy moves across slots. Reading: gains of shape (N, K) are used for all H slots; x is forced to 0 when
# p_min > p_max (never happens for an eligible task up to float rounding).
# --------------------------------------------------------------------------------------------------------------

_TOL = 1e-12
_E_SCALE = 1.0e6  # energy rows in microjoule: keeps costs well above the solver's 1e-6 feasibility tolerance


def _ubh_prepare(sizes, deadlines, gains, *, c_cyc, f_sensor_hz, kappa, f_c, bw_hz, p_max_w, noise_w, rate_req_bps):
    c = np.asarray(sizes, dtype=float)
    d = np.asarray(deadlines, dtype=float)
    h, n = c.shape
    g = np.asarray(gains, dtype=float)
    if g.ndim == 2:
        g = np.broadcast_to(g, (h, *g.shape))
    k = g.shape[2]
    local = np.zeros((h, n))
    proc = np.zeros((h, n))
    elig = np.zeros((h, n, k), dtype=bool)
    orders = []
    for t in range(h):
        loc, pr, _, el, order = _prepare(
            c[t], d[t], g[t], c_cyc=c_cyc, f_sensor_hz=f_sensor_hz, f_c=f_c, bw_hz=bw_hz, p_max_w=p_max_w,
            noise_w=noise_w, rate_req_bps=rate_req_bps,
        )
        local[t], proc[t], elig[t] = loc, pr, el
        orders.append(order)
    e_loc = kappa * f_sensor_hz**2 * c_cyc * c  # eL
    slack = d - proc
    with np.errstate(divide="ignore", invalid="ignore"):
        r_req = np.maximum(rate_req_bps, c / slack)
        p_min = (2.0 ** (r_req[:, :, None] / bw_hz) - 1.0) * noise_w / g
        e_off = p_min * (c / r_req)[:, :, None]  # eO
    elig = elig & (slack[:, :, None] > 0) & (p_min <= p_max_w * (1.0 + _TOL))
    e_off = np.where(elig, e_off, 0.0)
    return c, d, local, proc, elig, orders, e_loc, e_off


def ubh_arrays_flag(sizes, deadlines, gains, *, c_cyc, f_sensor_hz, kappa, f_c, bw_hz, p_max_w, noise_w,
                    rate_req_bps, budget_j, time_limit=DEFAULT_TIME_LIMIT_S) -> tuple[int, bool]:
    """UB-H of one episode as (value, optimal). sizes, deadlines: (H, N); gains: (H, N, K) or (N, K).
    Time limit and dual-bound rule as in ub0_arrays_flag (spec 16.2)."""
    _, d, local, proc, elig, orders, e_loc, e_off = _ubh_prepare(
        sizes, deadlines, gains, c_cyc=c_cyc, f_sensor_hz=f_sensor_hz, kappa=kappa, f_c=f_c, bw_hz=bw_hz,
        p_max_w=p_max_w, noise_w=noise_w, rate_req_bps=rate_req_bps,
    )
    h, n, k = elig.shape
    ny = h * n

    def yi(t, i):
        return t * n + i

    def xi(t, i, u):
        return ny + (t * n + i) * k + u

    nv = ny + h * n * k
    cost = -np.ones(nv)
    ub = np.concatenate([local.ravel(), elig.astype(float).ravel()])
    rows, hi = [], []
    for t in range(h):
        for i in range(n):  # one place per task
            r = np.zeros(nv)
            r[yi(t, i)] = 1.0
            r[xi(t, i, 0):xi(t, i, 0) + k] = 1.0
            rows.append(r)
            hi.append(1.0)
        big_m = float(proc[t].sum())
        for u in range(k):  # EDF feasibility within the slot, common release 0
            for pos, j in enumerate(orders[t]):
                r = np.zeros(nv)
                for i in orders[t][:pos + 1]:
                    r[xi(t, i, u)] += proc[t, i]
                r[xi(t, j, u)] += big_m
                rows.append(r)
                hi.append(float(d[t, j]) + big_m)
    for i in range(n):  # per-sensor energy budget over the cycle
        r = np.zeros(nv)
        for t in range(h):
            r[yi(t, i)] = e_loc[t, i] * _E_SCALE
            for u in range(k):
                r[xi(t, i, u)] = e_off[t, i, u] * _E_SCALE
        rows.append(r)
        hi.append(float(budget_j) * _E_SCALE)
    return _solve(cost, LinearConstraint(np.array(rows), -np.inf, np.array(hi)), np.ones(nv),
                  Bounds(np.zeros(nv), ub), time_limit=time_limit, offset=0.0, trivial=h * n, what="UB-H")


def ubh_arrays(sizes, deadlines, gains, *, c_cyc, f_sensor_hz, kappa, f_c, bw_hz, p_max_w, noise_w, rate_req_bps,
               budget_j, time_limit=DEFAULT_TIME_LIMIT_S) -> int:
    """UB-H of one episode (number of tasks); see ubh_arrays_flag."""
    return ubh_arrays_flag(sizes, deadlines, gains, c_cyc=c_cyc, f_sensor_hz=f_sensor_hz, kappa=kappa, f_c=f_c,
                           bw_hz=bw_hz, p_max_w=p_max_w, noise_w=noise_w, rate_req_bps=rate_req_bps,
                           budget_j=budget_j, time_limit=time_limit)[0]


def ubh_bruteforce(sizes, deadlines, gains, *, c_cyc, f_sensor_hz, kappa, f_c, bw_hz, p_max_w, noise_w,
                   rate_req_bps, budget_j) -> int:
    """Reference: enumerate (K+2)^(N H) choices (0 skip, 1 local, 2+u UAV u) per task. For tests only."""
    _, d, local, proc, elig, orders, e_loc, e_off = _ubh_prepare(
        sizes, deadlines, gains, c_cyc=c_cyc, f_sensor_hz=f_sensor_hz, kappa=kappa, f_c=f_c, bw_hz=bw_hz,
        p_max_w=p_max_w, noise_w=noise_w, rate_req_bps=rate_req_bps,
    )
    h, n, k = elig.shape
    best = 0
    for ch in itertools.product(range(k + 2), repeat=h * n):
        a = np.array(ch).reshape(h, n)
        ok = True
        spent = np.zeros(n)
        for t in range(h):
            for i in range(n):
                v = a[t, i]
                if v == 1:
                    ok = ok and local[t, i] > 0
                    spent[i] += e_loc[t, i]
                elif v >= 2:
                    ok = ok and bool(elig[t, i, v - 2])
                    spent[i] += e_off[t, i, v - 2]
            for u in range(k):
                acc = 0.0
                for i in orders[t]:
                    if a[t, i] == u + 2:
                        acc += proc[t, i]
                        if acc > d[t, i]:
                            ok = False
            if not ok:
                break
        if ok and bool(np.all(spent <= budget_j + _TOL)):
            best = max(best, int((a > 0).sum()))
    return best


def ubh_episode(cfg, slots, *, budget_j) -> int:
    """UB-H of one episode. slots: list of per-slot (sizes (N,), deadlines (N,), gains (N, K)) recorded before acting."""
    return ubh_episode_flag(cfg, slots, budget_j=budget_j)[0]


def ubh_episode_flag(cfg, slots, *, budget_j, time_limit=DEFAULT_TIME_LIMIT_S) -> tuple[int, bool]:
    """(UB-H, optimal) of one episode; same input as ubh_episode."""
    if cfg.uav_compute_hz is None:
        raise ValueError("UB-H needs uav_compute_hz (env-v3.1)")
    sizes = np.stack([np.asarray(s[0], dtype=float) for s in slots])
    dl = np.stack([np.asarray(s[1], dtype=float) for s in slots])
    gains = np.stack([np.asarray(s[2], dtype=float) for s in slots])
    return ubh_arrays_flag(
        sizes, dl, gains, c_cyc=cfg.c_cyc, f_sensor_hz=cfg.f_sensor_hz, kappa=cfg.kappa, f_c=cfg.uav_compute_hz,
        bw_hz=cfg.subcarrier_bw_hz, p_max_w=cfg.p_max_w, noise_w=cfg.noise_w, rate_req_bps=cfg.rate_req_bps,
        budget_j=budget_j, time_limit=time_limit,
    )


def cheapest_success_energy(cfg, sizes, deadlines, gains) -> np.ndarray:
    """Design 12.2: per task of one slot, the smallest energy with which it could succeed (J), nan if no option.

    min(eL if T^l <= D, eO over UAVs eligible under UB-0), with eL and eO as in UB-H (design 11.3). Used for
    active_slot_ratio: a sensor is "active" in a slot if its remaining energy is >= this value.
    """
    _, _, local, _, elig, _, e_loc, e_off = _ubh_prepare(
        np.asarray(sizes, float)[None, :], np.asarray(deadlines, float)[None, :], np.asarray(gains, float)[None],
        c_cyc=cfg.c_cyc, f_sensor_hz=cfg.f_sensor_hz, kappa=cfg.kappa, f_c=cfg.uav_compute_hz,
        bw_hz=cfg.subcarrier_bw_hz, p_max_w=cfg.p_max_w, noise_w=cfg.noise_w, rate_req_bps=cfg.rate_req_bps,
    )
    cand = np.where(elig[0], e_off[0], np.inf)
    cand = np.concatenate([np.where(local[0] > 0, e_loc[0], np.inf)[:, None], cand], axis=1)
    best = cand.min(axis=1)
    return np.where(np.isfinite(best), best, np.nan)


# ----------------------------------------------------------------------------------------- UB-H-prio (design 14.2)
def _prio_prepare(sizes, deadlines, gains, *, c_cyc, f_sensor_hz, kappa, f_c, bw_hz, p_max_w, noise_w, rate_req_bps):
    """UB-H quantities with the UAV CPU rate per (slot, UAV): proc (H, N, K), elig (H, N, K), eL (H, N), eO (H, N, K).

    Same definitions as _ubh_prepare (design 11.3) with p_{t,n,k} = c_cyc C / f_c[t, k]; f_c scalar or (H, K)."""
    c = np.asarray(sizes, dtype=float)
    d = np.asarray(deadlines, dtype=float)
    h, n = c.shape
    g = np.asarray(gains, dtype=float)
    if g.ndim == 2:
        g = np.broadcast_to(g, (h, *g.shape))
    k = g.shape[2]
    fc = np.broadcast_to(np.asarray(f_c, dtype=float), (h, k)) if np.ndim(f_c) else np.full((h, k), float(f_c))
    local = (c * c_cyc / f_sensor_hz <= d).astype(float)
    rmax = bw_hz * np.log2(1.0 + g * p_max_w / noise_w)
    proc = c[:, :, None] * c_cyc / fc[:, None, :]
    elig = (rmax >= rate_req_bps) & (c[:, :, None] / rmax + proc <= d[:, :, None])
    slack = d[:, :, None] - proc
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        r_req = np.maximum(rate_req_bps, c[:, :, None] / slack)
        p_min = (np.exp2(r_req / bw_hz) - 1.0) * noise_w / g
        e_off = p_min * c[:, :, None] / r_req
    elig = elig & (slack > 0) & (p_min <= p_max_w * (1.0 + _TOL))
    e_off = np.where(elig, e_off, 0.0)
    e_loc = kappa * f_sensor_hz**2 * c_cyc * c
    orders = [sorted(range(n), key=lambda i, t=t: (d[t, i], i)) for t in range(h)]
    return d, local, proc, elig, orders, e_loc, e_off


def ubh_prio_arrays_flag(sizes, deadlines, gains, classes, weights, *, c_cyc, f_sensor_hz, kappa, f_c, bw_hz,
                         p_max_w, noise_w, rate_req_bps, budget_j,
                         time_limit=DEFAULT_TIME_LIMIT_S) -> tuple[float, bool]:
    """UB-H-prio of one episode as (weighted optimum, optimal). UB-H (design 11.3) with objective
    sum w_{class} (y + sum_k x). Valid for the EDF and the class-first UAV scheduler and for any directive: the EDF
    cumulative test is necessary for every single-CPU schedule with releases >= 0 (design 14.2). On a time limit the
    dual bound is returned (a valid upper bound), flagged optimal=False."""
    d, local, proc, elig, orders, e_loc, e_off = _prio_prepare(
        sizes, deadlines, gains, c_cyc=c_cyc, f_sensor_hz=f_sensor_hz, kappa=kappa, f_c=f_c, bw_hz=bw_hz,
        p_max_w=p_max_w, noise_w=noise_w, rate_req_bps=rate_req_bps,
    )
    h, n, k = elig.shape
    w = np.asarray(weights, dtype=float)[np.asarray(classes, dtype=int)]  # (H, N)
    ny = h * n

    def xi(t, i, u):
        return ny + (t * n + i) * k + u

    nv = ny + h * n * k
    cost = -np.concatenate([w.ravel(), np.repeat(w.ravel(), k)])
    ub_ = np.concatenate([local.ravel(), elig.astype(float).ravel()])
    rows, hi = [], []
    for t in range(h):
        for i in range(n):
            r = np.zeros(nv)
            r[t * n + i] = 1.0
            r[xi(t, i, 0):xi(t, i, 0) + k] = 1.0
            rows.append(r)
            hi.append(1.0)
        for u in range(k):
            big_m = float(proc[t, :, u].sum())
            for pos, j in enumerate(orders[t]):
                r = np.zeros(nv)
                for i in orders[t][:pos + 1]:
                    r[xi(t, i, u)] += proc[t, i, u]
                r[xi(t, j, u)] += big_m
                rows.append(r)
                hi.append(float(d[t, j]) + big_m)
    for i in range(n):
        r = np.zeros(nv)
        for t in range(h):
            r[t * n + i] = e_loc[t, i] * _E_SCALE
            for u in range(k):
                r[xi(t, i, u)] = e_off[t, i, u] * _E_SCALE
        rows.append(r)
        hi.append(float(budget_j) * _E_SCALE)
    res = milp(cost, constraints=LinearConstraint(np.array(rows), -np.inf, np.array(hi)), integrality=np.ones(nv),
               bounds=Bounds(np.zeros(nv), ub_), options={"time_limit": float(time_limit)})
    if res.success:
        return float(-res.fun), True
    if getattr(res, "status", None) == 1:
        db = getattr(res, "mip_dual_bound", None)
        return (float(-db) if db is not None and np.isfinite(db) else float(w.sum())), False
    raise RuntimeError(f"UB-H-prio MILP failed: {res.message}")


def ubh_prio_arrays(sizes, deadlines, gains, classes, weights, **kw) -> float:
    """UB-H-prio weighted optimum of one episode; see ubh_prio_arrays_flag."""
    return ubh_prio_arrays_flag(sizes, deadlines, gains, classes, weights, **kw)[0]


def ubh_prio_bruteforce(sizes, deadlines, gains, classes, weights, *, c_cyc, f_sensor_hz, kappa, f_c, bw_hz,
                        p_max_w, noise_w, rate_req_bps, budget_j) -> float:
    """Reference: enumerate (K+2)^(N H) choices per task (0 skip, 1 local, 2+u UAV u). For tests only."""
    d, local, proc, elig, orders, e_loc, e_off = _prio_prepare(
        sizes, deadlines, gains, c_cyc=c_cyc, f_sensor_hz=f_sensor_hz, kappa=kappa, f_c=f_c, bw_hz=bw_hz,
        p_max_w=p_max_w, noise_w=noise_w, rate_req_bps=rate_req_bps,
    )
    h, n, k = elig.shape
    w = np.asarray(weights, dtype=float)[np.asarray(classes, dtype=int)]
    best = 0.0
    for ch in itertools.product(range(k + 2), repeat=h * n):
        a = np.array(ch).reshape(h, n)
        ok, spent = True, np.zeros(n)
        for t in range(h):
            for i in range(n):
                v = a[t, i]
                if v == 1:
                    ok = ok and local[t, i] > 0
                    spent[i] += e_loc[t, i]
                elif v >= 2:
                    ok = ok and bool(elig[t, i, v - 2])
                    spent[i] += e_off[t, i, v - 2]
            for u in range(k):
                acc = 0.0
                for i in orders[t]:
                    if a[t, i] == u + 2:
                        acc += proc[t, i, u]
                        if acc > d[t, i]:
                            ok = False
            if not ok:
                break
        if ok and bool(np.all(spent <= budget_j + _TOL)):
            best = max(best, float(w[a > 0].sum()))
    return best


def ubh_prio_episode_flag(cfg, slots, *, budget_j, time_limit=DEFAULT_TIME_LIMIT_S) -> tuple[float, bool]:
    """(UB-H-prio, optimal) of one env-v3.3 episode. slots: per slot (sizes, deadlines, gains, classes, f_c_now (K,))
    recorded before acting."""
    st = [np.stack([np.asarray(s[j], dtype=float) for s in slots]) for j in range(5)]
    return ubh_prio_arrays_flag(
        st[0], st[1], st[2], st[3].astype(int), cfg.class_weights, c_cyc=cfg.c_cyc, f_sensor_hz=cfg.f_sensor_hz,
        kappa=cfg.kappa, f_c=st[4], bw_hz=cfg.subcarrier_bw_hz, p_max_w=cfg.p_max_w, noise_w=cfg.noise_w,
        rate_req_bps=cfg.rate_req_bps, budget_j=budget_j, time_limit=time_limit,
    )


def ubh_prio_episode(cfg, slots, *, budget_j) -> float:
    """UB-H-prio weighted optimum of one env-v3.3 episode; see ubh_prio_episode_flag."""
    return ubh_prio_episode_flag(cfg, slots, budget_j=budget_j)[0]
