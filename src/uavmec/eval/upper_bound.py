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


def ub0_arrays(sizes, deadlines, gains, *, c_cyc, f_sensor_hz, f_c, bw_hz, p_max_w, noise_w, rate_req_bps) -> int:
    """Optimum of the UB-0 MILP for one slot (number of tasks). gains has shape (N, K)."""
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
    res = milp(
        cost,
        constraints=LinearConstraint(np.array(rows), -np.inf, np.array(hi)),
        integrality=np.ones(nv),
        bounds=Bounds(np.zeros(nv), ub),
    )
    if not res.success:
        raise RuntimeError(f"UB-0 MILP failed: {res.message}")
    return round(float(local.sum()) - res.fun)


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
