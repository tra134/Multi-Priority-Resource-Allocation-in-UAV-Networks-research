"""Non-learning SANITY baselines (not the paper's learned methods; see docs/lin2025_spec.md).

`LocalComputing` is the paper's Local_Computing baseline. The others only bound what
a trivial controller achieves. None of them reads ood flags or scenario labels.
"""

from __future__ import annotations

import numpy as np

from uavmec.env.channel import channel_gain
from uavmec.env.energy import local_energy_required
from uavmec.env.types import SensorAction
from uavmec.env.uav_compute import edf_schedule


def _n_uavs(env) -> int:
    return len(env.uav_pos)


def _n_sub(env) -> int:
    cfg = env.cfg
    for name in ("n_subcarriers", "M", "subcarriers", "m_subcarriers"):
        if hasattr(cfg, name):
            return int(getattr(cfg, name))
    raise AttributeError("cannot find the number of subcarriers in env.cfg")


def _cfg(env, *names):
    for n in names:
        if hasattr(env.cfg, n):
            return float(getattr(env.cfg, n))
    raise AttributeError(f"env.cfg has none of {names}")


class Policy:
    name = "Policy"

    def act(self, env, obs, rng: np.random.Generator) -> list[SensorAction]:
        raise NotImplementedError


class LocalComputing(Policy):
    """The paper's Local_Computing baseline: every task is computed on the sensor."""

    name = "LocalComputing"

    def act(self, env, obs, rng):
        return [SensorAction(0, 0, 0.0, 0.0) for _ in range(len(obs))]


class RandomPolicy(Policy):
    """Uniform random target, subcarrier, power and bandwidth fraction (sanity baseline).

    In FOS mode targets are drawn from 1..K only. `fos=None` reads env.mode at act time.
    """

    name = "RandomPolicy"

    def __init__(self, fos: bool | None = None):
        self.fos = fos

    def act(self, env, obs, rng):
        fos = self.fos if self.fos is not None else getattr(env, "mode", "POS") == "FOS"
        k, m = _n_uavs(env), _n_sub(env)
        lo = 1 if fos else 0
        return [
            SensorAction(
                int(rng.integers(lo, k + 1)),
                int(rng.integers(0, m)),
                float(rng.uniform()),
                float(rng.uniform()),
            )
            for _ in range(len(obs))
        ]


def _nearest_uav(env) -> np.ndarray:
    d = np.linalg.norm(np.asarray(env.sensor_pos)[:, None, :] - np.asarray(env.uav_pos)[None, :, :], axis=2)
    return np.argmin(d, axis=1)


def _offload_all(env, nearest, mask) -> dict[int, SensorAction]:
    """Offload sensors in `mask` to their nearest UAV, round-robin subcarriers per UAV."""
    m = _n_sub(env)
    counters: dict[int, int] = {}
    out = {}
    for n in range(len(nearest)):
        if not mask[n]:
            continue
        k = int(nearest[n])
        c = counters.get(k, 0)
        counters[k] = c + 1
        out[n] = SensorAction(k + 1, c % m, 1.0, 1.0)
    return out


class NearestUAVFullPower(Policy):
    """Offload everything to the nearest UAV, full power and bandwidth (sanity baseline)."""

    name = "NearestUAVFullPower"

    def act(self, env, obs, rng):
        nearest = _nearest_uav(env)
        acts = _offload_all(env, nearest, [True] * len(nearest))
        return [acts[n] for n in range(len(nearest))]


class GreedyLocalOrOffload(Policy):
    """Compute locally if T^l <= D_n, otherwise offload to the nearest UAV at full power.

    Sanity baseline. Uses env.cfg c_cyc and F_n (A-4: T^l = C_n * c_cyc / F_n).
    """

    name = "GreedyLocalOrOffload"

    def act(self, env, obs, rng):
        c_cyc = _cfg(env, "c_cyc", "cycles_per_bit")
        f_n = _cfg(env, "f_sensor_hz", "sensor_cpu_hz", "F_n", "f_n", "sensor_cpu")
        t_local = np.asarray(env.task_sizes) * c_cyc / f_n
        local = t_local <= np.asarray(env.task_deadlines)
        if getattr(env, "mode", "POS") == "FOS":
            local = np.zeros_like(local)  # FOS forbids local computing
        nearest = _nearest_uav(env)
        off = _offload_all(env, nearest, ~local)
        return [SensorAction(0, 0, 0.0, 0.0) if local[n] else off[n] for n in range(len(nearest))]


def _local_ok(env) -> np.ndarray:
    c_cyc = _cfg(env, "c_cyc", "cycles_per_bit")
    f_n = _cfg(env, "f_sensor_hz", "sensor_cpu_hz", "F_n", "f_n", "sensor_cpu")
    return np.asarray(env.task_sizes) * c_cyc / f_n <= np.asarray(env.task_deadlines)


class LoadAwareGreedy(Policy):
    """env-v3.1 (docs/lin2025_spec.md 15.3), decentralised: local if T^l <= D_n, else the UAV with the lowest
    arrivals_k / N + missed_k + d_nk / d_diag (A-49 features of the previous slot; missed_k is the A-49 fraction
    missed / max(1, arrivals); ties to the lower k). Subcarrier = own index mod M, full power and bandwidth.
    Uses only the own task, the own distances and the A-49 load features. Needs uav_compute_hz."""

    name = "LoadAwareGreedy"

    def act(self, env, obs, rng):
        if env.cfg.uav_compute_hz is None:
            raise ValueError("LoadAwareGreedy needs env-v3.1 (uav_compute_hz)")
        n_s, m = len(obs), _n_sub(env)
        arr = np.asarray(env.prev_uav_arrivals, dtype=float)  # A-49
        miss = np.asarray(env.prev_uav_missed, dtype=float) / np.maximum(1.0, arr)  # A-49
        d = np.linalg.norm(np.asarray(env.sensor_pos)[:, None, :] - np.asarray(env.uav_pos)[None, :, :], axis=2)
        d_diag = env.cfg.area_m * np.sqrt(2.0)
        local = _local_ok(env)
        acts = []
        for n in range(n_s):
            if local[n]:
                acts.append(SensorAction(0, 0, 0.0, 0.0))
            else:
                k = int(np.argmin(arr / n_s + miss + d[n] / d_diag))  # argmin: lower k on ties
                acts.append(SensorAction(k + 1, n % m, 1.0, 1.0))
        return acts


def _informed_plan(env, n_s: int) -> tuple[list[SensorAction], np.ndarray]:
    """The InformedEDFGreedy plan and the mask of tasks it could not serve (locally infeasible, not accepted)."""
    cfg = env.cfg
    k_n, m = _n_uavs(env), _n_sub(env)
    c, d = np.asarray(env.task_sizes, float), np.asarray(env.task_deadlines, float)
    g = np.asarray(env.channel_gain, float)
    rmax = cfg.subcarrier_bw_hz * np.log2(1.0 + g * cfg.p_max_w / cfg.noise_w)
    proc = c * cfg.c_cyc / cfg.uav_compute_hz
    local = _local_ok(env)
    accepted: list[list[int]] = [[] for _ in range(k_n)]
    arrival = c[:, None] / rmax
    sub_use = np.zeros((k_n, m), dtype=int)
    acts = [SensorAction(0, 0, 0.0, 0.0) for _ in range(n_s)]
    unserved = np.zeros(n_s, dtype=bool)
    for n in sorted((i for i in range(n_s) if not local[i]), key=lambda i: (d[i], i)):
        best = None  # (completion, k)
        for k in range(k_n):
            if rmax[n, k] < cfg.rate_req_bps:
                continue
            ids = accepted[k] + [n]
            comp, served = edf_schedule(arrival[ids, k], proc[ids], d[ids])
            if served.all() and (best is None or comp[-1] < best[0]):
                best = (float(comp[-1]), k)
        if best is None:
            unserved[n] = True
            continue
        k = best[1]
        sub = int(np.argmin(sub_use[k]))  # least used, lower m on ties
        sub_use[k, sub] += 1
        accepted[k].append(n)
        acts[n] = SensorAction(k + 1, sub, 1.0, 1.0)
    return acts, unserved


class InformedEDFGreedy(Policy):
    """env-v3.1 (docs/lin2025_spec.md 15.3), INFORMED centralised reference: reads the global state.

    Locally feasible tasks stay local. The others, in EDF order (D_n, n), are tentatively added to each UAV with
    arrival t_nk = C_n / Rmax_nk (full power and carrier, interference ignored) and the A-47 schedule of that UAV
    is simulated; the task goes to the UAV where it and all accepted tasks finish on time, with the earlier
    completion; otherwise it stays local (and fails). Subcarrier = the least used on that UAV so far."""

    name = "InformedEDFGreedy"

    def act(self, env, obs, rng):
        if env.cfg.uav_compute_hz is None:
            raise ValueError("InformedEDFGreedy needs env-v3.1 (uav_compute_hz)")
        return _informed_plan(env, len(obs))[0]


def _e4_setup(env, name: str):
    """E-4 common quantities (design 11.4): rmax (N, K) alone-rate at full power, proc, eL, local-ok, skip, remaining."""
    cfg = env.cfg
    if cfg.uav_compute_hz is None or cfg.sensor_energy_budget_j is None:
        raise ValueError(f"{name} needs env-v3.2e (uav_compute_hz and sensor_energy_budget_j)")
    c = np.asarray(env.task_sizes, float)
    skip = [SensorAction(int(k) + 1, 0, 0.0, 0.0) for k in _nearest_uav(env)]  # power 0 -> 0 energy, failure
    e_loc = np.asarray(local_energy_required(c, cfg.c_cyc, cfg.kappa, cfg.f_sensor_hz), float)
    return c, np.asarray(env.task_deadlines, float), np.asarray(env.channel_gain, float), e_loc, skip, np.asarray(
        env.battery, float)


def _alone_rate(env, g, p):
    """Interference-free rate B_m log2(1 + g p / sigma^2) on the whole carrier (design 11.3)."""
    cfg = env.cfg
    return cfg.subcarrier_bw_hz * np.log2(1.0 + np.asarray(g, float) * p / cfg.noise_w)


class MyopicGreedy(Policy):
    """E-4 (design 11.4), informed: maximise this slot, ignore the future.

    Starts from the InformedEDFGreedy plan (full power). A planned local task whose eL exceeds the remaining energy
    E_n is offloaded instead if some UAV can take it (the simulated A-47 schedule, with all tasks the plan already
    sends there plus this one, stays on time; Rmax >= R_0) at an affordable full-power cost p_max C / Rmax <= E_n;
    otherwise it is skipped (power 0). A planned offload whose full-power cost exceeds E_n goes local if T^l <= D and
    eL <= E_n, else it is skipped. Tasks the plan leaves unserved are skipped.
    Readings: (a) a planned-local task that switches to offload is checked against the plan's offloaded tasks plus
    the earlier switched ones (sensor order); it keeps the full-power arrival C / Rmax, and takes the least used
    subcarrier of that UAV counting the plan's subcarriers; (b) a planned offload that goes local or is skipped is
    NOT removed from the schedule used for later checks (its slot is left unused, a conservative choice);
    (c) "unserved" = not locally feasible and not accepted by the plan."""

    name = "MyopicGreedy"

    def act(self, env, obs, rng):
        cfg = env.cfg
        c, d, g, e_loc, skip, e_rem = _e4_setup(env, self.name)
        n_s, k_n, m = len(obs), _n_uavs(env), _n_sub(env)
        plan, unserved = _informed_plan(env, n_s)
        t_loc_ok = _local_ok(env)
        rmax = _alone_rate(env, g, cfg.p_max_w)
        e_off = cfg.p_max_w * c[:, None] / rmax  # full-power energy p_max C / Rmax (N, K)
        proc = c * cfg.c_cyc / cfg.uav_compute_hz
        arrival = c[:, None] / rmax
        members: list[list[int]] = [[n for n in range(n_s) if plan[n].target == k + 1] for k in range(k_n)]
        sub_use = np.zeros((k_n, m), dtype=int)
        for n in range(n_s):
            if plan[n].target > 0:
                sub_use[plan[n].target - 1, plan[n].subcarrier] += 1
        out = list(plan)
        for n in range(n_s):
            a = plan[n]
            if unserved[n]:
                out[n] = skip[n]
            elif a.target == 0:  # planned local (T^l <= D)
                if e_loc[n] <= e_rem[n]:
                    continue
                best = None  # (completion, k)
                for k in range(k_n):
                    if rmax[n, k] < cfg.rate_req_bps or e_off[n, k] > e_rem[n]:
                        continue
                    ids = members[k] + [n]
                    comp, served = edf_schedule(arrival[ids, k], proc[ids], d[ids])
                    if served.all() and (best is None or comp[-1] < best[0]):
                        best = (float(comp[-1]), k)
                if best is None:
                    out[n] = skip[n]
                else:
                    k = best[1]
                    sub = int(np.argmin(sub_use[k]))
                    sub_use[k, sub] += 1
                    members[k].append(n)
                    out[n] = SensorAction(k + 1, sub, 1.0, 1.0)
            else:  # planned offload
                k = a.target - 1
                if e_off[n, k] <= e_rem[n]:
                    continue
                out[n] = SensorAction(0, 0, 0.0, 0.0) if (t_loc_ok[n] and e_loc[n] <= e_rem[n]) else skip[n]
        return out


class BudgetPaced(Policy):
    """E-4 (design 11.4), informed: spend the budget evenly over the cycle (margin 2 and pacing factor 2 fixed).

    All tasks, locally feasible ones too, in EDF order (D_n, n), are tried on the UAVs first with power
    p = min(p_max, 2 p_min), p_min from R_req = max(R_0, C / (D - p_n)) (not offloadable if D - p_n <= 0 or
    p_min > p_max). Arrival = C / Rmax(p) (interference-free), energy p C / Rmax(p) must be <= E_n. The UAV is the one
    where the simulated A-47 schedule with all accepted tasks stays on time, earliest completion; subcarrier = the
    least used on it. A task not accepted goes local iff T^l <= D and eL <= 2 E_n / (H - t) (t = 0-based slot index,
    the design's (H - t + 1) with 1-based t), else it is skipped (power 0).
    Reading: power_frac = p / p_max exactly, so the sensor transmits at p (no rounding)."""

    name = "BudgetPaced"
    gate_offload = False  # design 12.1: OpportunisticPaced also gates offloads by the pacing allowance

    def __init__(self, margin: float = 2.0, pacing: float = 2.0):
        """Design 12.1: power margin m and pacing factor k; defaults (2, 2) are the design 11.4 heuristic."""
        if not (margin >= 1.0 and pacing > 0.0):
            raise ValueError("margin must be >= 1 and pacing > 0")
        self.margin, self.pacing = float(margin), float(pacing)
        if (self.margin, self.pacing) != (2.0, 2.0) or self.gate_offload:
            self.name = f"{type(self).name}(m={self.margin:g},k={self.pacing:g})"

    def act(self, env, obs, rng):
        cfg = env.cfg
        c, d, g, e_loc, skip, e_rem = _e4_setup(env, self.name)
        n_s, k_n, m = len(obs), _n_uavs(env), _n_sub(env)
        proc = c * cfg.c_cyc / cfg.uav_compute_hz
        t_loc_ok = _local_ok(env)
        left = max(1, cfg.n_slots - env.t)  # H - t, t 0-based
        sub_use = np.zeros((k_n, m), dtype=int)
        accepted: list[list[int]] = [[] for _ in range(k_n)]
        arr_of: dict[int, float] = {}
        out = list(skip)
        for n in sorted(range(n_s), key=lambda i: (d[i], i)):
            best = None  # (completion, k, power, arrival)
            if d[n] - proc[n] > 0:
                r_req = max(cfg.rate_req_bps, c[n] / (d[n] - proc[n]))
                for k in range(k_n):
                    p_min = (2.0 ** (r_req / cfg.subcarrier_bw_hz) - 1.0) * cfg.noise_w / g[n, k]
                    if p_min > cfg.p_max_w:
                        continue
                    p = min(cfg.p_max_w, self.margin * p_min)
                    rate = float(_alone_rate(env, g[n, k], p))
                    arr = c[n] / rate
                    if p * arr > e_rem[n] or (self.gate_offload and p * arr > self.pacing * e_rem[n] / left):
                        continue
                    ids = accepted[k] + [n]
                    arrs = np.array([arr_of[i] for i in accepted[k]] + [arr])
                    comp, served = edf_schedule(arrs, proc[ids], d[ids])
                    if served.all() and (best is None or comp[-1] < best[0]):
                        best = (float(comp[-1]), k, p, arr)
            if best is not None:
                _, k, p, arr = best
                sub = int(np.argmin(sub_use[k]))
                sub_use[k, sub] += 1
                accepted[k].append(n)
                arr_of[n] = arr
                out[n] = SensorAction(k + 1, sub, p / cfg.p_max_w, 1.0)
            elif t_loc_ok[n] and e_loc[n] <= self.pacing * e_rem[n] / left:
                out[n] = SensorAction(0, 0, 0.0, 0.0)
        return out


class OpportunisticPaced(BudgetPaced):
    """Design 12.1: BudgetPaced(m, k) whose offloads must also cost (p C / Rmax(p), interference-free) at most
    k E_n / (H - t); otherwise the task is skipped this slot and the energy is kept for later slots."""

    name = "OpportunisticPaced"
    gate_offload = True


# ---------------------------------------------------------------------------------------------------------------
# Decentralised policies (docs/lin2025_spec.md Section 16.3). Information boundary: sensor n reads ONLY its own row
# of env.sensor_pos, env.task_sizes[n], env.task_deadlines[n], env.battery[n], env.t, env.uav_pos,
# env.prev_uav_arrivals / env.prev_uav_missed (only if cfg.uav_load_obs), and cfg constants. The own channel gain is
# recomputed from positions with the A-1/A-44 law (env.channel_gain is NOT read). The S-3 sensitivity variants
# (env.s3) change the gain and are not supported here (a decentralised sensor would have to know the variant).
# ---------------------------------------------------------------------------------------------------------------

def _own_gain(env, n: int) -> np.ndarray:
    """(K,) power gains of sensor n from its own position and the UAV positions (A-1, A-44)."""
    cfg = env.cfg
    return channel_gain(np.asarray(env.sensor_pos)[n:n + 1], np.asarray(env.uav_pos), cfg.uav_height_m, cfg.beta0,
                        cfg.extra_link_loss_db)[0]


def _dec_target(env, n: int) -> int:
    """UAV k* = argmin_k [d_nk / d_diag + (arrivals_k / N + missed_k if cfg.uav_load_obs)], ties to the lower k.
    d_nk is the horizontal distance between the own position and UAV k (as LoadAwareGreedy)."""
    cfg = env.cfg
    d = np.linalg.norm(np.asarray(env.sensor_pos)[n][None, :] - np.asarray(env.uav_pos), axis=1)
    score = d / (cfg.area_m * np.sqrt(2.0))
    if cfg.uav_load_obs:  # A-49: previous-slot arrivals_k / N and the miss fraction missed_k / max(1, arrivals_k)
        arr = np.asarray(env.prev_uav_arrivals, dtype=float)
        score = score + arr / cfg.n_sensors + np.asarray(env.prev_uav_missed, dtype=float) / np.maximum(1.0, arr)
    return int(np.argmin(score))


class DecGreedy(Policy):
    """Spec 16.3, decentralised, all regimes: local if T^l <= D; otherwise offload to
    k* = argmin_k [d_nk / d_diag + (arrivals_k / N + missed_k when the A-49 features exist)] (ties to the lower k),
    subcarrier n mod M, full power and bandwidth. Readings: missed_k is the A-49 miss fraction (as LoadAwareGreedy);
    d_nk is the horizontal sensor-UAV distance; d_diag = area diagonal. No energy or UAV-compute knowledge, so it
    works in v1.2 (uav_compute_hz None) and v3.x alike."""

    name = "DecGreedy"

    def act(self, env, obs, rng):
        cfg, m = env.cfg, _n_sub(env)
        acts = []
        for n in range(len(obs)):
            if float(env.task_sizes[n]) * cfg.c_cyc / cfg.f_sensor_hz <= float(env.task_deadlines[n]):
                acts.append(SensorAction(0, 0, 0.0, 0.0))
            else:
                k = _dec_target(env, n)
                acts.append(SensorAction(k + 1, n % m, 1.0, 1.0))
        return acts


class DecOpportunisticPaced(Policy):
    """Spec 16.3, decentralised version of OpportunisticPaced(m, k), regime R-C (needs uav_compute_hz and
    sensor_energy_budget_j). Sensor n, with allowance a = k E_n / (H - t) (t 0-based, H - t >= 1):
      k* as in DecGreedy; proc p_n = C c_cyc / uav_compute_hz; if D - p_n > 0: R_req = max(R_0, C / (D - p_n)),
      p_min = (2^(R_req / B_m) - 1) sigma^2 / g_nk* (own gain, recomputed). If p_min <= p_max: p = min(p_max, m p_min),
      energy e = p C / Rmax(p) with Rmax(p) = B_m log2(1 + g p / sigma^2) (interference-free). Offload to k* at
      power_frac p / p_max iff e <= a (and e <= E_n, as the centralised variant: a can exceed E_n in the last
      slot) - subcarrier n mod M, full bandwidth. Else local iff T^l <= D and eL <= a. Else skip (power 0, the
      task fails and no energy is spent). No other UAV is tried when k* cannot take the task (no fallback).
    Constants (m = 1.5, k = 2) are those fixed by F-18; not tuned."""

    name = "DecOpportunisticPaced"

    def __init__(self, margin: float = 1.5, pacing: float = 2.0):
        if not (margin >= 1.0 and pacing > 0.0):
            raise ValueError("margin must be >= 1 and pacing > 0")
        self.margin, self.pacing = float(margin), float(pacing)
        self.name = f"DecOpportunisticPaced(m={self.margin:g},k={self.pacing:g})"

    def _factor(self, env, n: int) -> float:
        return self.pacing

    def act(self, env, obs, rng):
        cfg, m = env.cfg, _n_sub(env)
        if cfg.uav_compute_hz is None or cfg.sensor_energy_budget_j is None:
            raise ValueError("DecOpportunisticPaced needs env-v3.2e (uav_compute_hz and sensor_energy_budget_j)")
        left = max(1, cfg.n_slots - env.t)  # H - t, t 0-based
        acts = []
        for n in range(len(obs)):
            c, d, e_n = float(env.task_sizes[n]), float(env.task_deadlines[n]), float(env.battery[n])
            allowance = self._factor(env, n) * e_n / left
            g = _own_gain(env, n)
            k = _dec_target(env, n)
            act = SensorAction(k + 1, 0, 0.0, 0.0)  # skip
            proc = c * cfg.c_cyc / cfg.uav_compute_hz
            if d - proc > 0:
                r_req = max(cfg.rate_req_bps, c / (d - proc))
                with np.errstate(over="ignore"):  # P-035: huge R_req -> p_min = inf (not offloadable)
                    p_min = (float(np.exp2(np.float64(r_req) / cfg.subcarrier_bw_hz)) - 1.0) * cfg.noise_w / g[k]
                if p_min <= cfg.p_max_w:
                    p = min(cfg.p_max_w, self.margin * p_min)
                    e_off = p * c / float(_alone_rate(env, g[k], p))
                    if e_off <= e_n and e_off <= allowance:
                        acts.append(SensorAction(k + 1, n % m, p / cfg.p_max_w, 1.0))
                        continue
            e_loc = float(local_energy_required(c, cfg.c_cyc, cfg.kappa, cfg.f_sensor_hz))
            if c * cfg.c_cyc / cfg.f_sensor_hz <= d and e_loc <= allowance:
                act = SensorAction(0, 0, 0.0, 0.0)
            acts.append(act)
        return acts


# ---------------------------------------------------------------------------------------------------------------
# env-v3.3 multi-priority heuristics (docs/extension_design.md 14.7, spec 18.3). Class c in {0 E, 1 I, 2 N} is a task
# attribute in the sensor's own observation. Per-class pacing factor k_c = k / s^c (s >= 1; s = 1: class-agnostic).
# ---------------------------------------------------------------------------------------------------------------

def _class_of(env, n: int) -> int:
    return int(env.task_classes[n]) if getattr(env.cfg, "priority_classes", False) else 2


class DecOpportunisticPacedPrio(DecOpportunisticPaced):
    """Decentralised (information boundary of DecOpportunisticPaced plus the own task class): as
    DecOpportunisticPaced(m, k) with the allowance k / s^c * E_n / (H - t) for an own task of class c."""

    def __init__(self, margin: float = 2.0, pacing: float = 2.0, s: float = 2.0):
        super().__init__(margin, pacing)
        if not s >= 1.0:
            raise ValueError("s must be >= 1")
        self.s = float(s)
        self.name = f"DecOpportunisticPacedPrio(m={self.margin:g},k={self.pacing:g},s={self.s:g})"

    def _factor(self, env, n: int) -> float:
        return self.pacing / self.s ** _class_of(env, n)


class OpportunisticPacedPrio(Policy):
    """Informed centralised (reads the global state, including the current UAV CPU rates env.uav_compute_hz_now):
    OpportunisticPaced(m, k) (design 12.1) with the per-class allowance k / s^c * E_n / (H - t), the processing time
    per UAV p_{n,k} = C c_cyc / f_k(t), and the admission order "edf" (D_n, n) or "class" (c_n, D_n, n). With s = 1,
    order "edf" and nominal CPU rates it reproduces OpportunisticPaced(m, k) exactly."""

    def __init__(self, margin: float = 1.5, pacing: float = 2.0, s: float = 2.0, order: str = "edf"):
        if not (margin >= 1.0 and pacing > 0.0 and s >= 1.0) or order not in ("edf", "class"):
            raise ValueError("need margin >= 1, pacing > 0, s >= 1, order in {edf, class}")
        self.margin, self.pacing, self.s, self.order = float(margin), float(pacing), float(s), order
        self.name = f"OpportunisticPacedPrio(m={self.margin:g},k={self.pacing:g},s={self.s:g},{order})"

    def _proc(self, env) -> np.ndarray:
        cfg = env.cfg
        f = np.asarray(env.uav_compute_hz_now, float) if getattr(cfg, "priority_classes", False) else np.full(
            _n_uavs(env), float(cfg.uav_compute_hz))
        return np.asarray(env.task_sizes, float)[:, None] * cfg.c_cyc / f[None, :]

    def act(self, env, obs, rng):
        cfg = env.cfg
        c, d, g, e_loc, skip, e_rem = _e4_setup(env, self.name)
        n_s, k_n, m = len(obs), _n_uavs(env), _n_sub(env)
        proc = self._proc(env)
        t_loc_ok = _local_ok(env)
        left = max(1, cfg.n_slots - env.t)
        cls = [_class_of(env, n) for n in range(n_s)]
        key = (lambda i: (d[i], i)) if self.order == "edf" else (lambda i: (cls[i], d[i], i))
        sub_use = np.zeros((k_n, m), dtype=int)
        accepted: list[list[int]] = [[] for _ in range(k_n)]
        arr_of: dict[int, float] = {}
        out = list(skip)
        for n in sorted(range(n_s), key=key):
            allowance = self.pacing / self.s ** cls[n] * e_rem[n] / left
            best = None  # (completion, k, power, arrival)
            for k in range(k_n):
                if d[n] - proc[n, k] <= 0:
                    continue
                r_req = max(cfg.rate_req_bps, c[n] / (d[n] - proc[n, k]))
                with np.errstate(over="ignore"):
                    p_min = (float(np.exp2(np.float64(r_req) / cfg.subcarrier_bw_hz)) - 1.0) * cfg.noise_w / g[n, k]
                if p_min > cfg.p_max_w:
                    continue
                p = min(cfg.p_max_w, self.margin * p_min)
                arr = c[n] / float(_alone_rate(env, g[n, k], p))
                if p * arr > e_rem[n] or p * arr > allowance:
                    continue
                ids = accepted[k] + [n]
                arrs = np.array([arr_of[i] for i in accepted[k]] + [arr])
                comp, served = edf_schedule(arrs, proc[ids, k], d[ids])
                if served.all() and (best is None or comp[-1] < best[0]):
                    best = (float(comp[-1]), k, p, arr)
            if best is not None:
                _, k, p, arr = best
                sub = int(np.argmin(sub_use[k]))
                sub_use[k, sub] += 1
                accepted[k].append(n)
                arr_of[n] = arr
                out[n] = SensorAction(k + 1, sub, p / cfg.p_max_w, 1.0)
            elif t_loc_ok[n] and e_loc[n] <= allowance:
                out[n] = SensorAction(0, 0, 0.0, 0.0)
        return out


POLICIES = {
    c.name: c for c in (
        LocalComputing, RandomPolicy, NearestUAVFullPower, GreedyLocalOrOffload, LoadAwareGreedy, InformedEDFGreedy,
        MyopicGreedy, BudgetPaced, OpportunisticPaced, DecGreedy, DecOpportunisticPaced,
    )
}
