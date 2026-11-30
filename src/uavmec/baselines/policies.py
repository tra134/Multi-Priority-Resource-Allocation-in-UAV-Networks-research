"""Non-learning SANITY baselines (not the paper's learned methods; see docs/lin2025_spec.md).

`LocalComputing` is the paper's Local_Computing baseline. The others only bound what
a trivial controller achieves. None of them reads ood flags or scenario labels.
"""

from __future__ import annotations

import numpy as np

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


class InformedEDFGreedy(Policy):
    """env-v3.1 (docs/lin2025_spec.md 15.3), INFORMED centralised reference: reads the global state.

    Locally feasible tasks stay local. The others, in EDF order (D_n, n), are tentatively added to each UAV with
    arrival t_nk = C_n / Rmax_nk (full power and carrier, interference ignored) and the A-47 schedule of that UAV
    is simulated; the task goes to the UAV where it and all accepted tasks finish on time, with the earlier
    completion; otherwise it stays local (and fails). Subcarrier = the least used on that UAV so far."""

    name = "InformedEDFGreedy"

    def act(self, env, obs, rng):
        cfg = env.cfg
        if cfg.uav_compute_hz is None:
            raise ValueError("InformedEDFGreedy needs env-v3.1 (uav_compute_hz)")
        n_s, k_n, m = len(obs), _n_uavs(env), _n_sub(env)
        c, d = np.asarray(env.task_sizes, float), np.asarray(env.task_deadlines, float)
        g = np.asarray(env.channel_gain, float)
        rmax = cfg.subcarrier_bw_hz * np.log2(1.0 + g * cfg.p_max_w / cfg.noise_w)
        proc = c * cfg.c_cyc / cfg.uav_compute_hz
        local = _local_ok(env)
        accepted: list[list[int]] = [[] for _ in range(k_n)]
        arrival = c[:, None] / rmax
        sub_use = np.zeros((k_n, m), dtype=int)
        acts = [SensorAction(0, 0, 0.0, 0.0) for _ in range(n_s)]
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
                continue
            k = best[1]
            sub = int(np.argmin(sub_use[k]))  # least used, lower m on ties
            sub_use[k, sub] += 1
            accepted[k].append(n)
            acts[n] = SensorAction(k + 1, sub, 1.0, 1.0)
        return acts


POLICIES = {
    c.name: c for c in (
        LocalComputing, RandomPolicy, NearestUAVFullPower, GreedyLocalOrOffload, LoadAwareGreedy, InformedEDFGreedy,
    )
}
