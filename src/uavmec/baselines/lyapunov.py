"""Lyapunov drift-plus-penalty baseline with a virtual energy-deficit queue (env-v3.3, decentralised).

Classical wireless-scheduling baseline (Neely 2010, "Stochastic Network Optimization with Application to
Communication and Queueing Systems", Morgan & Claypool, 2010; Springer reissue DOI 10.1007/978-3-031-79995-2:
bibliographic data checked, text NOT read). The virtual-queue form and the initial backlog Q(0) = 0 were read in
Neely, arXiv:1412.0791. Not a paper method.

Information boundary = DecOpportunisticPacedPrio (M2): sensor n reads only its own row of env.sensor_pos, its own
task (size, deadline, class), its own battery, env.t, env.uav_pos, the broadcast env.prev_uav_arrivals /
env.prev_uav_missed and cfg constants. The own gain is recomputed from positions (`_own_gain`); env.channel_gain,
other sensors' rows and any OOD label are never read.

Normalisation (no unit left in V). E0 = cfg.sensor_energy_budget_j, H = cfg.n_slots; all energies are divided by E0:
    e~ = e / E0 (dimensionless),  Z~ = Z / E0.
Virtual queue per sensor (per-slot allowance E0 / H):
    Z~(0) = 0,   Z~(t+1) = max(Z~(t) + e(t) / E0 - 1 / H, 0),
where e(t) is the energy ACTUALLY spent in slot t, read as the drop of the own battery between two consecutive calls
(Eq. 10 of the env: spent = battery(t) - battery(t+1)), not the planned energy.
Per slot, among the feasible actions {skip, local, offload} maximise
    score(a) = V * w_c * 1[a is expected to meet the deadline] - Z~(t) * e~(a)
with w_c = cfg.class_weights[c] (3/2/1 for E/I/N) and e~(skip) = 0. Ties go to the lower energy. Feasible means:
local: T^l = C c_cyc / F <= D and eL <= own battery; offload to k* = _dec_target: D - proc > 0, p_min <= p_max,
p = min(p_max, margin * p_min), e_off = p C / Rmax(p) (interference-free, as the Dec policies) <= own battery,
subcarrier n mod M, full bandwidth. Unlike the Dec policies there is no per-slot allowance: the energy pacing comes
only from Z~. `margin` is not a Lyapunov parameter; it is the margin of M2 (2.0), kept so the feasibility arithmetic
is identical to M2.

V = 0: every action with e > 0 scores <= 0 and skip ties at 0 (lowest energy wins), so the policy never spends.
V > 0 small is NOT "never spends": whenever Z~ = 0 (always in slot 0, and again after the queue has drained, about
one skipped slot) every feasible action scores V w_c > 0 and the policy acts; it skips only while Z~ e~ > V w_c.
V -> infinity: every feasible action scores ~ V w_c; the energy term vanishes, so the policy acts whenever any action
is feasible, choosing the cheaper of local and offload (no pacing at all, a greedy cheapest-feasible policy).
Bound: the battery starts at E0 and e <= battery, so with B~ = battery / E0 we have e~ <= B~ and Z~ <= (energy spent
so far) / E0 = 1 - B~ (the queue is the max over suffixes of spent minus allowance, never more than total spent).
Hence Z~ e~ <= (1 - B~) B~ <= 1/4. For two feasible actions of the same task the cheaper one always scores higher
(same V w_c), so only act-versus-skip depends on Z~. For w_c >= 1 and V > 1/4 every feasible action scores
> V - 1/4 > 0 = skip, so the actions equal those of V -> infinity (V = 1/4 exactly ties and skip wins on energy).
Z~(0) = 0 makes slot 0 greedy for every V > 0. The queue only reacts afterwards. This is the standard behaviour of
the textbook algorithm (initial backlog 0); no fix is added here.
"""

from __future__ import annotations

import numpy as np

from uavmec.baselines.policies import Policy, _alone_rate, _class_of, _dec_target, _n_sub, _own_gain
from uavmec.env.energy import local_energy_required
from uavmec.env.types import SensorAction


class LyapunovEnergyQueue(Policy):
    """Decentralised drift-plus-penalty policy with a per-sensor virtual energy-deficit queue (module docstring).

    One instance may be reused across episodes: the state is reset whenever env.t == 0. A call at the same env.t
    is idempotent (no second queue update). One instance serves one env at a time (a different env is accepted only at
    t == 0, i.e. at an episode start; at t > 0 it raises RuntimeError). The policy is called in every slot; a gap in env.t raises RuntimeError.
    """

    name = "LyapunovEnergyQueue"

    def __init__(self, V: float, margin: float = 2.0):
        if not V >= 0.0:
            raise ValueError("V must be >= 0")
        if not margin >= 1.0:
            raise ValueError("margin must be >= 1")
        self.V, self.margin = float(V), float(margin)
        self.name = f"LyapunovEnergyQueue(V={self.V:g},m={self.margin:g})"
        self._z = np.zeros(0)  # Z~ per sensor
        self._prev_batt = np.zeros(0)
        self._last_t = -1
        self._env = None
        self.planned_energy_j = np.zeros(0)  # e(a) of the last decision, J (diagnostic; the queue never reads it)

    @property
    def z(self) -> np.ndarray:
        """Normalised virtual queue Z~ (N,), read-only view of the state at the last call."""
        return self._z

    def _sync(self, env) -> None:
        n_s, t = env.cfg.n_sensors, int(env.t)
        batt = np.asarray(env.battery, dtype=float).copy()
        if t == 0:  # new episode: Z~(0) = 0 (the env may be a different object here)
            self._z = np.zeros(n_s)
            self._env = env
        elif env is not self._env:
            raise RuntimeError("LyapunovEnergyQueue state belongs to another env: use one instance per env")
        elif t == self._last_t:  # second call in the same slot: nothing new was spent
            return
        elif t == self._last_t + 1:
            spent = self._prev_batt - batt  # real energy spent last slot (own battery only)
            self._z = np.maximum(self._z + spent / env.cfg.sensor_energy_budget_j - 1.0 / env.cfg.n_slots, 0.0)
        else:
            raise RuntimeError(f"LyapunovEnergyQueue must be called every slot (last t {self._last_t}, now {t})")
        self._last_t = t
        self._prev_batt = batt

    def act(self, env, obs, rng):
        cfg, m = env.cfg, _n_sub(env)
        if cfg.uav_compute_hz is None or cfg.sensor_energy_budget_j is None:
            raise ValueError("LyapunovEnergyQueue needs env-v3.2e (uav_compute_hz and sensor_energy_budget_j)")
        self._sync(env)
        e0 = float(cfg.sensor_energy_budget_j)
        weights = np.asarray(cfg.class_weights, dtype=float) if cfg.priority_classes else np.ones(3)
        acts, planned = [], np.zeros(cfg.n_sensors)
        for n in range(cfg.n_sensors):
            c, d, e_n = float(env.task_sizes[n]), float(env.task_deadlines[n]), float(env.battery[n])
            w = float(weights[_class_of(env, n)])
            z = float(self._z[n])
            g = _own_gain(env, n)
            k = _dec_target(env, n)
            best = (0.0, 0.0)  # (score, -energy) of skip
            act, e_plan = SensorAction(k + 1, 0, 0.0, 0.0), 0.0
            e_loc = float(local_energy_required(c, cfg.c_cyc, cfg.kappa, cfg.f_sensor_hz))
            if c * cfg.c_cyc / cfg.f_sensor_hz <= d and e_loc <= e_n:
                cand = (self.V * w - z * e_loc / e0, -e_loc)
                if cand > best:
                    best, act, e_plan = cand, SensorAction(0, 0, 0.0, 0.0), e_loc
            proc = c * cfg.c_cyc / cfg.uav_compute_hz
            if d - proc > 0:
                r_req = max(cfg.rate_req_bps, c / (d - proc))
                with np.errstate(over="ignore"):  # P-035: huge R_req -> p_min = inf (not offloadable)
                    p_min = (float(np.exp2(np.float64(r_req) / cfg.subcarrier_bw_hz)) - 1.0) * cfg.noise_w / g[k]
                if p_min <= cfg.p_max_w:
                    p = min(cfg.p_max_w, self.margin * p_min)
                    e_off = p * c / float(_alone_rate(env, g[k], p))
                    if e_off <= e_n:
                        cand = (self.V * w - z * e_off / e0, -e_off)
                        if cand > best:
                            best, act, e_plan = cand, SensorAction(k + 1, n % m, p / cfg.p_max_w, 1.0), e_off
            acts.append(act)
            planned[n] = e_plan
        self.planned_energy_j = planned
        return acts
