"""Multi-UAV MEC environment of Lin et al. 2025 (docs/lin2025_spec.md, Section 9)."""

from __future__ import annotations

import numpy as np

from uavmec.config import LinConfig
from uavmec.env import energy
from uavmec.env.channel import channel_gain
from uavmec.env.local import local_latency
from uavmec.env.noma import noma_links
from uavmec.env.s3_variants import S3Variant, allocate_bandwidth, as_variant, s3_offload_links
from uavmec.env.tasks import sample_tasks
from uavmec.env.types import SensorAction, TaskOutcome
from uavmec.env.uav_compute import edf_schedule

# Observation normalization constants (so features are roughly in [0, 1]).
_TASK_NORM_BITS = 1.5e6  # largest task size C_n (P: Table 1)
_DEADLINE_NORM_S = 0.050  # largest deadline D_n (P: Table 1)
_SENSOR_BATT_NORM_J = 400.0e3  # largest sensor battery (P: Table 1)
_UAV_BATT_NORM_J = 500.0e3  # largest UAV battery (P: Table 1)


def proportional_bandwidth(
    uav_idx: np.ndarray, sub_idx: np.ndarray, bw_frac: np.ndarray, bandwidth_hz: float
) -> np.ndarray:
    """A-42: bandwidth B_n (Hz) of every offloader when sensors on one carrier share it.

    For each group (UAV k, subcarrier m): B_n = f_n B / max(1, sum of f_j over the group), so the
    sum of B_n on a carrier never exceeds B. Groups with sum f <= 1 are unchanged (B_n = f_n B).
    Order independent: a group is defined by (k, m) only, never by the sensor order.
    """
    f = np.asarray(bw_frac, dtype=float)
    out = f * bandwidth_hz  # A-42: requested bandwidth f_n B
    for key in sorted(set(zip(np.asarray(uav_idx).tolist(), np.asarray(sub_idx).tolist(), strict=True))):
        members = (np.asarray(uav_idx) == key[0]) & (np.asarray(sub_idx) == key[1])
        out[members] = out[members] / max(1.0, float(f[members].sum()))  # A-42: rescale if sum f > 1
    return out


class LinMECEnv:
    """Sensors (agents) choose local computing or offloading to a UAV over NOMA.

    mode "POS": target 0 (local) allowed. mode "FOS": target must be 1..K, else ValueError.
    sic=False gives the noSIC variant. One episode is cfg.n_slots slots; each slot every
    sensor has one task. Public read-only attributes (valid after reset, updated by step):
    cfg, t, sensor_pos (N,2), uav_pos (K,2), task_sizes (N,) bits, task_deadlines (N,) s,
    battery (N,) J, uav_battery (K,) J, channel_gain (N,K).
    """

    def __init__(
        self,
        cfg: LinConfig,
        sic: bool = True,
        mode: str = "POS",
        s3_variant: S3Variant | dict | None = None,
    ):
        if mode not in ("POS", "FOS"):
            raise ValueError(f"mode must be POS or FOS, got {mode!r}")
        if s3_variant is not None and cfg.bandwidth_sharing != "independent":
            # A-42 and the S-3 N1 rules are two ways to set B_n; the S-3 path would ignore A-42 silently
            raise ValueError("s3_variant cannot be combined with bandwidth_sharing != 'independent'")
        if s3_variant is not None and cfg.extra_link_loss_db != 0.0:  # A-44
            # the S-3 channel path would apply its own gain rules on top of A-44 silently
            raise ValueError("s3_variant cannot be combined with extra_link_loss_db != 0 (A-44)")
        if s3_variant is not None and (cfg.uav_compute_hz is not None or cfg.uav_load_obs):  # A-46, A-49
            # the S-3 path has its own UAV compute model (UAV-cb) and would clash with the A-47 queue
            raise ValueError("s3_variant cannot be combined with uav_compute_hz or uav_load_obs (env-v3.1)")
        if s3_variant is not None and cfg.sensor_energy_budget_j is not None:  # E-4
            raise ValueError("s3_variant cannot be combined with sensor_energy_budget_j (E-4)")
        self.cfg = cfg
        self.sic = sic
        self.mode = mode
        self.s3 = as_variant(s3_variant)  # S-3 sensitivity variant; None = v1.0 (default)
        self.n_agents = cfg.n_sensors
        # own S_n = (x, y, E, C, D) plus S_k = (x, y, H, B_k, E_k) of every UAV
        # A-49: two load features per UAV block when uav_load_obs (default off: v1.x dimensions)
        self._uav_feat = 7 if cfg.uav_load_obs else 5
        # E-4 (design 11.2): the own block gets a sixth feature, the remaining fraction of the cycle
        self._sensor_feat = 6 if cfg.sensor_energy_budget_j is not None else 5  # E-4
        if cfg.priority_classes:  # E-17 (design 14.1): one-hot class (E, I, N) appended to the own block
            self._sensor_feat += 3
        self.obs_dim = self._sensor_feat + self._uav_feat * cfg.n_uavs
        self.state_dim = self._sensor_feat * cfg.n_sensors + self._uav_feat * cfg.n_uavs
        self.prev_uav_arrivals = np.zeros(cfg.n_uavs)  # A-49: tasks that entered each UAV queue last slot
        self.prev_uav_missed = np.zeros(cfg.n_uavs)  # A-49: queued tasks dropped or late last slot
        self.uav_busy_s = np.zeros(cfg.n_uavs)  # A-47: CPU busy time of the last slot (metric only)
        self._rng = np.random.default_rng(0)
        self.t = 0
        self.sensor_pos = np.zeros((cfg.n_sensors, 2))
        self.uav_pos = np.zeros((cfg.n_uavs, 2))
        self.task_sizes = np.zeros(cfg.n_sensors)
        self.task_deadlines = np.zeros(cfg.n_sensors)
        self.battery = np.zeros(cfg.n_sensors)
        self.uav_battery = np.zeros(cfg.n_uavs)
        self.channel_gain = np.zeros((cfg.n_sensors, cfg.n_uavs))
        # env-v3.3 (design 14.1, 14.6). Without priority classes these stay inert (env-v3.2e unchanged).
        self.task_classes = np.full(cfg.n_sensors, 2, dtype=int)  # E-5 (all Normal when classes are off)
        self.uav_compute_hz_now = np.full(cfg.n_uavs, np.nan if cfg.uav_compute_hz is None else cfg.uav_compute_hz)
        self.directive = None  # E-13: the active slow-loop directive (only class_first is read here)
        self._class_rng = np.random.default_rng(0)
        self._ood = None  # E-16 ground truth: metrics only, never in obs/state (Rule 4)

    # ------------------------------------------------------------------ helpers
    def _sample_uav_positions(self) -> np.ndarray:
        """Positions in the area with pairwise distance >= d_s (rejection sampling)."""
        cfg = self.cfg
        pos = np.zeros((cfg.n_uavs, 2))
        for k in range(cfg.n_uavs):
            for _ in range(1000):
                cand = self._rng.uniform(0.0, cfg.area_m, size=2)
                if all(np.linalg.norm(cand - pos[j]) >= cfg.d_safe_m for j in range(k)):
                    break
            pos[k] = cand
        return pos

    def _new_slot(self) -> None:
        self.task_sizes, self.task_deadlines = sample_tasks(self._rng, self.cfg.n_sensors, self.cfg)
        self.channel_gain = channel_gain(
            self.sensor_pos, self.uav_pos, self.cfg.uav_height_m, self.cfg.beta0,
            self.cfg.extra_link_loss_db,  # A-44 (0.0 in v1.0)
        )
        if self.s3 is not None:  # S-3 A1-const (other variants: unchanged)
            self.channel_gain = self.s3.channel_gain(self.channel_gain)
        if self.cfg.priority_classes:
            self._prio_slot()

    def _in_window(self) -> bool:
        o = self._ood
        return o is not None and o["start"] <= self.t < o["start"] + o["length"]

    def _prio_slot(self) -> None:
        """env-v3.3 (design 14.1, 14.6): classes, class deadlines, OOD modifications of slot self.t.

        The main RNG is not used here, so sizes, positions and the uniform deadline draw equal env-v3.2e.
        """
        cfg = self.cfg
        u = self._class_rng.uniform(size=cfg.n_sensors)  # E-5: one uniform per sensor and slot
        scen = cfg.ood_scenario if self._in_window() else None
        shares = np.asarray(cfg.class_shares, dtype=float)
        if scen == "emergency_surge":  # O1: (0.60, 0.15, 0.25); the same uniforms, so tasks are only promoted
            shares = np.array([0.60, 0.15, 0.25])
        self.task_classes = np.minimum(np.searchsorted(np.cumsum(shares), u, side="right"), 2).astype(int)
        frac = (self.task_deadlines - cfg.deadline_min_s) / (cfg.deadline_max_s - cfg.deadline_min_s)
        bands = np.asarray(cfg.class_deadline_bands_s, dtype=float)
        lo, hi = bands[self.task_classes, 0], bands[self.task_classes, 1]
        self.task_deadlines = lo + frac * (hi - lo)  # E-6: affine map of the A-33 draw into the class band
        self.uav_compute_hz_now = np.full(cfg.n_uavs, float(cfg.uav_compute_hz))
        if scen == "cpu_drop":  # O2: one UAV at half CPU
            self.uav_compute_hz_now[self._ood["uav"]] *= 0.5
        elif scen == "load_concentration":  # O3: sizes x 1.5 (clip) for the sensors nearest to the drawn UAV
            d = np.linalg.norm(self.sensor_pos[:, None, :] - self.uav_pos[None, :, :], axis=2)
            hot = np.argmin(d, axis=1) == self._ood["uav"]
            self.task_sizes = np.where(hot, np.minimum(1.5 * self.task_sizes, cfg.task_max_bits), self.task_sizes)

    def _state_vector(self) -> np.ndarray:
        cfg = self.cfg
        budget = cfg.sensor_energy_budget_j
        sensors = np.stack(
            [
                self.sensor_pos[:, 0] / cfg.area_m,
                self.sensor_pos[:, 1] / cfg.area_m,
                self.battery / (_SENSOR_BATT_NORM_J if budget is None else budget),  # E-4: E_n / E_budget
                self.task_sizes / _TASK_NORM_BITS,
                self.task_deadlines / _DEADLINE_NORM_S,
            ],
            axis=1,
        )
        if budget is not None:  # E-4: (H - t) / H, t = 0-based index of the slot being observed
            sensors = np.concatenate(
                [sensors, np.full((cfg.n_sensors, 1), (cfg.n_slots - self.t) / cfg.n_slots)], axis=1
            )
        if cfg.priority_classes:  # E-17: one-hot class
            sensors = np.concatenate([sensors, np.eye(3)[self.task_classes]], axis=1)
        uavs = np.stack(
            [
                self.uav_pos[:, 0] / cfg.area_m,
                self.uav_pos[:, 1] / cfg.area_m,
                np.full(cfg.n_uavs, cfg.uav_height_m / cfg.uav_height_m),
                np.full(cfg.n_uavs, cfg.subcarrier_bw_hz / cfg.bandwidth_hz),  # B_k
                self.uav_battery / _UAV_BATT_NORM_J,
            ],
            axis=1,
        )
        if self.cfg.uav_load_obs:  # A-49: previous-slot load of each UAV (zeros in the first slot)
            load = np.stack(
                [self.prev_uav_arrivals / cfg.n_sensors,
                 self.prev_uav_missed / np.maximum(1.0, self.prev_uav_arrivals)],
                axis=1,
            )
            uavs = np.concatenate([uavs, load], axis=1)
        self._sensors_feat, self._uavs_feat = sensors, uavs
        return np.concatenate([sensors.ravel(), uavs.ravel()]).astype(np.float32)

    def _observations(self) -> tuple[list[np.ndarray], np.ndarray]:
        state = self._state_vector()
        uav_part = self._uavs_feat.ravel()
        obs = [
            np.concatenate([self._sensors_feat[n], uav_part]).astype(np.float32)
            for n in range(self.cfg.n_sensors)
        ]
        return obs, state

    def _uav_queues(self, outcomes: list[TaskOutcome | None]) -> None:
        """A-46, A-47: run the EDF queue of every UAV on the offloaded tasks whose communication succeeded.

        Tasks failing decode/rate, deadline or energy never enter the queue and keep their reason. A queued task
        that is dropped by the discard rule gets reason "compute". Latency of a served task = completion time.
        """
        cfg = self.cfg
        arrivals = np.zeros(cfg.n_uavs)
        missed = np.zeros(cfg.n_uavs)
        busy = np.zeros(cfg.n_uavs)
        class_first = bool(cfg.priority_classes and getattr(self.directive, "class_first", False))  # E-13
        for k in range(cfg.n_uavs):
            ids = [n for n, o in enumerate(outcomes) if o.mode == "offload" and o.uav == k and o.success]
            if not ids:
                continue
            f_k = float(self.uav_compute_hz_now[k]) if cfg.priority_classes else cfg.uav_compute_hz  # O2
            arr = np.array([outcomes[n].latency_s for n in ids])  # a_n = T0_n
            proc = np.array([outcomes[n].size_bits * cfg.c_cyc / f_k for n in ids])
            ddl = np.array([outcomes[n].deadline_s for n in ids])
            prio = np.array([self.task_classes[n] for n in ids]) if class_first else None
            comp, served = edf_schedule(arr, proc, ddl, priority=prio)
            arrivals[k] = len(ids)
            busy[k] = float(proc[served].sum())
            for j, n in enumerate(ids):
                o = outcomes[n]
                if served[j]:
                    o.latency_s = float(comp[j])
                else:
                    o.success, o.fail_reason = False, "compute"
                    missed[k] += 1
        self.prev_uav_arrivals, self.prev_uav_missed, self.uav_busy_s = arrivals, missed, busy

    # ---------------------------------------------------------------------- API
    def reset(self, seed: int | None = None) -> tuple[list[np.ndarray], dict]:
        """Start a new episode. Same seed gives the same trajectory."""
        cfg = self.cfg
        self._rng = np.random.default_rng(seed)
        self.t = 0
        self.prev_uav_arrivals = np.zeros(cfg.n_uavs)  # A-49
        self.prev_uav_missed = np.zeros(cfg.n_uavs)
        self.uav_busy_s = np.zeros(cfg.n_uavs)
        self.sensor_pos = self._rng.uniform(0.0, cfg.area_m, size=(cfg.n_sensors, 2))
        self.uav_pos = self._sample_uav_positions()
        lo, hi = cfg.sensor_battery_j
        self.battery = self._rng.uniform(lo, hi, size=cfg.n_sensors)  # A-10
        if cfg.sensor_energy_budget_j is not None:  # E-4: draw kept (task streams unchanged), then overwritten
            self.battery = np.full(cfg.n_sensors, float(cfg.sensor_energy_budget_j))
        lo, hi = cfg.uav_battery_j
        self.uav_battery = self._rng.uniform(lo, hi, size=cfg.n_uavs)  # A-10
        self.directive = None
        self._ood = None
        if cfg.priority_classes:  # E-5, E-16: separate substreams, the main RNG is untouched
            self._class_rng = np.random.default_rng(None if seed is None else [int(seed), 5])
            w_rng = np.random.default_rng(None if seed is None else [int(seed), 16])
            start, uav = int(w_rng.integers(2, 6)), int(w_rng.integers(0, cfg.n_uavs))  # drawn always (pairing)
            if cfg.ood_scenario is not None:
                self._ood = {"scenario": cfg.ood_scenario, "start": start, "length": 3, "uav": uav}
        self._new_slot()
        obs, state = self._observations()
        info = {"state": state}
        if self._ood is not None:
            info["ood"] = dict(self._ood)  # metrics only
        return obs, info

    def set_directive(self, directive) -> None:
        """E-13: set the slow-loop directive for the next step(s); here only its class_first flag is used (UAV
        scheduler mode). alpha caps and the subcarrier reservation are enforced by the sensors' shield."""
        self.directive = directive

    def _check_actions(self, actions: list[SensorAction]) -> None:
        cfg = self.cfg
        if len(actions) != cfg.n_sensors:
            raise ValueError(f"expected {cfg.n_sensors} actions, got {len(actions)}")
        for a in actions:
            if not 0 <= a.target <= cfg.n_uavs:
                raise ValueError(f"target must be in 0..{cfg.n_uavs}, got {a.target}")
            if self.mode == "FOS" and a.target == 0:
                raise ValueError("FOS mode does not allow target 0 (local computing)")
            if a.target > 0 and not 0 <= a.subcarrier < cfg.n_subcarriers:
                raise ValueError(f"subcarrier must be in 0..{cfg.n_subcarriers - 1}")
            if not (0.0 <= a.power_frac <= 1.0 and 0.0 <= a.bw_frac <= 1.0):
                raise ValueError("power_frac and bw_frac must be in [0, 1]")

    def step(
        self, actions: list[SensorAction]
    ) -> tuple[list[np.ndarray], np.ndarray, bool, bool, dict]:
        """Run one slot. Returns obs, rewards (N,), terminated=False, truncated, info."""
        cfg = self.cfg
        self._check_actions(actions)
        n_s = cfg.n_sensors
        outcomes: list[TaskOutcome | None] = [None] * n_s

        # --- offloading users: NOMA rates (Eq. 5-7) ---
        off = [n for n in range(n_s) if actions[n].target > 0]
        extra_s = None  # S-3 UAV-cb compute latency of each offloader (None = v1.0)
        if off:
            uav_idx = np.array([actions[n].target - 1 for n in off])
            sub_idx = np.array([actions[n].subcarrier for n in off])
            power = np.array([actions[n].power_frac * cfg.p_max_w for n in off])
            if self.s3 is None:
                if cfg.bandwidth_sharing == "proportional":  # A-42 (lin-env-v1.1)
                    bw = proportional_bandwidth(
                        uav_idx, sub_idx, np.array([actions[n].bw_frac for n in off]),
                        cfg.subcarrier_bw_hz,
                    )
                elif cfg.bandwidth_sharing in ("equal", "sequential"):  # audit tests T-6/T-11 (Section 14)
                    bw = allocate_bandwidth(
                        "eq" if cfg.bandwidth_sharing == "equal" else "seq", np.array(off), uav_idx, sub_idx,
                        np.array([actions[n].bw_frac for n in off]), cfg.subcarrier_bw_hz,
                    )
                else:  # v1.0: independent fractions, B_n = f_n B (unchanged)
                    bw = np.array([actions[n].bw_frac * cfg.subcarrier_bw_hz for n in off])
                rx = self.channel_gain[off, uav_idx] * power
                sinr, rate, decoded = noma_links(
                    uav_idx, sub_idx, rx, bw, cfg.noise_w, cfg.rate_req_bps, self.sic
                )
            else:  # S-3 variant path (V0 reproduces the branch above exactly)
                sinr, rate, decoded, extra_s = s3_offload_links(
                    self.s3, cfg, self.sic, np.array(off), uav_idx, sub_idx,
                    self.channel_gain[off, uav_idx], power,
                    np.array([actions[n].bw_frac for n in off]), self.task_sizes[off],
                )

        spent = np.zeros(n_s)
        for n in range(n_s):
            bits, ddl, batt = self.task_sizes[n], self.task_deadlines[n], self.battery[n]
            if actions[n].target == 0:  # local, Eq. 1-2
                lat = float(local_latency(bits, cfg.c_cyc, cfg.f_sensor_hz))
                req = float(energy.local_energy_required(bits, cfg.c_cyc, cfg.kappa, cfg.f_sensor_hz))
                spent[n] = float(energy.local_energy(req, batt))
                reason = "deadline" if lat > ddl else ("energy" if req > batt else None)
                outcomes[n] = TaskOutcome(
                    bits, ddl, "local", None, None, None, None, None, lat, spent[n],
                    reason is None, reason,
                )
            else:  # offload, Eq. 7-8
                i = off.index(n)
                r = float(rate[i])
                lat = bits / r if r > 0 else float("inf")
                req = float(energy.offload_energy_required(power[i], lat, cfg.slot_s))
                if extra_s is not None:  # S-3 UAV-cb: compute time counts for the deadline, not energy
                    lat = lat + float(extra_s[i])
                # A-20: spent energy = min(required, battery); a task failing for energy drains the battery.
                spent[n] = min(req, batt)
                if not decoded[i]:
                    # A-19: under SIC decode failure == rate failure (A-7); priority decode/rate > deadline > energy.
                    reason = "decode" if self.sic else "rate"
                elif lat > ddl:
                    reason = "deadline"
                elif req > batt:
                    reason = "energy"
                else:
                    reason = None
                outcomes[n] = TaskOutcome(
                    bits, ddl, "offload", int(uav_idx[i]), int(sub_idx[i]), float(sinr[i]), r,
                    bool(decoded[i]), lat, spent[n], reason is None, reason,
                )

        if cfg.uav_compute_hz is not None:  # A-46, A-47
            self._uav_queues(outcomes)

        rewards = np.array(
            [cfg.reward_success if o.success else cfg.reward_fail for o in outcomes], dtype=float
        )
        reserved_viol = 0
        if cfg.priority_classes:  # E-5, E-7: class label and class-weighted reward
            w = np.asarray(cfg.class_weights, dtype=float)
            res = getattr(self.directive, "reserved_subcarriers", frozenset()) or frozenset()
            for n, o in enumerate(outcomes):
                o.task_class = int(self.task_classes[n])
                reserved_viol += int(o.mode == "offload" and o.task_class != 0 and o.subcarrier in res)
            rewards = rewards * w[self.task_classes]
        self.battery = energy.battery_update(self.battery, spent)  # Eq. 10
        uav_j = energy.uav_hover_energy(cfg.n_uavs, cfg.uav_hover_power_w, cfg.slot_s)  # A-13, A-37
        self.uav_battery = np.maximum(self.uav_battery - uav_j, 0.0)
        self.t += 1
        self._new_slot()
        obs, state = self._observations()
        info = {"outcomes": outcomes, "state": state, "uav_energy_j": uav_j}
        if cfg.priority_classes:
            info["reserved_violations"] = reserved_viol  # G-E4 check (design 14.3)
        if self._ood is not None:
            info["ood"] = dict(self._ood)  # metrics only
        return obs, rewards, False, self.t >= cfg.n_slots, info
