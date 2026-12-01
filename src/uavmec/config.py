"""Configuration of the Lin et al. 2025 environment (docs/lin2025_spec.md, Sections 1, 5, 6)."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
# "proportional" = A-42 (lin-env-v1.1). "equal" and "sequential" = the S-3 rules N1-eq and N1-seq, audit tests
# only (docs/lin2025_spec.md Section 14, T-6/T-11); never a default, not adopted assumptions.
BANDWIDTH_SHARING = ("independent", "proportional", "equal", "sequential")
OOD_SCENARIOS = ("emergency_surge", "cpu_drop", "load_concentration")  # E-16 (design 14.6)


def _as_tuple(v):
    return tuple(_as_tuple(x) for x in v) if isinstance(v, (list, tuple)) else v


@dataclass(frozen=True)
class LinConfig:
    """All parameters of the environment. Source tags are in configs/lin2025.yaml."""

    n_uavs: int = 2
    n_sensors: int = 8
    n_subcarriers: int = 4
    bandwidth_hz: float = 250.0e6
    area_m: float = 100.0
    uav_height_m: float = 100.0
    uav_hover_power_w: float = 168.4842
    uav_v_max: float = 50.0
    slot_s: float = 1.0
    n_slots: int = 10
    p_max_w: float = 1.0
    f_sensor_hz: float = 1.0e9
    f_uav_hz: float = 1.4e9
    sensor_battery_j: tuple = (100.0e3, 400.0e3)
    uav_battery_j: tuple = (100.0e3, 500.0e3)
    rate_req_bps: float = 10.0e6
    noise_w: float = 1.0e-10
    beta0: float = 1.0e-5
    task_unit_bits: float = 50.0e3
    task_poisson_lambda: float = 16.0
    task_min_bits: float = 100.0e3
    task_max_bits: float = 1.5e6
    deadline_min_s: float = 0.001
    deadline_max_s: float = 0.050
    c_cyc: float = 24.5  # C-1: calibrated in test T-1
    kappa: float = 1.0009e-27  # C-2: calibrated in test T-3 (A-34)
    d_safe_m: float = 10.0
    reward_success: float = 3.0
    reward_fail: float = -1.0
    # "independent": B_n = f_n B (lin-env-v1.0). "proportional": A-42 (lin-env-v1.1), see lin_env.py.
    # "equal"/"sequential": S-3 N1-eq / N1-seq for the audit tests T-6 and T-11 (Section 14).
    bandwidth_sharing: str = "independent"
    # A-44 (lin-env-v1.2): uniform extra loss (dB) on every sensor-UAV link. 0.0 = v1.0, bit-identical.
    extra_link_loss_db: float = 0.0
    # A-46 (env-v3.1, docs/lin2025_spec.md Section 15): CPU rate f_c (cycles/s) of every UAV. None = v1.x, bit-identical.
    uav_compute_hz: float | None = None
    # A-49 (env-v3.1): append previous-slot (arrivals_k / N, missed_k / max(1, arrivals_k)) to every UAV block.
    uav_load_obs: bool = False
    # E-4 (design 11.1): per-cycle energy budget (J) of every sensor, replaces the U(100, 400) kJ battery at reset.
    # None = v3.1 / v1.x, bit-identical. Requires uav_compute_hz (E-4 is built on env-v3.1).
    sensor_energy_budget_j: float | None = None  # E-4 (design 11.1)
    # env-v3.3 (design 14.1, spec 18): priority classes E/I/N. False = env-v3.2e, bit-identical. Requires E-4.
    priority_classes: bool = False  # E-5
    class_shares: tuple = (0.2, 0.3, 0.5)  # E-5: shares of Emergency, Important, Normal (O-16)
    class_deadline_bands_s: tuple = ((0.005, 0.015), (0.015, 0.030), (0.030, 0.050))  # E-6 (O-16)
    class_weights: tuple = (3.0, 2.0, 1.0)  # E-7 (O-16)
    # E-16 (design 14.6): OOD test scenario; None = in-distribution. Labels go to info["ood"] only (Rule 4).
    ood_scenario: str | None = None

    def __post_init__(self) -> None:
        _validate(self)

    @property
    def subcarrier_bw_hz(self) -> float:
        """B_m in Hz: 250 MHz per subcarrier (A-3, Table 1 and Section 6.1)."""
        return self.bandwidth_hz


def _validate(c: LinConfig) -> None:
    for name in ("n_uavs", "n_sensors", "n_subcarriers", "n_slots"):
        v = getattr(c, name)
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise ValueError(f"{name} must be a positive integer, got {v!r}")
    positive = (
        "bandwidth_hz", "area_m", "uav_height_m", "uav_v_max", "slot_s", "p_max_w",
        "f_sensor_hz", "f_uav_hz", "rate_req_bps", "noise_w", "beta0", "task_unit_bits",
        "task_poisson_lambda", "task_min_bits", "task_max_bits", "deadline_min_s",
        "deadline_max_s", "c_cyc", "kappa",
        "uav_hover_power_w",
    )
    for name in positive:
        if not getattr(c, name) > 0:
            raise ValueError(f"{name} must be > 0, got {getattr(c, name)!r}")
    if c.d_safe_m < 0:
        raise ValueError("d_safe_m must be >= 0")
    for name in ("sensor_battery_j", "uav_battery_j"):
        lo, hi = getattr(c, name)
        if not 0 < lo <= hi:
            raise ValueError(f"{name} must satisfy 0 < low <= high, got {(lo, hi)!r}")
    if c.task_min_bits > c.task_max_bits:
        raise ValueError("task_min_bits must be <= task_max_bits")
    if c.deadline_min_s > c.deadline_max_s:
        raise ValueError("deadline_min_s must be <= deadline_max_s")
    if c.reward_success <= c.reward_fail:
        raise ValueError("reward_success must be larger than reward_fail")
    if not math.isfinite(c.extra_link_loss_db):  # A-44
        raise ValueError(f"extra_link_loss_db must be finite, got {c.extra_link_loss_db!r}")
    if c.uav_compute_hz is not None and not (math.isfinite(c.uav_compute_hz) and c.uav_compute_hz > 0):  # A-46
        raise ValueError(f"uav_compute_hz must be None or finite > 0, got {c.uav_compute_hz!r}")
    if c.uav_load_obs and c.uav_compute_hz is None:  # A-49 needs A-46
        raise ValueError("uav_load_obs requires uav_compute_hz")
    b = c.sensor_energy_budget_j  # E-4 (design 11.1)
    if b is not None:
        if not (math.isfinite(b) and b > 0):
            raise ValueError(f"sensor_energy_budget_j must be None or finite > 0, got {b!r}")
        if c.uav_compute_hz is None:
            raise ValueError("sensor_energy_budget_j requires uav_compute_hz (E-4 is built on env-v3.1)")
    if c.priority_classes:  # E-5..E-7 (design 14.1)
        if c.sensor_energy_budget_j is None:
            raise ValueError("priority_classes requires sensor_energy_budget_j (env-v3.3 is built on env-v3.2e)")
        sh = [float(x) for x in c.class_shares]
        if len(sh) != 3 or min(sh) < 0 or abs(sum(sh) - 1.0) > 1e-9:
            raise ValueError(f"class_shares must be 3 non-negative values summing to 1, got {c.class_shares!r}")
        bands = [tuple(float(v) for v in b) for b in c.class_deadline_bands_s]
        if len(bands) != 3 or any(not 0 < lo <= hi for lo, hi in bands):
            raise ValueError(f"class_deadline_bands_s must be 3 bands 0 < lo <= hi, got {c.class_deadline_bands_s!r}")
        if len(c.class_weights) != 3 or min(float(w) for w in c.class_weights) <= 0:
            raise ValueError(f"class_weights must be 3 positive values, got {c.class_weights!r}")
    if c.ood_scenario is not None:
        if c.ood_scenario not in OOD_SCENARIOS:
            raise ValueError(f"ood_scenario must be None or one of {OOD_SCENARIOS}, got {c.ood_scenario!r}")
        if not c.priority_classes:
            raise ValueError("ood_scenario requires priority_classes (env-v3.3)")
    if c.bandwidth_sharing not in BANDWIDTH_SHARING:
        raise ValueError(f"bandwidth_sharing must be one of {BANDWIDTH_SHARING}, got {c.bandwidth_sharing!r}")


def load_config(path: str | Path = "configs/lin2025.yaml", **overrides) -> LinConfig:
    """Load the YAML config and apply keyword overrides. Raises ValueError on bad values."""
    p = Path(path)
    if not p.exists() and not p.is_absolute() and (_REPO_ROOT / p).exists():
        p = _REPO_ROOT / p
    with open(p) as f:
        raw = yaml.safe_load(f) or {}
    known = {f.name for f in fields(LinConfig)}
    unknown = (set(raw) | set(overrides)) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    raw.update(overrides)
    for key, val in list(raw.items()):
        if isinstance(val, list):
            raw[key] = _as_tuple(val)
    cfg = LinConfig(**raw)
    return replace(cfg)
