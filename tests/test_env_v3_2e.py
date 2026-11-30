"""Acceptance tests for env-v3.2e, E-4 per-cycle sensor energy budget (docs/extension_design.md Section 11)."""

from pathlib import Path

import numpy as np
import pytest

from uavmec.config import LinConfig, load_config
from uavmec.env.lin_env import LinMECEnv
from uavmec.env.types import SensorAction

ROOT = Path(__file__).resolve().parents[1]
V31 = ROOT / "configs" / "lin2025_v3_1.yaml"
V32E = ROOT / "configs" / "lin2025_v3_2e.yaml"
BUDGET = 0.196  # J, about eta = 1 of design 11.1
CPU = 1e10


def cfg32(budget=BUDGET, **kw):
    return load_config(V32E, uav_compute_hz=CPU, sensor_energy_budget_j=budget, **kw)


def test_config_default_and_validation():
    assert LinConfig().sensor_energy_budget_j is None
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            LinConfig(uav_compute_hz=CPU, sensor_energy_budget_j=bad)
    with pytest.raises(ValueError):  # needs env-v3.1
        LinConfig(sensor_energy_budget_j=0.1)
    assert LinConfig(uav_compute_hz=CPU, sensor_energy_budget_j=0.1).sensor_energy_budget_j == 0.1


def test_yaml_keys_match_v31_and_budget_not_set():
    import yaml

    a, b = (yaml.safe_load(p.read_text()) for p in (V31, V32E))
    assert a == b and "sensor_energy_budget_j" not in b and "uav_compute_hz" not in b


def test_s3_variant_guard():
    with pytest.raises(ValueError):
        LinMECEnv(cfg32(), s3_variant="V0")


def test_tasks_identical_to_v31_same_seed():
    e1 = LinMECEnv(load_config(V31, uav_compute_hz=CPU))
    e2 = LinMECEnv(cfg32())
    for seed in range(5):
        e1.reset(seed=seed)
        e2.reset(seed=seed)
        act = [SensorAction(0, 0, 0.0, 0.0)] * 8
        for _ in range(10):
            assert np.array_equal(e1.task_sizes, e2.task_sizes)
            assert np.array_equal(e1.task_deadlines, e2.task_deadlines)
            assert np.array_equal(e1.sensor_pos, e2.sensor_pos)
            assert np.array_equal(e1.channel_gain, e2.channel_gain)
            e1.step(act)
            e2.step(act)


def test_battery_starts_at_budget_and_follows_eq10():
    env = LinMECEnv(cfg32())
    env.reset(seed=1)
    assert np.all(env.battery == BUDGET)
    act = [SensorAction(0, 0, 0.0, 0.0)] * 8
    for _ in range(3):
        before = env.battery.copy()
        _, _, _, _, info = env.step(act)
        spent = np.array([o.energy_j for o in info["outcomes"]])
        assert np.allclose(env.battery, np.maximum(before - spent, 0.0), rtol=0, atol=1e-15)
        assert np.all(spent > 0)


def test_local_task_beyond_remaining_energy_fails_with_energy():
    env = LinMECEnv(cfg32(budget=0.001))  # 1 mJ; a 1 Mbit local task needs 24.5 mJ
    env.reset(seed=2)
    env.task_sizes = np.full(8, 1e6)
    env.task_deadlines = np.full(8, 0.05)  # T^l = 24.5 ms <= D: only energy blocks it
    _, _, _, _, info = env.step([SensorAction(0, 0, 0.0, 0.0)] * 8)
    assert all((not o.success) and o.fail_reason == "energy" for o in info["outcomes"])
    assert np.all(env.battery == 0.0)  # A-20: the remaining energy is spent


def test_observation_shapes_and_features():
    env = LinMECEnv(cfg32())
    obs, info = env.reset(seed=3)
    assert env.obs_dim == 6 + 7 * 2 and env.state_dim == 6 * 8 + 7 * 2
    assert all(o.shape == (env.obs_dim,) for o in obs) and info["state"].shape == (env.state_dim,)
    assert all(o[2] == np.float32(1.0) for o in obs)  # E_n / E_budget
    assert all(o[5] == np.float32(1.0) for o in obs)  # (H - t) / H at reset
    obs, _, _, _, _ = env.step([SensorAction(0, 0, 0.0, 0.0)] * 8)
    assert all(o[5] == np.float32(0.9) for o in obs)
    assert all(o[2] < 1.0 for o in obs)
    # critic state: per sensor 6 features then the UAV blocks
    st = env.reset(seed=3)[1]["state"]
    assert np.all(st[:48].reshape(8, 6)[:, 5] == np.float32(1.0))


def test_v31_dimensions_unchanged_without_budget():
    env = LinMECEnv(load_config(V31, uav_compute_hz=CPU))
    assert env.obs_dim == 5 + 7 * 2 and env.state_dim == 5 * 8 + 7 * 2


def test_power_zero_offload_costs_nothing_and_fails():
    env = LinMECEnv(cfg32())
    env.reset(seed=4)
    _, _, _, _, info = env.step([SensorAction(1, 0, 0.0, 1.0)] * 8)
    assert all((not o.success) and o.energy_j == 0.0 for o in info["outcomes"])
    assert np.all(env.battery == BUDGET)
