"""Acceptance tests for env-v3.1 (docs/lin2025_spec.md Section 15; A-46 to A-49)."""

import math
from pathlib import Path

import numpy as np
import pytest

from uavmec.baselines.policies import POLICIES
from uavmec.config import LinConfig, load_config
from uavmec.env.lin_env import LinMECEnv
from uavmec.env.s3_variants import load_s3_variants
from uavmec.env.types import SensorAction
from uavmec.eval.runner import run_episode

ROOT = Path(__file__).resolve().parents[1]
V12 = ROOT / "configs" / "lin2025_v1_2.yaml"
V31 = ROOT / "configs" / "lin2025_v3_1.yaml"
COLS = ("success_rate", "mean_latency_ms", "mean_energy_mw", "n_local", "n_offload",
        "fail_deadline", "fail_energy", "fail_rate", "fail_decode", "n_tasks", "n_success")


def same(a, b):
    return (math.isnan(a) and math.isnan(b)) or a == b


def test_config_defaults_and_validation():
    c = LinConfig()
    assert c.uav_compute_hz is None and c.uav_load_obs is False
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            LinConfig(uav_compute_hz=bad)
    with pytest.raises(ValueError):
        LinConfig(uav_load_obs=True)  # requires uav_compute_hz
    assert LinConfig(uav_compute_hz=1e10, uav_load_obs=True).uav_load_obs


def test_v3_1_yaml_needs_override():
    with pytest.raises(ValueError):
        load_config(V31)
    assert load_config(V31, uav_compute_hz=1e10).uav_load_obs is True


def test_guard_s3_variant():
    v = load_s3_variants(ROOT / "configs" / "s3_variants.yaml")["N1-prop"]
    with pytest.raises(ValueError):
        LinMECEnv(load_config(V12, uav_compute_hz=1e10), s3_variant=v)
    v0 = load_s3_variants(ROOT / "configs" / "s3_variants.yaml")["V0"]
    with pytest.raises(ValueError):
        LinMECEnv(load_config(V31, uav_compute_hz=1e10), s3_variant=v0)


def test_obs_dim_with_and_without_load_obs():
    e0 = LinMECEnv(load_config(V12))
    e1 = LinMECEnv(load_config(V12, uav_compute_hz=1e10))
    e2 = LinMECEnv(load_config(V31, uav_compute_hz=1e10))
    assert e0.obs_dim == e1.obs_dim == 15 and e0.state_dim == e1.state_dim == 50
    assert e2.obs_dim == 5 + 7 * 2 and e2.state_dim == 5 * 8 + 7 * 2
    obs, info = e2.reset(seed=1)
    assert obs[0].shape == (e2.obs_dim,) and info["state"].shape == (e2.state_dim,)


def small_env(f_c=2.45e9, load=True):
    cfg = load_config(V31 if load else V12, n_sensors=2, uav_compute_hz=f_c)
    env = LinMECEnv(cfg)
    env.reset(seed=5)
    env.task_sizes = np.array([1e6, 1e6])
    env.task_deadlines = np.array([0.0115, 0.0115])
    env.channel_gain = np.full((2, 2), 1e-8)
    return env


ACT = [SensorAction(1, 0, 1.0, 1.0), SensorAction(1, 1, 1.0, 1.0)]


def test_compute_label_and_a49_features():
    env = small_env()
    obs0, _ = env.reset(seed=5)
    assert obs0[0][10] == 0 and obs0[0][11] == 0 and obs0[0][17] == 0 and obs0[0][18] == 0
    env.task_sizes = np.array([1e6, 1e6])
    env.task_deadlines = np.array([0.0115, 0.0115])
    env.channel_gain = np.full((2, 2), 1e-8)
    obs, _r, _t, _u, info = env.step(ACT)
    o0, o1 = info["outcomes"]
    assert o0.success and o0.fail_reason is None
    assert 0.0106 < o0.latency_s < 0.0107  # T0 + p = 0.6 ms + 10 ms
    assert not o1.success and o1.fail_reason == "compute"
    # UAV 0 block starts at 5; features at 10, 11. UAV 1 block starts at 12; features at 17, 18
    assert obs[0][10] == pytest.approx(2 / 2) and obs[0][11] == pytest.approx(1 / 2)
    assert obs[0][17] == 0.0 and obs[0][18] == 0.0
    assert env.prev_uav_arrivals.tolist() == [2, 0] and env.prev_uav_missed.tolist() == [1, 0]
    assert np.array_equal(obs[0][10:12], obs[1][10:12])  # the same for every sensor
    # reset clears them
    obs, _ = env.reset(seed=5)
    assert obs[0][10] == 0 and obs[0][11] == 0


def test_energy_failure_keeps_energy_label_and_skips_queue():
    env = small_env()
    env.battery = np.array([1e-12, 1e9])
    _o, _r, _t, _u, info = env.step(ACT)
    o0, o1 = info["outcomes"]
    assert o0.fail_reason == "energy" and not o0.success
    assert o1.success  # sensor 0 never entered the queue
    assert env.prev_uav_arrivals.tolist() == [1, 0]


def test_decode_failure_keeps_label():
    env = small_env()
    env.channel_gain = np.full((2, 2), 1e-14)
    _o, _r, _t, _u, info = env.step(ACT)
    assert {o.fail_reason for o in info["outcomes"]} == {"decode"}
    assert env.prev_uav_arrivals.tolist() == [0, 0]


def test_deadline_failure_before_queue():
    env = small_env()
    env.task_deadlines = np.array([0.0001, 0.0001])  # T0 = 0.6 ms > D
    _o, _r, _t, _u, info = env.step(ACT)
    assert {o.fail_reason for o in info["outcomes"]} == {"deadline"}


def test_no_load_obs_when_flag_off():
    env = LinMECEnv(load_config(V12, uav_compute_hz=2.45e9))
    obs, _ = env.reset(seed=1)
    assert obs[0].shape == (15,)


def test_local_computing_identical_to_v12():
    base = LinMECEnv(load_config(V12))
    for f in (1e9, 5e9, 3e10):
        env = LinMECEnv(load_config(V31, uav_compute_hz=f))
        for s in range(2000, 2005):
            a = run_episode(base, POLICIES["LocalComputing"](), s)
            b = run_episode(env, POLICIES["LocalComputing"](), s)
            for c in COLS:
                assert same(a[c], b[c]), (f, s, c)
            assert b["fail_compute"] == 0


def test_huge_cpu_equals_v12_for_nearest():
    base = LinMECEnv(load_config(V12))
    env = LinMECEnv(load_config(V12, uav_compute_hz=1e18))
    for s in range(2000, 2020):
        a = run_episode(base, POLICIES["NearestUAVFullPower"](), s)
        b = run_episode(env, POLICIES["NearestUAVFullPower"](), s)
        assert a["n_success"] == b["n_success"] and a["success_rate"] == b["success_rate"], s
