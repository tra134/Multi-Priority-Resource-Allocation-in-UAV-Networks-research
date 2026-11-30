"""UB-0 (docs/lin2025_spec.md Section 15.2): MILP equals brute force on random small instances."""

import numpy as np
import pytest

from uavmec.eval.upper_bound import ub0_arrays, ub0_bruteforce

PARAMS = {"c_cyc": 24.5, "f_sensor_hz": 1.0e9, "bw_hz": 250.0e6, "p_max_w": 1.0, "noise_w": 1.0e-10,
          "rate_req_bps": 10.0e6}


def instance(rng, n):
    sizes = rng.uniform(1e5, 1.5e6, n)
    dl = rng.uniform(0.001, 0.05, n)
    gains = 10 ** rng.uniform(-12, -7, (n, 2))
    f_c = 10 ** rng.uniform(9.5, 10.7)
    return sizes, dl, gains, f_c


def test_milp_equals_bruteforce_200_instances():
    rng = np.random.default_rng(0)
    nontrivial = 0
    for i in range(200):
        n = int(rng.integers(1, 7))
        sizes, dl, gains, f_c = instance(rng, n)
        a = ub0_arrays(sizes, dl, gains, f_c=f_c, **PARAMS)
        b = ub0_bruteforce(sizes, dl, gains, f_c=f_c, **PARAMS)
        assert a == b, (i, a, b)
        nontrivial += a > 0
    assert nontrivial > 50


def test_hand_case_local_feasible_counts():
    # one task, local feasible (1e5 bits -> 2.45 ms <= 5 ms); gains tiny so no offload
    v = ub0_arrays(np.array([1e5]), np.array([0.005]), np.array([[1e-14, 1e-14]]), f_c=1e10, **PARAMS)
    assert v == 1


def test_hand_case_compute_bound():
    # 3 identical tasks that cannot run locally; p = 1e6*24.5/f_c = 0.01 s; D = 0.024 (local 24.5 ms infeasible): two per UAV need 0.02
    sizes, dl = np.full(3, 1e6), np.full(3, 0.024)
    gains = np.full((3, 2), 1e-8)
    assert ub0_arrays(sizes, dl, gains, f_c=2.45e9, **PARAMS) == 3  # K=2 UAVs, 2 + 1
    sizes, dl, gains = np.full(5, 1e6), np.full(5, 0.024), np.full((5, 2), 1e-8)
    assert ub0_arrays(sizes, dl, gains, f_c=2.45e9, **PARAMS) == 4  # 2 per UAV


def test_ub0_slot_matches_arrays_on_env():
    from uavmec.config import load_config
    from uavmec.env.lin_env import LinMECEnv
    from uavmec.eval.upper_bound import ub0_slot

    cfg = load_config("configs/lin2025_v3_1.yaml", uav_compute_hz=1e10)
    env = LinMECEnv(cfg)
    env.reset(seed=2000)
    v = ub0_slot(env)
    w = ub0_arrays(env.task_sizes, env.task_deadlines, env.channel_gain, f_c=1e10, **PARAMS)
    assert isinstance(v, int) and v == w and 0 <= v <= cfg.n_sensors


def test_ub0_slot_needs_compute_config():
    from uavmec.config import load_config
    from uavmec.env.lin_env import LinMECEnv
    from uavmec.eval.upper_bound import ub0_slot

    env = LinMECEnv(load_config("configs/lin2025_v1_2.yaml"))
    env.reset(seed=1)
    with pytest.raises(ValueError):
        ub0_slot(env)


# ---- spec Section 16.2: solver time limit, dual bound, f_c = inf (R-A) ----

def test_flag_variant_optimal_and_same_value():
    from uavmec.eval.upper_bound import ub0_arrays_flag

    rng = np.random.default_rng(5)
    for _ in range(10):
        sizes, dl, gains, f_c = instance(rng, 5)
        v, ok = ub0_arrays_flag(sizes, dl, gains, f_c=f_c, time_limit=120.0, **PARAMS)
        assert ok is True and v == ub0_arrays(sizes, dl, gains, f_c=f_c, **PARAMS)


def test_time_limit_is_passed_to_solver_and_default_is_120(monkeypatch):
    import uavmec.eval.upper_bound as ub

    seen = []
    real = ub.milp

    def spy(*a, **kw):
        seen.append(kw.get("options"))
        return real(*a, **kw)

    monkeypatch.setattr(ub, "milp", spy)
    sizes, dl, gains, f_c = instance(np.random.default_rng(1), 4)
    ub.ub0_arrays(sizes, dl, gains, f_c=f_c, **PARAMS)
    ub.ub0_arrays(sizes, dl, gains, f_c=f_c, time_limit=7.5, **PARAMS)
    assert seen[0]["time_limit"] == 120.0 and seen[1]["time_limit"] == 7.5


def test_not_optimal_returns_floor_of_dual_bound(monkeypatch):
    import types

    import uavmec.eval.upper_bound as ub

    sizes, dl, gains, f_c = instance(np.random.default_rng(2), 4)
    local = (sizes * PARAMS["c_cyc"] / PARAMS["f_sensor_hz"] <= dl).sum()
    # minimisation: fun = -(offload gains); dual bound (lower bound on fun) -2.7 -> value <= local + 2.7
    fake = types.SimpleNamespace(success=False, status=1, message="time limit", fun=-1.0, x=None,
                                 mip_dual_bound=-2.7)
    monkeypatch.setattr(ub, "milp", lambda *a, **k: fake)
    v, ok = ub.ub0_arrays_flag(sizes, dl, gains, f_c=f_c, **PARAMS)
    assert ok is False and v == int(np.floor(local + 2.7 + 1e-9))
    assert isinstance(ub.ub0_arrays(sizes, dl, gains, f_c=f_c, **PARAMS), int)


def test_infinite_cpu_equals_huge_cpu_and_bruteforce():
    rng = np.random.default_rng(9)
    for _ in range(40):
        sizes, dl, gains, _ = instance(rng, int(rng.integers(1, 7)))
        a = ub0_arrays(sizes, dl, gains, f_c=np.inf, **PARAMS)
        assert a == ub0_arrays(sizes, dl, gains, f_c=1e30, **PARAMS)
        assert a == ub0_bruteforce(sizes, dl, gains, f_c=np.inf, **PARAMS)
