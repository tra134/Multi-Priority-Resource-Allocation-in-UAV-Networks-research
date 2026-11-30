"""DecGreedy and DecOpportunisticPaced (docs/lin2025_spec.md Section 16.3): decentralised information boundary."""

import copy
from pathlib import Path

import numpy as np
import pytest

from uavmec.baselines.policies import POLICIES, DecGreedy, DecOpportunisticPaced, _own_gain
from uavmec.config import load_config
from uavmec.env.lin_env import LinMECEnv

ROOT = Path(__file__).resolve().parents[1]
V12 = ROOT / "configs" / "lin2025_v1_2.yaml"
V31 = ROOT / "configs" / "lin2025_v3_1_rho16.yaml"
BUDGET = 0.05 * 0.195574077146875
ALLOWED = {"cfg", "t", "sensor_pos", "uav_pos", "task_sizes", "task_deadlines", "battery", "prev_uav_arrivals",
           "prev_uav_missed"}


class Guard:
    """Exposes only the attributes a decentralised sensor may read (spec 16.3); anything else raises."""

    def __init__(self, env):
        self._env = env

    def __getattr__(self, name):
        if name not in ALLOWED:
            raise AttributeError(f"forbidden read of env.{name}")
        return getattr(self._env, name)


def v12(n=8):
    return LinMECEnv(load_config(V12, n_sensors=n))


def v32(n=8, budget=BUDGET):
    return LinMECEnv(load_config(V31, n_sensors=n, sensor_energy_budget_j=budget))


def test_registered_and_labels():
    assert POLICIES["DecGreedy"] is DecGreedy and POLICIES["DecOpportunisticPaced"] is DecOpportunisticPaced
    assert DecOpportunisticPaced().name == "DecOpportunisticPaced(m=1.5,k=2)"
    assert DecGreedy().name == "DecGreedy"


@pytest.mark.parametrize("make", [v12, v32])
def test_recomputed_gain_equals_env_gain(make):
    env = make()
    env.reset(seed=3)
    for n in range(env.cfg.n_sensors):
        assert np.array_equal(_own_gain(env, n), env.channel_gain[n])


def test_guards():
    env = v12()
    obs, _ = env.reset(seed=1)
    with pytest.raises(ValueError):  # no uav_compute_hz
        DecOpportunisticPaced().act(env, obs, np.random.default_rng(0))
    env = LinMECEnv(load_config(V31, n_sensors=8))  # no budget
    obs, _ = env.reset(seed=1)
    with pytest.raises(ValueError):
        DecOpportunisticPaced().act(env, obs, np.random.default_rng(0))
    with pytest.raises(ValueError):
        DecOpportunisticPaced(margin=0.5)


@pytest.mark.parametrize("pol,make", [(DecGreedy, v12), (DecGreedy, v32), (DecOpportunisticPaced, v32)])
def test_runs_on_guarded_env_whole_episode(pol, make):
    env = make()
    obs, _ = env.reset(seed=5)
    p, rng = pol(), np.random.default_rng(0)
    for _ in range(env.cfg.n_slots):
        acts = p.act(Guard(env), obs, rng)
        assert len(acts) == env.cfg.n_sensors
        for a in acts:
            assert 0.0 <= a.power_frac <= 1.0 and 0 <= a.target <= env.cfg.n_uavs
        obs, *_ = env.step(acts)


def test_dec_greedy_v12_local_or_nearest_uav():
    env = v12()
    obs, _ = env.reset(seed=2)
    acts = DecGreedy().act(Guard(env), obs, np.random.default_rng(0))
    m = env.cfg.n_subcarriers
    t_loc = env.task_sizes * env.cfg.c_cyc / env.cfg.f_sensor_hz
    d = np.linalg.norm(env.sensor_pos[:, None] - env.uav_pos[None], axis=2)
    n_off = 0
    for n, a in enumerate(acts):
        if t_loc[n] <= env.task_deadlines[n]:
            assert (a.target, a.power_frac) == (0, 0.0)
        else:
            n_off += 1
            assert a.target == int(np.argmin(d[n])) + 1 and a.subcarrier == n % m
            assert a.power_frac == 1.0 and a.bw_frac == 1.0
    assert n_off > 0  # the seed exercises the offload branch


def test_dec_greedy_uses_load_features_when_present():
    env = v32()
    obs, _ = env.reset(seed=2)
    t_loc = env.task_sizes * env.cfg.c_cyc / env.cfg.f_sensor_hz
    n = int(np.flatnonzero(t_loc > env.task_deadlines)[0])
    base = DecGreedy().act(Guard(env), obs, np.random.default_rng(0))[n].target
    other = 3 - base  # 1 <-> 2: make the chosen UAV look overloaded (missed fraction -> arrivals/N + missed)
    env.prev_uav_arrivals = np.zeros(2)
    env.prev_uav_missed = np.zeros(2)
    env.prev_uav_arrivals[base - 1] = 1.0
    env.prev_uav_missed[base - 1] = 1.0 * 1e3  # huge miss count: dominates the distance term
    assert DecGreedy().act(Guard(env), obs, np.random.default_rng(0))[n].target == other


@pytest.mark.parametrize("pol,make", [(DecGreedy, v12), (DecGreedy, v32), (DecOpportunisticPaced, v32)])
def test_action_independent_of_other_sensors(pol, make):
    """Sensor n's action must not depend on any other sensor's task, deadline, battery or position."""
    env = make()
    obs, _ = env.reset(seed=7)
    for _ in range(3):  # reach slots with partly spent batteries
        obs, *_ = env.step(pol().act(env, obs, np.random.default_rng(0)))
    base = pol().act(env, obs, np.random.default_rng(0))
    for other in range(env.cfg.n_sensors):
        e2 = copy.copy(env)
        e2.task_sizes = env.task_sizes.copy()
        e2.task_deadlines = env.task_deadlines.copy()
        e2.battery = env.battery.copy()
        e2.sensor_pos = env.sensor_pos.copy()
        e2.task_sizes[other] *= 3.0
        e2.task_deadlines[other] *= 0.5
        e2.battery[other] *= 0.1
        e2.sensor_pos[other] = (e2.sensor_pos[other] + 40.0) % env.cfg.area_m
        pert = pol().act(e2, obs, np.random.default_rng(0))
        for n in range(env.cfg.n_sensors):
            if n != other:
                assert pert[n] == base[n], (other, n)


def test_dec_opp_paced_budget_behaviour():
    env = v32(budget=1e3)  # huge budget: never binds -> offloadable tasks are offloaded at reduced power
    obs, _ = env.reset(seed=4)
    acts = DecOpportunisticPaced().act(Guard(env), obs, np.random.default_rng(0))
    t_loc = env.task_sizes * env.cfg.c_cyc / env.cfg.f_sensor_hz
    assert any(a.target > 0 and a.power_frac > 0 for a in acts)
    env0 = v32(budget=1e-9)  # nothing is affordable: every action is a skip (power 0) or local-infeasible skip
    obs, _ = env0.reset(seed=4)
    acts0 = DecOpportunisticPaced().act(Guard(env0), obs, np.random.default_rng(0))
    assert all(a.power_frac == 0.0 for a in acts0)
    assert t_loc.shape == (8,)


def test_dec_opp_paced_never_plans_more_than_battery():
    for seed in range(4):
        env = v32()
        obs, _ = env.reset(seed=seed)
        p = DecOpportunisticPaced()
        for _ in range(env.cfg.n_slots):
            obs, _, _, _, info = env.step(p.act(env, obs, np.random.default_rng(0)))
            assert all(o.fail_reason != "energy" or o.mode == "offload" for o in info["outcomes"])


def test_dec_opportunistic_tiny_slack_no_overflow():
    """P-035: D - p_n tiny but positive made 2 ** (R_req / B) overflow (Python float pow raised OverflowError)."""
    import numpy as np

    from uavmec.baselines.policies import DecOpportunisticPaced
    from uavmec.config import load_config
    from uavmec.env.lin_env import LinMECEnv

    cfg = load_config("configs/lin2025_v3_2e_eta005_rho16.yaml")
    env = LinMECEnv(cfg, sic=True, mode="POS")
    obs, _ = env.reset(seed=2000)
    proc = env.task_sizes[0] * cfg.c_cyc / cfg.uav_compute_hz
    env.task_deadlines[0] = proc + 1e-12  # slack 1 ps: R_req ~ C / 1e-12, far beyond any rate
    acts = DecOpportunisticPaced().act(env, obs, np.random.default_rng(0))
    assert acts[0].power_frac == 0.0 or acts[0].target == 0  # not offloaded
