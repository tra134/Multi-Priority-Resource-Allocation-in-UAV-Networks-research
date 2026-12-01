"""PD-ES-MAPPO invariants (docs/extension_design.md Section 13, spec Section 17). Written before the implementation.

Interface under test (design 13.5): uavmec.agents.pd_es with ALPHA_MAX, remaining_slots, energy_cap, EnergyShield,
DualVariable, shaped_reward, actor_input_dim, actor_observation.
"""

import numpy as np
import pytest

from uavmec.agents import pd_es  # fails until the module exists (expected in D0)
from uavmec.config import load_config
from uavmec.env.lin_env import LinMECEnv
from uavmec.env.types import SensorAction

CFG = "configs/lin2025_v3_2e_eta005_rho16.yaml"
TOL_J = 1e-6  # one microjoule


def make_env():
    return LinMECEnv(load_config(CFG), sic=True, mode="POS")


def random_action(rng, k_uavs, m_sub):
    target = int(rng.integers(0, k_uavs + 1))
    return SensorAction(target, int(rng.integers(0, m_sub)), float(rng.uniform()), float(rng.uniform()))


def test_constants_and_cap_formula():
    assert pd_es.ALPHA_MAX == 2.5
    assert pd_es.energy_cap(0.01, 4, 1.0) == pytest.approx(min(0.01, 1.0 * 0.01 / 4))
    assert pd_es.energy_cap(0.01, 1, 2.0) == pytest.approx(0.01)  # never above the remaining energy
    assert pd_es.energy_cap(0.01, 5, 9.0) == pytest.approx(min(0.01, 2.5 * 0.01 / 5))  # alpha clipped to alpha_max
    assert pd_es.energy_cap(0.01, 5, -1.0) == 0.0  # alpha clipped to 0
    assert pd_es.energy_cap(0.0, 3, 2.0) == 0.0


def test_remaining_slots():
    env = make_env()
    env.reset(seed=1000)
    assert pd_es.remaining_slots(env) == env.cfg.n_slots
    env.step([SensorAction(1, 0, 0.0, 0.0)] * env.cfg.n_sensors)
    assert pd_es.remaining_slots(env) == env.cfg.n_slots - 1


@pytest.mark.parametrize("seed", [1000, 1001, 1002, 1003, 1004])
def test_shield_estimate_within_cap_and_cycle_within_budget(seed):
    """G1: estimate <= cap <= E; G3: alone on its carrier -> realised <= cap; G4: cycle total <= E_budget."""
    env = make_env()
    shield = pd_es.EnergyShield(env.cfg)
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    budget = env.cfg.sensor_energy_budget_j
    start = env.battery.copy()
    while True:
        E = env.battery.copy()
        R = pd_es.remaining_slots(env)
        alphas = rng.uniform(0.0, pd_es.ALPHA_MAX, size=env.cfg.n_sensors)
        acts = [shield.project(env, i, random_action(rng, env.cfg.n_uavs, env.cfg.n_subcarriers), alphas[i])
                for i in range(env.cfg.n_sensors)]
        caps = [pd_es.energy_cap(E[i], R, alphas[i]) for i in range(env.cfg.n_sensors)]
        for i, a in enumerate(acts):
            assert shield.estimate(env, i, a) <= caps[i] + TOL_J
            assert caps[i] <= E[i] + TOL_J
        groups = {}
        for i, a in enumerate(acts):
            if a.target > 0 and a.power_frac > 0:
                groups.setdefault((a.target, a.subcarrier), []).append(i)
        obs, _r, _t, trunc, _info = env.step(acts)
        spent = E - env.battery
        for members in groups.values():
            if len(members) == 1:  # no co-channel interference: realised == estimate
                i = members[0]
                assert spent[i] <= caps[i] + TOL_J
        if trunc:
            break
    assert np.all(start - env.battery <= budget + TOL_J)


def test_zero_energy_forces_zero_cost_action():
    env = make_env()
    shield = pd_es.EnergyShield(env.cfg)
    env.reset(seed=1000)
    env.battery[:] = 0.0
    acts = [shield.project(env, i, SensorAction(0, 0, 0.0, 0.0) if i % 2 else SensorAction(1, 0, 1.0, 1.0), 2.0)
            for i in range(env.cfg.n_sensors)]
    for i, a in enumerate(acts):
        assert a.target > 0 and a.power_frac == 0.0  # defer: offload with power 0, never local
        assert shield.estimate(env, i, a) == 0.0
    env.step(acts)
    assert np.all(env.battery == 0.0)


def test_alpha_zero_blocks_spending():
    env = make_env()
    shield = pd_es.EnergyShield(env.cfg)
    env.reset(seed=1001)
    before = env.battery.copy()
    rng = np.random.default_rng(0)
    acts = [shield.project(env, i, random_action(rng, env.cfg.n_uavs, env.cfg.n_subcarriers), 0.0)
            for i in range(env.cfg.n_sensors)]
    assert all(a.power_frac == 0.0 and a.target > 0 for a in acts)
    env.step(acts)
    assert np.array_equal(env.battery, before)


def test_dual_variable_never_negative():
    lam = pd_es.DualVariable(eta=0.5, lam0=0.0)
    for observed, target in [(0.0, 1.0), (0.0, 5.0), (2.0, 1.0), (0.0, 10.0), (3.0, 0.5), (0.0, 100.0)]:
        lam.update(observed, target)
        assert lam.value >= 0.0
    assert pd_es.DualVariable(eta=0.1, lam0=0.0).update(0.0, 1.0) == 0.0
    d = pd_es.DualVariable(eta=0.1, lam0=0.0)
    assert d.update(2.0, 1.0) == pytest.approx(0.1)


def test_shaped_reward_reduces_to_env_reward():
    assert pd_es.shaped_reward(3.0, e=0.001, ebar=0.002, budget=0.01, H=10, lam=5.0, beta=1.0,
                               depleted_early=False) == pytest.approx(3.0)  # no overspend, no depletion
    assert pd_es.shaped_reward(-1.0, e=0.004, ebar=0.002, budget=0.01, H=10, lam=0.0, beta=0.0,
                               depleted_early=True) == pytest.approx(-1.0)
    r = pd_es.shaped_reward(3.0, e=0.004, ebar=0.002, budget=0.01, H=10, lam=2.0, beta=0.5, depleted_early=True)
    assert r == pytest.approx(3.0 - 2.0 * (0.002 / 0.001) - 0.5)


def test_observation_parity():
    env = make_env()
    obs, _ = env.reset(seed=1000)
    assert pd_es.actor_input_dim(env) == env.obs_dim == 20
    out = pd_es.actor_observation(env, obs)
    assert len(out) == len(obs)
    for a, b in zip(out, obs, strict=True):
        assert np.array_equal(a, b) and a.shape == (env.obs_dim,)
