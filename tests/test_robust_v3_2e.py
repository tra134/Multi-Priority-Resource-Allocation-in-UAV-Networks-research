"""Design 12: BudgetPaced(m, k), OpportunisticPaced(m, k) and the cheapest-success energy (active_slot_ratio)."""

import numpy as np
import pytest

from uavmec.baselines.policies import POLICIES, BudgetPaced, OpportunisticPaced
from uavmec.config import load_config
from uavmec.env.lin_env import LinMECEnv
from uavmec.eval.upper_bound import cheapest_success_energy

CFG = "configs/lin2025_v3_1_rho16.yaml"
E_REF = 0.195574077146875


def env_for(eta):
    return LinMECEnv(load_config(CFG, sensor_energy_budget_j=eta * E_REF), sic=True, mode="POS")


def run(env, pol, seed):
    obs, _ = env.reset(seed=seed)
    acts, rng = [], np.random.default_rng(seed)
    while True:
        a = pol.act(env, obs, rng)
        acts.append(a)
        obs, _r, _t, trunc, _info = env.step(a)
        if trunc:
            return acts


def test_default_budget_paced_unchanged():
    assert BudgetPaced().name == "BudgetPaced"
    assert POLICIES["BudgetPaced"]().name == "BudgetPaced"
    env = env_for(0.05)
    for s in range(1000, 1003):
        assert run(env, BudgetPaced(), s) == run(env, BudgetPaced(2.0, 2.0), s)


def test_variant_names_and_validation():
    assert BudgetPaced(1.5, 4).name == "BudgetPaced(m=1.5,k=4)"
    assert OpportunisticPaced(2, 2).name == "OpportunisticPaced(m=2,k=2)"
    assert "OpportunisticPaced" in POLICIES
    with pytest.raises(ValueError):
        BudgetPaced(0.9, 2)
    with pytest.raises(ValueError):
        BudgetPaced(2, 0)


def test_opportunistic_with_huge_k_equals_budget_paced():
    env = env_for(0.05)
    for s in range(1000, 1003):
        assert run(env, OpportunisticPaced(1.5, 1e9), s) == run(env, BudgetPaced(1.5, 1e9), s)


def test_opportunistic_gates_offloads():
    env = env_for(0.05)
    n_off_bp = sum(a.target > 0 and a.power_frac > 0 for acts in run(env, BudgetPaced(2, 1e-6), 1000) for a in acts)
    n_off_op = sum(a.target > 0 and a.power_frac > 0
                   for acts in run(env, OpportunisticPaced(2, 1e-6), 1000) for a in acts)
    assert n_off_bp > 0 and n_off_op == 0


def test_cheapest_success_energy():
    cfg = load_config(CFG)
    sizes = np.array([1e5, 1.5e6, 8e5])
    dl = np.array([0.05, 0.001, 0.03])
    gains = np.full((3, 2), 1e-9)
    e = cheapest_success_energy(cfg, sizes, dl, gains)
    e_loc = cfg.kappa * cfg.f_sensor_hz**2 * cfg.c_cyc * sizes
    assert e.shape == (3,)
    assert e[0] <= e_loc[0] + 1e-15  # locally feasible: at most eL
    assert np.isnan(e[1])  # 1.5 Mbit in 1 ms: no feasible option
    assert np.isfinite(e[2]) or np.isnan(e[2])
