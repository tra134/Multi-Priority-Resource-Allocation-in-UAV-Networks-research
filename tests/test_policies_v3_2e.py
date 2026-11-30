"""MyopicGreedy and BudgetPaced (docs/extension_design.md Section 11.4)."""

from pathlib import Path

import numpy as np
import pytest

from uavmec.baselines.policies import POLICIES, BudgetPaced, InformedEDFGreedy, MyopicGreedy
from uavmec.config import load_config
from uavmec.env.lin_env import LinMECEnv

ROOT = Path(__file__).resolve().parents[1]
V32E = ROOT / "configs" / "lin2025_v3_2e.yaml"
V31 = ROOT / "configs" / "lin2025_v3_1.yaml"
CPU = 1e10


def make(budget, hz=CPU, rho_cfg=V32E):
    return LinMECEnv(load_config(rho_cfg, uav_compute_hz=hz, sensor_energy_budget_j=budget))


def test_registered():
    assert POLICIES["MyopicGreedy"] is MyopicGreedy and POLICIES["BudgetPaced"] is BudgetPaced


@pytest.mark.parametrize("pol", [MyopicGreedy, BudgetPaced])
def test_guards(pol):
    env = LinMECEnv(load_config(V31, uav_compute_hz=CPU))  # no budget
    obs, _ = env.reset(seed=1)
    with pytest.raises(ValueError):
        pol().act(env, obs, np.random.default_rng(0))
    env = LinMECEnv(load_config(V31, uav_load_obs=False))  # neither
    obs, _ = env.reset(seed=1)
    with pytest.raises(ValueError):
        pol().act(env, obs, np.random.default_rng(0))


def run(pol, budget, seed, hz=CPU):
    env = make(budget, hz)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(0)
    outs = []
    for _ in range(env.cfg.n_slots):
        before, gain = env.battery.copy(), env.channel_gain.copy()
        acts = pol.act(env, obs, rng)
        for a in acts:  # BudgetPaced: 0 <= power <= p_max
            assert 0.0 <= a.power_frac <= 1.0
        obs, _, _, _, info = env.step(acts)
        outs.append((before, gain, acts, info["outcomes"], env.cfg))
    return outs


@pytest.mark.parametrize("pol", [MyopicGreedy, BudgetPaced])
@pytest.mark.parametrize("budget", [0.05 * 0.196, 0.3 * 0.196])
def test_never_plans_more_energy_than_remaining(pol, budget):
    """Both policies plan with the interference-free rate (design 11.3/11.4). Local tasks therefore never fail
    for energy; an offload can fail for energy only when NOMA interference slowed it below the alone rate."""
    n_energy_fail = 0
    for seed in range(5):
        for before, gain, acts, outcomes, cfg in run(pol(), budget, seed):
            for n, o in enumerate(outcomes):
                assert o.energy_j <= before[n] + 1e-15
                if o.fail_reason == "energy":
                    n_energy_fail += 1
                    assert o.mode == "offload"
                    p = acts[n].power_frac * cfg.p_max_w
                    alone = cfg.subcarrier_bw_hz * np.log2(1.0 + gain[n, o.uav] * p / cfg.noise_w)
                    assert o.rate_bps < alone  # interference or a shared carrier, not a planning error
                if o.mode == "offload" and acts[n].power_frac == 0.0:
                    assert o.energy_j == 0.0 and not o.success
                    assert o.fail_reason != "energy"
                # planned alone-rate energy of a power > 0 offload is affordable
                if o.mode == "offload" and acts[n].power_frac > 0.0:
                    p = acts[n].power_frac * cfg.p_max_w
                    alone = cfg.subcarrier_bw_hz * np.log2(1.0 + gain[n, o.uav] * p / cfg.noise_w)
                    assert p * o.size_bits / alone <= before[n] + 1e-12
    assert n_energy_fail <= 10  # rare: only offloads slowed by interference


def test_myopic_equals_informed_with_huge_budget():
    env = make(1e9)
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(0)
        for _ in range(10):
            a = MyopicGreedy().act(env, obs, rng)
            b = InformedEDFGreedy().act(env, obs, rng)
            assert len(a) == len(b)
            for x, y in zip(a, b, strict=True):
                if (x.power_frac, x.bw_frac) == (0.0, 0.0) and x.target > 0:
                    # skipped task: the plan left it unserved (local fallback that fails)
                    assert y.target == 0
                else:
                    assert x == y
            obs, *_ = env.step(b)


def test_budget_paced_power_and_local_pacing():
    env = make(0.196)
    obs, _ = env.reset(seed=2)
    env.task_sizes = np.full(8, 1e6)
    env.task_deadlines = np.full(8, 0.03)  # local 24.5 ms ok; offload needs R_req = max(R_0, C / (D - p_n))
    env.channel_gain = np.full((8, 2), 1e-8)
    acts = BudgetPaced().act(env, obs, np.random.default_rng(0))
    assert all(0.0 <= a.power_frac <= 1.0 for a in acts)
    off = [a for a in acts if a.target > 0 and a.power_frac > 0.0]
    assert off and all(a.power_frac < 1.0 for a in off)  # margin 2 over p_min, below p_max here
    # eL = 24.5 mJ; pacing allowance 2 E / (H - t) = 39.2 mJ at t = 0 -> a rejected task may go local
    rej = [a for a in acts if a.target == 0 and a.bw_frac == 0.0]
    assert len(off) + len(rej) == 8
    # little energy left: allowance 2 * 0.001 / 10 < eL, so nothing goes local and unaccepted tasks are skipped
    env.battery = np.full(8, 0.001)
    acts = BudgetPaced().act(env, obs, np.random.default_rng(0))
    assert not any(a.target == 0 for a in acts)
    # skip = nearest UAV with power 0
    assert all(a.power_frac == 0.0 for a in acts if a.target > 0 and a.bw_frac == 0.0)


def test_myopic_switches_when_energy_short():
    env = make(0.196)
    obs, _ = env.reset(seed=2)
    env.task_sizes = np.full(8, 1e5)
    env.task_deadlines = np.full(8, 0.05)  # locally feasible, eL = 2.45 mJ
    env.battery = np.full(8, 0.001)  # cannot compute locally; offload at full power costs far less
    acts = MyopicGreedy().act(env, obs, np.random.default_rng(0))
    assert all(a.target > 0 and a.power_frac == 1.0 for a in acts)
    env.battery = np.full(8, 1e-9)  # cannot afford anything: all skipped (power 0)
    acts = MyopicGreedy().act(env, obs, np.random.default_rng(0))
    assert all(a.target > 0 and a.power_frac == 0.0 for a in acts)
