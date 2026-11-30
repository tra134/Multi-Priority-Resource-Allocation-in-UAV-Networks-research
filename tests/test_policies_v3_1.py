"""LoadAwareGreedy, InformedEDFGreedy and UB-0 domination (docs/lin2025_spec.md Section 15.3, 15.7)."""

import numpy as np

from uavmec.baselines.policies import POLICIES, InformedEDFGreedy, LoadAwareGreedy
from uavmec.config import load_config
from uavmec.env.lin_env import LinMECEnv
from uavmec.eval.upper_bound import ub0_slot

V31 = "configs/lin2025_v3_1.yaml"
NAMES = ["LocalComputing", "RandomPolicy", "NearestUAVFullPower", "GreedyLocalOrOffload",
         "LoadAwareGreedy", "InformedEDFGreedy"]


def test_registered():
    assert "LoadAwareGreedy" in POLICIES and "InformedEDFGreedy" in POLICIES


def test_load_aware_prefers_unloaded_uav():
    env = LinMECEnv(load_config(V31, uav_compute_hz=1e10))
    obs, _ = env.reset(seed=3)
    env.task_sizes = np.full(8, 1.5e6)
    env.task_deadlines = np.full(8, 0.02)  # local infeasible (36.75 ms)
    env.sensor_pos[:] = env.uav_pos[0]  # equal-ish distances: load decides
    env.sensor_pos[:] = (env.uav_pos[0] + env.uav_pos[1]) / 2
    env.prev_uav_arrivals = np.array([8, 0])
    env.prev_uav_missed = np.array([4, 0])
    acts = LoadAwareGreedy().act(env, obs, np.random.default_rng(0))
    assert all(a.target == 2 for a in acts)
    assert [a.subcarrier for a in acts] == [n % 4 for n in range(8)]
    assert all(a.power_frac == 1.0 and a.bw_frac == 1.0 for a in acts)


def test_load_aware_local_when_feasible():
    env = LinMECEnv(load_config(V31, uav_compute_hz=1e10))
    obs, _ = env.reset(seed=3)
    env.task_sizes = np.full(8, 1e5)
    env.task_deadlines = np.full(8, 0.05)
    acts = LoadAwareGreedy().act(env, obs, np.random.default_rng(0))
    assert all(a.target == 0 for a in acts)


def test_informed_keeps_local_and_respects_capacity():
    env = LinMECEnv(load_config(V31, uav_compute_hz=2.45e9))
    obs, _ = env.reset(seed=4)
    env.task_sizes = np.full(8, 1e6)
    env.task_deadlines = np.full(8, 0.024)  # local 24.5 ms infeasible; p = 10 ms: at most 2 per UAV
    env.channel_gain = np.full((8, 2), 1e-8)
    acts = InformedEDFGreedy().act(env, obs, np.random.default_rng(0))
    per = [sum(a.target == k for a in acts) for k in (1, 2)]
    assert per == [2, 2] and sum(a.target == 0 for a in acts) == 4


def test_informed_beats_or_ties_nearest_in_overload():
    env = LinMECEnv(load_config(V31, uav_compute_hz=3e9))
    tot = {}
    for name in ("NearestUAVFullPower", "InformedEDFGreedy"):
        pol = POLICIES[name]()
        s = 0
        for seed in range(2000, 2006):
            obs, _ = env.reset(seed=seed)
            rng = np.random.default_rng(seed)
            while True:
                obs, _r, _t, trunc, info = env.step(pol.act(env, obs, rng))
                s += sum(o.success for o in info["outcomes"])
                if trunc:
                    break
        tot[name] = s
    assert tot["InformedEDFGreedy"] >= tot["NearestUAVFullPower"]


def test_ub0_dominates_every_policy_per_slot():
    for f_c in (2e9, 8e9):
        env = LinMECEnv(load_config(V31, uav_compute_hz=f_c))
        for name in NAMES:
            pol = POLICIES[name]()
            for seed in (2000, 2001, 2002):
                obs, _ = env.reset(seed=seed)
                rng = np.random.default_rng(seed)
                while True:
                    ub = ub0_slot(env)
                    obs, _r, _t, trunc, info = env.step(pol.act(env, obs, rng))
                    assert sum(o.success for o in info["outcomes"]) <= ub, (name, f_c, seed)
                    if trunc:
                        break
