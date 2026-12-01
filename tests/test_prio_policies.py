"""Multi-priority heuristics and the S5 fault injector (design 14.6, 14.7; spec 18.3). Written before the code."""

import numpy as np
import pytest

from uavmec.agents import pd_es
from uavmec.baselines import policies as P
from uavmec.config import load_config
from uavmec.env.lin_env import LinMECEnv

CFG33 = "configs/lin2025_v3_3.yaml"


def env33(**ov):
    return LinMECEnv(load_config(CFG33, **ov), sic=True, mode="POS")


def _episode_actions(e, pol, seed):
    obs, _ = e.reset(seed=seed)
    rng = np.random.default_rng(seed)
    out = []
    while True:
        acts = pol.act(e, obs, rng)
        out.append((e.t, e.battery.copy(), e.task_classes.copy(), acts))
        obs, _r, _t, trunc, _i = e.step(acts)
        if trunc:
            return out


@pytest.mark.parametrize("seed", [1000, 1001])
def test_dec_prio_with_s1_equals_dec_opportunistic(seed):
    a = _episode_actions(env33(), P.DecOpportunisticPacedPrio(2.0, 2.0, 1.0), seed)
    b = _episode_actions(env33(), P.DecOpportunisticPaced(2.0, 2.0), seed)
    assert [x[3] for x in a] == [x[3] for x in b]


@pytest.mark.parametrize("seed", [1000, 1001])
def test_central_prio_edf_s1_equals_opportunistic_paced(seed):
    a = _episode_actions(env33(), P.OpportunisticPacedPrio(1.5, 2.0, 1.0, order="edf"), seed)
    b = _episode_actions(env33(), P.OpportunisticPaced(1.5, 2.0), seed)
    assert [x[3] for x in a] == [x[3] for x in b]


@pytest.mark.parametrize("pol", [P.DecOpportunisticPacedPrio(2.0, 2.0, 3.0),
                                 P.OpportunisticPacedPrio(1.5, 2.0, 3.0, order="class")])
def test_class_allowance_respected(pol):
    """Every spending action of a class-c task costs (interference-free estimate) <= k / s^c * E / (H - t)."""
    e = env33()
    shield = pd_es.EnergyShield(e.cfg)
    for seed in (1000, 1002):
        obs, _ = e.reset(seed=seed)
        rng = np.random.default_rng(seed)
        while True:
            acts = pol.act(e, obs, rng)
            left = e.cfg.n_slots - e.t
            for i, x in enumerate(acts):
                c = int(e.task_classes[i])
                assert shield.estimate(e, i, x) <= pol.pacing / pol.s ** c * e.battery[i] / left + 1e-12
            obs, _r, _t, trunc, _i = e.step(acts)
            if trunc:
                break


def test_dec_prio_is_decentralised():
    """Sensor n's action does not change when other sensors' tasks or classes change."""
    e = env33()
    pol = P.DecOpportunisticPacedPrio(2.0, 2.0, 2.0)
    obs, _ = e.reset(seed=1003)
    rng = np.random.default_rng(0)
    base = pol.act(e, obs, rng)
    e.task_classes[1:] = 2 - e.task_classes[1:]
    e.task_sizes[1:] = e.task_sizes[1:][::-1].copy()
    assert pol.act(e, obs, rng)[0] == base[0]


@pytest.mark.parametrize("scen", [None, "emergency_surge", "cpu_drop", "load_concentration"])
def test_prio_policies_run_in_every_scenario(scen):
    e = env33(ood_scenario=scen)
    for pol in (P.DecOpportunisticPacedPrio(2.0, 2.0, 2.0), P.OpportunisticPacedPrio(1.5, 2.0, 2.0, order="class")):
        assert len(_episode_actions(e, pol, 1004)) == e.cfg.n_slots


def test_central_prio_uses_current_cpu_rate():
    """Informed centralised heuristic: under the CPU drop it plans with env.uav_compute_hz_now."""
    e = env33(ood_scenario="cpu_drop")
    _o, info = e.reset(seed=1005)
    for _ in range(info["ood"]["start"]):
        e.step(P.LocalComputing().act(e, _o, None))
    proc = P.OpportunisticPacedPrio(1.5, 2.0, 2.0)._proc(e)
    assert proc.shape == (8, 2)
    assert np.allclose(proc[:, info["ood"]["uav"]], 2.0 * proc[:, 1 - info["ood"]["uav"]])


def test_fault_injector_adds_latency_and_invalid_answers():
    from uavmec.control.arbiter import FaultInjector, MockLLMClient

    inj = FaultInjector(MockLLMClient(latency_s=0.5, invalid_rate=0.0, seed=0), extra_latency_s=2.0,
                        invalid_rate=1.0, seed=1)
    text, lat = inj.complete("x")
    assert lat == pytest.approx(2.5)
    import json

    with pytest.raises(ValueError):
        json.loads(text)


def test_fault_injector_timeout_rate():
    from uavmec.control.arbiter import FaultInjector, MockLLMClient

    inj = FaultInjector(MockLLMClient(latency_s=0.5), timeout_rate=1.0, seed=0)
    assert inj.complete("x")[1] == pytest.approx(3.0)  # 0.5 + 2.5 s: a timeout for the runtime
    inj = FaultInjector(MockLLMClient(latency_s=0.5), timeout_rate=0.25, invalid_rate=0.25, seed=3)
    lats = [inj.complete("x")[1] for _ in range(400)]
    assert 0.18 < np.mean(np.array(lats) > 2.9) < 0.32
