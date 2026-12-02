"""G-F2.2 probe (spec 19.4b (f)): default directive and one random valid directive per slot (the _RandomDirected
rule of 18.7, scripts/e1_gate.py), rng = default_rng(episode seed), set as learner.directive. Zero G-E4 violations."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml

from uavmec.config import load_config
from uavmec.env.lin_env import LinMECEnv

ROOT = Path(__file__).resolve().parents[1]
CFG33 = ROOT / "configs" / "lin2025_v3_3.yaml"


def _env():
    return LinMECEnv(load_config(CFG33), sic=True, mode="POS")


def _gru(env, seed=0):
    from uavmec.agents.factory import make_learner

    return make_learner("fast_loop_gru", env, yaml.safe_load((ROOT / "configs" / "train_f2.yaml").read_text()),
                        False, seed)


def test_random_directive_follows_the_e1_rule():
    from uavmec.control.f2_probe import random_directive

    spec = importlib.util.spec_from_file_location("e1g", ROOT / "scripts" / "e1_gate.py")
    e1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e1)

    class Env:
        def __init__(self, cfg):
            self.cfg, self.got = cfg, []

        def set_directive(self, d):
            self.got.append(d)

    cfg = load_config(CFG33)
    for seed in (2000, 2001):
        env, rng1, rng2 = Env(cfg), np.random.default_rng(seed), np.random.default_rng(seed)
        pol = e1._RandomDirected(cfg)
        n = cfg.n_sensors
        obs = [np.zeros(3)] * n

        # only the directive draws matter here: the shield and the base policy are stubbed
        pol.shield.project = lambda env_, i, a, alpha, d: a
        pol.base.act = lambda env_, obs_, rng_, n=n: [None] * n
        pol.act(env, obs, rng1)
        mine = random_directive(rng2, cfg.n_subcarriers)
        assert env.got[0] == mine
        assert 0 <= len(mine.reserved_subcarriers) <= cfg.n_subcarriers - 1 and mine.ttl_slots == 1
        assert all(0.0 <= a <= 2.5 for a in mine.alpha_cap)


@pytest.mark.parametrize("mode", ["default", "random"])
def test_zero_g_e4_violations_on_validation_episodes(mode):
    from uavmec.control.f2_probe import safety_probe

    env = _env()
    lrn = _gru(env, seed=1)
    res = safety_probe(env, lrn, (2000, 2001), mode)
    assert res["violations"] == 0 and res["n_slots"] == 20 and res["mode"] == mode
    if mode == "random":
        assert res["n_directive_slots"] == 20


# ----------------------------------------------------------------------------- the probe itself counts violations
class _Stub:
    """Learner stub: every sensor offloads to UAV 0 on subcarrier t % M with a given power fraction."""

    def __init__(self, env, power, tiny_battery=False):
        self.env, self.power, self.tiny = env, power, tiny_battery
        self.last_alphas = np.ones(env.n_agents)
        self.directive, self.seen = None, []

    def uncertainty(self, state):
        if self.tiny:
            self.env.battery[:] = 1e-12  # the energy cap of every sensor is now (almost) zero
        return 0.0

    def act(self, obs, state, explore):
        from uavmec.env.types import SensorAction

        self.seen.append(self.directive)
        sub = (self.env.t) % self.env.cfg.n_subcarriers
        return [SensorAction(1, sub, self.power, 1.0) for _ in range(self.env.n_agents)]


def test_probe_counts_energy_cap_violations():
    from uavmec.control.f2_probe import safety_probe

    env = _env()
    res = safety_probe(env, _Stub(env, 1.0, tiny_battery=True), (2000,), "default")
    assert res["violations"] > 0
    env = _env()
    assert safety_probe(env, _Stub(env, 0.0), (2000,), "default")["violations"] == 0  # zero power: nothing to flag


def test_probe_counts_reserved_subcarrier_violations():
    from uavmec.control.f2_probe import safety_probe

    env = _env()
    assert safety_probe(env, _Stub(env, 0.0), (2000, 2001, 2002), "default")["violations"] == 0
    env = _env()
    res = safety_probe(env, _Stub(env, 0.0), (2000, 2001, 2002), "random")
    assert res["violations"] >= 1  # non-Emergency offloads on reserved carriers are flagged (power 0: no energy term)


def test_probe_directive_sequence_is_the_rule_with_default_rng_of_the_seed():
    from uavmec.control.f2_probe import random_directive, safety_probe

    env = _env()
    cfg = env.cfg
    for seed in (2000, 2003):
        stub = _Stub(env, 0.0)
        safety_probe(env, stub, (seed,), "random")
        rng = np.random.default_rng(seed)
        assert stub.seen == [random_directive(rng, cfg.n_subcarriers) for _ in range(cfg.n_slots)]
        rng1 = np.random.default_rng(seed + 1)
        assert stub.seen != [random_directive(rng1, cfg.n_subcarriers) for _ in range(cfg.n_slots)]
