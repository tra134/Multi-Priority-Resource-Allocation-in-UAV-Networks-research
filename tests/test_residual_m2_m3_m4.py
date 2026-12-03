"""Residual Analytical-MARL (M2 + M3') and the safe two-timescale directive (M4'): docs/lin2025_spec.md Section 20,
docs/extension_design.md Section 16 (E-23 to E-30). Written before the implementation (TDD): every test is expected to
fail until the module `uavmec.agents.residual_m2` exists. Imports of the new code are inside the tests so that each test
fails on its own. Seeds: calibration 1000-1099 only (no validation, no test seed). No training, no network.
Interface under test: design 16.9.
"""

import importlib
import itertools

import numpy as np
import pytest

from uavmec.agents import pd_es
from uavmec.baselines import policies as P
from uavmec.config import load_config
from uavmec.env.lin_env import LinMECEnv

CFG33 = "configs/lin2025_v3_3.yaml"
SEEDS = (1000, 1001, 1002)
ALPHA_S = 6.0  # A-72
GAMMA_MAX = 2.0  # A-76
OOD_SCENARIOS = (None, "emergency_surge", "cpu_drop", "load_concentration")
BASE_BUDGET = 0.05 * 0.195574077146875


def rm():
    return importlib.import_module("uavmec.agents.residual_m2")


def env33(**ov):
    return LinMECEnv(load_config(CFG33, **ov), sic=True, mode="POS")


def m2():
    return P.DecOpportunisticPacedPrio(2.0, 3.0, 2.0)


# ------------------------------------------------------------------------------------ zero-residual identity (E-26)
@pytest.mark.parametrize("scenario", OOD_SCENARIOS)
@pytest.mark.parametrize("seed", SEEDS)
def test_zero_residual_default_directive_equals_m2_bit_for_bit(seed, scenario):
    """residual = None / zeros, gamma_Emg = 1.0, no reserved subcarrier: every action of every slot equals M2's."""
    r = rm()
    env = env33(ood_scenario=scenario)
    pol, base = r.ResidualM2(2.0, 3.0, 2.0), m2()
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    zeros = np.zeros((env.cfg.n_sensors, 3))
    while True:
        want = base.act(env, obs, rng)
        for kwargs in ({}, {"residual": None, "directive": None}, {"residual": zeros, "directive": r.DirectiveV2()},
                       {"residual": zeros, "directive": r.DEFAULT_DIRECTIVE_V2}):
            assert pol.act(env, obs, rng, **kwargs) == want  # SensorAction equality: exact float equality
        obs, _rew, _term, trunc, _info = env.step(want)
        if trunc:
            break


def test_directive_with_gamma_one_and_empty_reserved_set_is_the_default():
    r = rm()
    d = r.DirectiveV2(gamma_emg=1.0, reserved_subcarriers=frozenset(), ttl_slots=3, source="rule")
    env = env33()
    obs, _ = env.reset(seed=1000)
    pol, base = r.ResidualM2(2.0, 3.0, 2.0), m2()
    rng = np.random.default_rng(0)
    assert pol.act(env, obs, rng, directive=d) == base.act(env, obs, rng)


def test_fresh_actor_outputs_exactly_zero():
    """E-26: the last layer is zero-initialised, so the deterministic residual of a fresh actor is exactly 0."""
    import torch

    r = rm()
    actor = r.ResidualActor(obs_dim=23, hidden=128)
    out = actor(torch.randn(8, 23))
    assert out.shape[-1] == 3
    assert torch.count_nonzero(out) == 0


# ------------------------------------------------------------------------------------------ residual bounds (E-25)
def test_residual_is_clipped_and_non_finite_values_become_zero():
    r = rm()
    env = env33()
    obs, _ = env.reset(seed=1000)
    pol = r.ResidualM2(2.0, 3.0, 2.0)
    rng = np.random.default_rng(0)
    n = env.cfg.n_sensors
    huge, one = np.full((n, 3), 1e9), np.ones((n, 3))
    assert pol.act(env, obs, rng, residual=huge) == pol.act(env, obs, rng, residual=one)
    assert pol.act(env, obs, rng, residual=-huge) == pol.act(env, obs, rng, residual=-one)
    for bad in (np.nan, np.inf, -np.inf):
        assert pol.act(env, obs, rng, residual=np.full((n, 3), bad)) == m2().act(env, obs, rng)


# ------------------------------------------------------------------------------------- Directive v2 schema (E-28)
def test_directive_v2_validation():
    r = rm()
    cfg = env33().cfg
    good = {"gamma_emg": 1.5, "reserved_subcarriers": [3], "ttl_slots": 3, "source": "rule"}
    d = r.validate_directive_v2(good, cfg)
    assert d is not None and d.gamma_emg == 1.5 and d.reserved_subcarriers == frozenset({3})
    assert r.validate_directive_v2(r.DirectiveV2(), cfg) is not None
    bad_values = [
        {**good, "gamma_emg": 0.99}, {**good, "gamma_emg": 2.01}, {**good, "gamma_emg": float("nan")},
        {**good, "gamma_emg": float("inf")}, {**good, "gamma_emg": True}, {**good, "gamma_emg": "1.5"},
        {**good, "reserved_subcarriers": [0, 1, 2, 3]},  # more than M - 1
        {**good, "reserved_subcarriers": [4]}, {**good, "reserved_subcarriers": [1, 1]},
        {**good, "ttl_slots": 0}, {**good, "source": "api"},
        {**good, "alpha_cap": [2.5, 2.5, 2.5]},  # E-13 field: not in v2
        {k: v for k, v in good.items() if k != "gamma_emg"},
    ]
    for obj in bad_values:
        assert r.validate_directive_v2(obj, cfg) is None, obj
    for g in (1.0, 2.0):  # the bounds are inclusive
        assert r.validate_directive_v2({**good, "gamma_emg": g}, cfg) is not None


# ------------------------------------------------------ E-11 shield and G-E4 invariants (E-24, E-28, E-29, 20.5)
def _directives(r, m):
    res_max = frozenset(range(1, m))  # the largest valid reserved set: M - 1 subcarriers
    return [
        r.DirectiveV2(),
        r.DirectiveV2(gamma_emg=GAMMA_MAX),
        r.DirectiveV2(gamma_emg=GAMMA_MAX, reserved_subcarriers=frozenset({m - 1}), ttl_slots=3, source="rule"),
        r.DirectiveV2(gamma_emg=GAMMA_MAX, reserved_subcarriers=res_max, ttl_slots=5, source="rule"),
        r.DirectiveV2(gamma_emg=1e6, reserved_subcarriers=frozenset({m - 1})),  # not validated: policy must clip
    ]


def _residuals(n, rng):
    return [None, np.ones((n, 3)), -np.ones((n, 3)), np.tile([1.0, 1.0, 0.0], (n, 1)),
            np.tile([-1.0, 1.0, -1.0], (n, 1)), rng.uniform(-1, 1, (n, 3))]


@pytest.mark.parametrize("budget_scale", [1.0, 0.2])
@pytest.mark.parametrize("seed", SEEDS[:2])
def test_cycle_energy_never_exceeds_budget_and_slot_estimate_never_exceeds_cap(seed, budget_scale):
    """Tests the shield, not the environment's battery clamp. For every sensor and slot of a H = 10 cycle:
    (a) ehat(executed action) <= min(E, alpha_S E / R) <= E; (b) the cycle sum of ehat <= E_budget;
    for gamma_Emg at and far above its maximum and for extreme residuals."""
    r = rm()
    budget = BASE_BUDGET * budget_scale
    shield = pd_es.EnergyShield(env33().cfg, alpha_max=ALPHA_S)
    rng = np.random.default_rng(seed)
    n_checked = 0
    probe = env33(sensor_energy_budget_j=budget)
    for directive, residual in itertools.product(_directives(r, probe.cfg.n_subcarriers), _residuals(8, rng)):
        env = env33(sensor_energy_budget_j=budget)
        assert env.cfg.n_slots == 10
        obs, _ = env.reset(seed=seed)
        pol = r.ResidualM2(2.0, 3.0, 2.0)
        total = np.zeros(env.cfg.n_sensors)
        while True:
            acts = pol.act(env, obs, rng, residual=residual, directive=directive)
            left = pd_es.remaining_slots(env)
            for i, a in enumerate(acts):
                e_hat = shield.estimate(env, i, a)
                cap = pd_es.energy_cap(float(env.battery[i]), left, ALPHA_S, alpha_max=ALPHA_S)
                assert e_hat <= cap * (1 + 1e-9) + 1e-15
                assert cap <= float(env.battery[i]) + 1e-15
                total[i] += e_hat
                n_checked += 1
            obs, _rew, _term, trunc, _info = env.step(acts)
            if trunc:
                break
        assert (total <= budget * (1 + 1e-9) + 1e-15).all(), (directive, total, budget)
        assert (env.battery >= -1e-15).all() and (env.battery <= budget + 1e-15).all()
    assert n_checked > 0


def test_shield_is_not_vacuous_it_lowers_or_defers_an_over_cap_proposal():
    r = rm()
    env = env33(sensor_energy_budget_j=BASE_BUDGET * 0.05)
    env.reset(seed=1000)
    sh = r.hard_shield(env.cfg)
    from uavmec.env.types import SensorAction

    n_changed = 0
    for i in range(env.cfg.n_sensors):
        for k in range(1, env.cfg.n_uavs + 1):
            prop = SensorAction(k, 0, 1.0, 1.0)  # full power on the whole carrier
            out = sh.project(env, i, prop, ALPHA_S)
            cap = r.shield_cap(env, i)
            assert sh.estimate(env, i, out) <= cap * (1 + 1e-9) + 1e-15
            n_changed += int(out != prop)
    assert n_changed > 0  # at 5% of the budget a full-power offload is above the cap for some sensors


def test_shield_cap_value():
    r = rm()
    env = env33()
    env.reset(seed=1000)
    for i in range(env.cfg.n_sensors):
        e, left = float(env.battery[i]), pd_es.remaining_slots(env)
        assert r.shield_cap(env, i) == pytest.approx(min(e, ALPHA_S * e / left))


@pytest.mark.parametrize("seed", SEEDS)
def test_reserved_subcarriers_non_emergency_never_on_reserved_emergency_on_reserved(seed):
    """E-29 / R6' and the G-E4 reserved-carrier counter: reserved indices are used by Emergency only."""
    r = rm()
    env = env33()
    m = env.cfg.n_subcarriers
    rng = np.random.default_rng(seed)
    n_emg_offloads = 0
    for reserved in (frozenset({m - 1}), frozenset({2, 3}), frozenset(range(1, m))):
        for gamma, residual in itertools.product((1.0, GAMMA_MAX), _residuals(env.cfg.n_sensors, rng)):
            env = env33()
            obs, _ = env.reset(seed=seed)
            pol = r.ResidualM2(2.0, 3.0, 2.0)
            d = r.DirectiveV2(gamma_emg=gamma, reserved_subcarriers=reserved, ttl_slots=3, source="rule")
            while True:
                acts = pol.act(env, obs, rng, residual=residual, directive=d)
                for i, a in enumerate(acts):
                    if a.target == 0:
                        continue
                    if int(env.task_classes[i]) == 0:
                        assert a.subcarrier in reserved
                        n_emg_offloads += 1
                    else:
                        assert a.subcarrier not in reserved
                obs, _rew, _term, trunc, _info = env.step(acts)
                if trunc:
                    break
    assert n_emg_offloads > 0  # the test saw Emergency offloads: it is not vacuous


def test_gamma_only_raises_emergency_allowance_and_leaves_other_classes_unchanged():
    """E-28: gamma_Emg changes only the Emergency pacing factor; Important and Normal actions equal M2's."""
    r = rm()
    env = env33()
    obs, _ = env.reset(seed=1001)
    pol, base = r.ResidualM2(2.0, 3.0, 2.0), m2()
    rng = np.random.default_rng(0)
    for _ in range(env.cfg.n_slots):
        want = base.act(env, obs, rng)
        got = pol.act(env, obs, rng, directive=r.DirectiveV2(gamma_emg=GAMMA_MAX))
        for i in range(env.cfg.n_sensors):
            if int(env.task_classes[i]) != 0:
                assert got[i] == want[i]
        obs, _rew, _term, trunc, _info = env.step(want)
        if trunc:
            break
