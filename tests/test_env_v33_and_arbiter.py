"""env-v3.3 (priority classes), UB-H-prio and the two-timescale control (design Section 14, spec Section 18).

Written before the implementation (stage E0): every test is expected to fail until E1. Imports of the new code are
inside the tests so that each test fails on its own. Seeds: calibration 1000-1099 only (debugging); no validation or
test seed is used here.
Interface under test: design 14.10.
"""

import importlib
import json

import numpy as np
import pytest

from uavmec.config import load_config
from uavmec.env.lin_env import LinMECEnv
from uavmec.env.types import SensorAction, TaskOutcome

CFG33 = "configs/lin2025_v3_3.yaml"
CFG32E = "configs/lin2025_v3_2e_eta005_rho16.yaml"
W = (3.0, 2.0, 1.0)  # E-7
BANDS = ((0.005, 0.015), (0.015, 0.030), (0.030, 0.050))  # E-6
TOL_J = 1e-6
OOD = ("emergency_surge", "cpu_drop", "load_concentration")  # E-16


def arb():
    return importlib.import_module("uavmec.control.arbiter")


def ub():
    return importlib.import_module("uavmec.eval.upper_bound")


def env33(**ov):
    return LinMECEnv(load_config(CFG33, **ov), sic=True, mode="POS")


def defer_all(env):
    return [SensorAction(1, 0, 0.0, 0.0)] * env.cfg.n_sensors


def random_action(rng, k_uavs, m_sub):
    return SensorAction(int(rng.integers(0, k_uavs + 1)), int(rng.integers(0, m_sub)), float(rng.uniform()),
                        float(rng.uniform()))


def random_directive(a, rng, m_sub=4):
    n_res = int(rng.integers(0, m_sub))  # at most M - 1 reserved
    res = frozenset(int(x) for x in rng.choice(m_sub, size=n_res, replace=False))
    return a.Directive(alpha_cap=tuple(float(x) for x in rng.uniform(0.0, 2.5, 3)), reserved_subcarriers=res,
                       class_first=bool(rng.integers(2)), ttl_slots=int(rng.integers(1, 5)), source="rule")


# ================================================================================================ env-v3.3 (14.1)
def test_v33_config_and_dimensions():
    e = env33()
    c = e.cfg
    assert c.priority_classes is True
    assert tuple(c.class_weights) == W and tuple(c.class_shares) == (0.2, 0.3, 0.5)
    assert tuple(tuple(b) for b in c.class_deadline_bands_s) == BANDS
    assert e.obs_dim == 23 and e.state_dim == 86
    obs, _ = e.reset(seed=1000)
    for i, o in enumerate(obs):
        onehot = o[6:9]
        assert onehot.sum() == 1.0 and int(np.argmax(onehot)) == int(e.task_classes[i])


def test_priority_classes_require_energy_budget():
    with pytest.raises(ValueError):
        load_config(CFG33, sensor_energy_budget_j=None)


def test_classes_off_reproduces_v32e_bit_for_bit():
    a = LinMECEnv(load_config(CFG32E), sic=True, mode="POS")
    b = env33(priority_classes=False)
    assert a.obs_dim == b.obs_dim
    for seed in (1000, 1001):
        rng = np.random.default_rng(seed)
        oa, _ = a.reset(seed=seed)
        ob, _ = b.reset(seed=seed)
        while True:
            for x, y in zip(oa, ob, strict=True):
                assert np.array_equal(x, y)
            acts = [random_action(rng, 2, 4) for _ in range(8)]
            oa, ra, _, ta, ia = a.step(acts)
            ob, rb, _, tb, ib = b.step(acts)
            assert np.array_equal(ra, rb) and np.array_equal(a.battery, b.battery)
            assert [o.success for o in ia["outcomes"]] == [o.success for o in ib["outcomes"]]
            if ta:
                assert tb
                break


def test_task_stream_aligned_with_v32e_and_deadlines_mapped_into_bands():
    a = LinMECEnv(load_config(CFG32E), sic=True, mode="POS")
    b = env33()
    for seed in (1000, 1002):
        a.reset(seed=seed)
        b.reset(seed=seed)
        assert np.array_equal(a.sensor_pos, b.sensor_pos) and np.array_equal(a.uav_pos, b.uav_pos)
        for _ in range(b.cfg.n_slots):
            assert np.array_equal(a.task_sizes, b.task_sizes)
            assert np.array_equal(a.channel_gain, b.channel_gain)
            for n in range(8):
                lo, hi = BANDS[int(b.task_classes[n])]
                expect = lo + (a.task_deadlines[n] - 0.001) / 0.049 * (hi - lo)
                assert b.task_deadlines[n] == pytest.approx(expect, rel=1e-12, abs=1e-15)
            a.step(defer_all(a))
            b.step(defer_all(b))


def test_class_shares_and_deadline_bands():
    e = env33()
    classes, ddl = [], []
    for seed in range(1000, 1050):
        e.reset(seed=seed)
        for _ in range(e.cfg.n_slots):
            classes.extend(e.task_classes.tolist())
            ddl.extend(e.task_deadlines.tolist())
            e.step(defer_all(e))
    classes, ddl = np.array(classes), np.array(ddl)
    share = np.bincount(classes, minlength=3) / classes.size  # 4000 tasks
    assert share == pytest.approx([0.2, 0.3, 0.5], abs=0.03)
    for c, (lo, hi) in enumerate(BANDS):
        assert np.all((ddl[classes == c] >= lo) & (ddl[classes == c] <= hi))


def test_weighted_reward_and_outcome_class():
    e = env33()
    rng = np.random.default_rng(0)
    e.reset(seed=1003)
    while True:
        cls = e.task_classes.copy()
        _o, r, _t, trunc, info = e.step([random_action(rng, 2, 4) for _ in range(8)])
        for n, o in enumerate(info["outcomes"]):
            assert o.task_class == int(cls[n])
            assert r[n] == pytest.approx(W[cls[n]] * (3.0 if o.success else -1.0))
        if trunc:
            break


def test_summarize_prio_hand_case():
    from uavmec.eval.metrics import summarize_prio

    def out(c, ok):
        return TaskOutcome(1e5, 0.01, "local", None, None, None, None, None, 0.001, 0.0, ok,
                           None if ok else "deadline", task_class=c)

    slots = [[out(0, True), out(1, False)], [out(2, True), out(2, False)]]
    s = summarize_prio(slots, W)
    assert s["weighted_success"] == pytest.approx((3 + 1) / (3 + 2 + 1 + 1))
    assert s["success_E"] == 1.0 and s["success_I"] == 0.0 and s["success_N"] == 0.5 and s["miss_E"] == 0.0


def test_energy_budget_conserved_under_random_directives():
    a = arb()
    e = env33()
    shield = a.PrioShield(e.cfg)
    rng = np.random.default_rng(1)
    budget = e.cfg.sensor_energy_budget_j
    for seed in (1000, 1001, 1002):
        e.reset(seed=seed)
        assert np.all(e.battery == budget)
        spent = np.zeros(8)
        while True:
            d = random_directive(a, rng)
            e.set_directive(d)
            acts = [shield.project(e, i, random_action(rng, 2, 4), float(rng.uniform(0, 2.5)), d) for i in range(8)]
            _o, _r, _t, trunc, info = e.step(acts)
            spent += [o.energy_j for o in info["outcomes"]]
            assert np.all(e.battery >= 0.0)
            if trunc:
                break
        assert np.all(spent <= budget + TOL_J)  # E-4: realised cycle energy within the budget
        assert np.allclose(e.battery, budget - spent, atol=TOL_J)


def test_class_first_scheduler_mode():
    from uavmec.env.uav_compute import edf_schedule

    arrival, proc = np.zeros(2), np.array([0.006, 0.006])
    deadline, cls = np.array([0.010, 0.011]), np.array([2, 0])  # task 0 Normal, task 1 Emergency
    _c, served = edf_schedule(arrival, proc, deadline)
    assert served.tolist() == [True, False]  # EDF: Normal first, Emergency late -> discarded
    _c, served = edf_schedule(arrival, proc, deadline, priority=cls)
    assert served.tolist() == [False, True]  # class-first: Emergency first


# ================================================================================================ UB-H-prio (14.2)
P = {"c_cyc": 24.5, "f_sensor_hz": 1.0e9, "kappa": 1.0009e-27, "bw_hz": 250.0e6, "p_max_w": 1.0,
     "noise_w": 1.0e-10, "rate_req_bps": 10.0e6}


def _instance(rng, n, h, k=2, per_slot_fc=False):
    sizes = rng.uniform(1e5, 1.5e6, (h, n))
    dl = rng.uniform(0.001, 0.05, (h, n))
    gains = 10 ** rng.uniform(-12, -7, (h, n, k))
    classes = rng.integers(0, 3, (h, n))
    f_c = 10 ** rng.uniform(9.5, 10.7, (h, k)) if per_slot_fc else float(10 ** rng.uniform(9.5, 10.7))
    e_loc = P["kappa"] * P["f_sensor_hz"] ** 2 * P["c_cyc"] * sizes
    return sizes, dl, gains, classes, f_c, float(e_loc.sum(axis=0).max())


def test_ubh_prio_equals_weighted_bruteforce():
    u = ub()
    rng = np.random.default_rng(3)
    for i in range(120):
        n, h = int(rng.integers(1, 3)), int(rng.integers(1, 4))
        sizes, dl, gains, cls, f_c, tot = _instance(rng, n, h, per_slot_fc=bool(i % 2))
        budget = 1e3 if i % 4 == 0 else float(rng.uniform(0.05, 0.9)) * tot
        a = u.ubh_prio_arrays(sizes, dl, gains, cls, W, f_c=f_c, budget_j=budget, **P)
        b = u.ubh_prio_bruteforce(sizes, dl, gains, cls, W, f_c=f_c, budget_j=budget, **P)
        assert a == pytest.approx(b), (i, a, b)


def test_ubh_prio_with_unit_weights_equals_ubh():
    u = ub()
    rng = np.random.default_rng(4)
    for _ in range(40):
        sizes, dl, gains, cls, f_c, tot = _instance(rng, 3, 3)
        budget = float(rng.uniform(0.1, 0.9)) * tot
        a = u.ubh_prio_arrays(sizes, dl, gains, cls, (1.0, 1.0, 1.0), f_c=f_c, budget_j=budget, **P)
        assert a == pytest.approx(u.ubh_arrays(sizes, dl, gains, f_c=f_c, budget_j=budget, **P))


def _weighted_episode(e, seed, policy, directive_rng, shield, a):
    slots, ws = [], 0.0
    obs, _ = e.reset(seed=seed)
    prng = np.random.default_rng(seed)
    while True:
        slots.append((e.task_sizes.copy(), e.task_deadlines.copy(), e.channel_gain.copy(), e.task_classes.copy(),
                      np.asarray(e.uav_compute_hz_now, float).copy()))
        d = random_directive(a, directive_rng)
        e.set_directive(d)
        acts = [shield.project(e, i, x, float(directive_rng.uniform(0, 2.5)), d)
                for i, x in enumerate(policy.act(e, obs, prng))]
        obs, _r, _t, trunc, info = e.step(acts)
        ws += sum(W[o.task_class] for o in info["outcomes"] if o.success)
        if trunc:
            return ws, slots


@pytest.mark.parametrize("ood", [None, "cpu_drop"])
def test_ubh_prio_never_exceeded_by_policies_with_directives(ood):
    from uavmec.baselines.policies import LocalComputing, MyopicGreedy, RandomPolicy

    a, u = arb(), ub()
    e = env33(ood_scenario=ood)
    shield = a.PrioShield(e.cfg)
    rng = np.random.default_rng(5)
    for seed in (1000, 1001, 1002):
        for pol in (RandomPolicy(), LocalComputing(), MyopicGreedy()):
            ws, slots = _weighted_episode(e, seed, pol, rng, shield, a)
            bound = u.ubh_prio_episode(e.cfg, slots, budget_j=e.cfg.sensor_energy_budget_j)
            assert ws <= bound + 1e-9, (seed, type(pol).__name__, ws, bound)


# ================================================================================================ directive (14.3)
def test_directive_schema_and_default():
    a = arb()
    from uavmec.agents.pd_es import ALPHA_MAX

    assert set(a.DIRECTIVE_FIELDS) == {"alpha_cap", "reserved_subcarriers", "class_first", "ttl_slots", "source"}
    d0 = a.DEFAULT_DIRECTIVE
    assert d0.alpha_cap == (ALPHA_MAX,) * 3 and d0.reserved_subcarriers == frozenset() and d0.class_first is False
    assert d0.source == "default"
    cfg = load_config(CFG33)
    ok = {"alpha_cap": [2.5, 1.0, 0.5], "reserved_subcarriers": [3], "class_first": True, "ttl_slots": 3,
          "source": "llm"}
    d = a.validate_directive(ok, cfg)
    assert d is not None and d.alpha_cap == (2.5, 1.0, 0.5) and d.reserved_subcarriers == frozenset({3})
    bad = [
        {**ok, "reward_weights": [1, 1, 1]},  # reward weights are never a lever (design 10.9, 14.3)
        {**ok, "alpha_cap": [2.5, 1.0, 3.0]},
        {**ok, "alpha_cap": [-0.1, 1.0, 1.0]},
        {**ok, "alpha_cap": [1.0, 1.0]},
        {**ok, "reserved_subcarriers": [0, 1, 2, 3]},  # at most M - 1
        {**ok, "reserved_subcarriers": [4]},
        {**ok, "ttl_slots": 0},
        {k: v for k, v in ok.items() if k != "ttl_slots"},
        "not a dict",
        None,
    ]
    for b in bad:
        assert a.validate_directive(b, cfg) is None, b


def test_prio_shield_default_directive_equals_e11():
    a = arb()
    from uavmec.agents.pd_es import EnergyShield

    e = env33()
    base, ps = EnergyShield(e.cfg), a.PrioShield(e.cfg)
    rng = np.random.default_rng(6)
    e.reset(seed=1004)
    for _ in range(200):
        i, act, al = int(rng.integers(0, 8)), random_action(rng, 2, 4), float(rng.uniform(0, 2.5))
        assert ps.project(e, i, act, al, a.DEFAULT_DIRECTIVE) == base.project(e, i, act, al)


@pytest.mark.parametrize("seed", [1000, 1001, 1002, 1003, 1004])
def test_shield_zero_violations_of_directive(seed):
    """G-E4: every executed action respects min(alpha, a_c) and the Emergency reservation."""
    a = arb()
    from uavmec.agents import pd_es

    e = env33()
    shield = a.PrioShield(e.cfg)
    rng = np.random.default_rng(seed)
    e.reset(seed=seed)
    while True:
        d = random_directive(a, rng)
        e.set_directive(d)
        E, R = e.battery.copy(), pd_es.remaining_slots(e)
        alphas = rng.uniform(0.0, 2.5, 8)
        acts = [shield.project(e, i, random_action(rng, 2, 4), alphas[i], d) for i in range(8)]
        for i, x in enumerate(acts):
            c = int(e.task_classes[i])
            cap = pd_es.energy_cap(E[i], R, min(alphas[i], d.alpha_cap[c]))
            assert shield.estimate(e, i, x) <= cap + TOL_J
            if x.target > 0 and c != 0:
                assert x.subcarrier not in d.reserved_subcarriers
        _o, _r, _t, trunc, _i = e.step(acts)
        if trunc:
            break


# ================================================================================================ slow loop (14.4, 14.5)
def _summary():
    a = arb()
    e = env33()
    e.reset(seed=1000)
    hist = []
    for _ in range(3):
        hist.append(e.step(defer_all(e))[4]["outcomes"])
    return a.arbiter_summary(e, hist)


def test_ttl_expiry_reverts_to_default():
    a = arb()
    rt = a.ArbiterRuntime(fallback_rule=a.RuleArbiter(a_I=1.0, a_N=0.5, r=1))
    d = a.Directive(alpha_cap=(2.5, 1.0, 0.5), reserved_subcarriers=frozenset({3}), class_first=True, ttl_slots=3,
                    source="rule")
    s = _summary()
    rt.submit(d, t_issue=2, latency_s=0.0, summary=s)
    assert rt.directive_for_slot(1) == a.DEFAULT_DIRECTIVE
    assert all(rt.directive_for_slot(t) == d for t in (2, 3, 4))
    assert rt.directive_for_slot(5) == a.DEFAULT_DIRECTIVE  # TTL expired: deterministic default (E-11 pacing)
    rt2 = a.ArbiterRuntime(fallback_rule=a.RuleArbiter(a_I=1.0, a_N=0.5, r=1))
    rt2.submit(d, t_issue=2, latency_s=0.5, summary=s)  # L = ceil(0.5 / 1 s) = 1 slot
    assert rt2.directive_for_slot(2) == a.DEFAULT_DIRECTIVE
    assert all(rt2.directive_for_slot(t) == d for t in (3, 4, 5)) and rt2.directive_for_slot(6).source == "default"


_LLM_OK = {"alpha_cap": [2.5, 1.0, 0.5], "reserved_subcarriers": [], "class_first": False, "ttl_slots": 3,
           "source": "llm"}


@pytest.mark.parametrize("decision,latency,effective", [
    ("not json {", 0.5, 3),  # invalid answer detected on arrival (L = 1)
    (json.dumps({**_LLM_OK, "alpha_cap": [9, 9, 9]}), 0.5, 3),  # schema-invalid value
    (json.dumps(_LLM_OK), 2.5, 4),  # timeout: L = 3 > 2 slots, detected at t_issue + 2
])
def test_failed_llm_decision_falls_back_to_rule(decision, latency, effective):
    a = arb()
    rule = a.RuleArbiter(a_I=1.0, a_N=0.5, r=1)
    rt = a.ArbiterRuntime(fallback_rule=rule)
    s = _summary()
    rt.submit(decision, t_issue=2, latency_s=latency, summary=s)
    for t in range(2, effective):
        assert rt.directive_for_slot(t) == a.DEFAULT_DIRECTIVE
    got = rt.directive_for_slot(effective)
    want = rule.decide(s)
    assert got.source == "fallback_rule"
    assert (got.alpha_cap, got.reserved_subcarriers, got.class_first) == (
        want.alpha_cap, want.reserved_subcarriers, want.class_first)


def test_llm_arbiter_with_mock_always_invalid_uses_rule_and_is_deterministic():
    a = arb()
    rule = a.RuleArbiter(a_I=1.0, a_N=0.5, r=1)
    s = _summary()
    bad = a.LLMArbiter(a.MockLLMClient(latency_s=0.5, invalid_rate=1.0, seed=0), rule)
    for _ in range(5):
        rt = a.ArbiterRuntime(fallback_rule=rule)
        dec, lat = bad.decide(s)
        rt.submit(dec, t_issue=0, latency_s=lat, summary=s)
        assert rt.directive_for_slot(1).source == "fallback_rule"
    def run(seed):
        llm = a.LLMArbiter(a.MockLLMClient(latency_s=0.5, invalid_rate=0.5, seed=seed), rule)
        return [llm.decide(s) for _ in range(20)]

    assert run(7) == run(7)  # the mock is deterministic given its seed
    assert all(lat == 0.5 for _d, lat in run(7))


def test_pd_arbiter_dual_update_and_directive():
    a = arb()
    from uavmec.agents.pd_es import ALPHA_MAX

    pd = a.PDArbiter(eta_E=0.5, eps_E=0.1)
    assert pd.lam == 0.0 and pd.decide(_summary()).class_first is False
    assert pd.end_cycle(miss_E=0.5) == pytest.approx(0.2)
    d = pd.decide(_summary())
    assert d.alpha_cap == pytest.approx((ALPHA_MAX, ALPHA_MAX / 1.2, ALPHA_MAX / 1.4)) and d.class_first is True
    assert d.source == "pd" and d.ttl_slots == 10
    assert pd.end_cycle(miss_E=0.0) == pytest.approx(0.15)
    for _ in range(10):
        assert pd.end_cycle(miss_E=0.0) >= 0.0


def test_rule_arbiter_output_is_valid():
    a = arb()
    d = a.RuleArbiter(a_I=1.0, a_N=0.5, r=1).decide(_summary())
    assert d.alpha_cap == (2.5, 1.0, 0.5) and len(d.reserved_subcarriers) == 1 and d.class_first is True
    assert a.validate_directive({f: (sorted(getattr(d, f)) if f == "reserved_subcarriers" else getattr(d, f))
                                 for f in a.DIRECTIVE_FIELDS}, load_config(CFG33)) == d


def test_trigger_rule():
    a = arb()
    tr = a.Trigger(tau_u=1.0, tau_m=0.2)
    assert tr.fires(u_t=1.5, m_t=0.0, active=False) and tr.fires(u_t=0.0, m_t=0.5, active=False)
    assert not tr.fires(u_t=0.5, m_t=0.1, active=False)
    assert not tr.fires(u_t=9.0, m_t=1.0, active=True)  # cool-down while a directive is active


# ================================================================================================ OOD (14.6)
@pytest.mark.parametrize("scenario", OOD)
def test_ood_window_labels_never_reach_observation_summary_or_prompt(scenario):
    a = arb()
    base, ood = env33(), env33(ood_scenario=scenario)
    assert base.obs_dim == ood.obs_dim == 23 and base.state_dim == ood.state_dim
    ob, ib = base.reset(seed=1005)
    oo, io = ood.reset(seed=1005)
    win = io["ood"]
    assert win["scenario"] == scenario and 2 <= win["start"] <= 5 and win["length"] == 3
    assert "ood" not in ib or ib["ood"] is None
    hb, ho = [], []
    for t in range(base.cfg.n_slots):
        if t < win["start"]:
            for x, y in zip(ob, oo, strict=True):
                assert np.array_equal(x, y)
            assert np.array_equal(ib["state"], io["state"])
            sb, so = a.arbiter_summary(base, hb), a.arbiter_summary(ood, ho)
            assert sb == so
        s = a.arbiter_summary(ood, ho)
        for key in s:
            assert not any(w in str(key).lower() for w in ("ood", "scenario", "window", "seed"))
        prompt = a.build_prompt(s).lower()
        assert not any(w in prompt for w in ("ood", *OOD, "surge", "window", "scenario"))
        ob, _r, _t, _tr, ib = base.step(defer_all(base))
        oo, _r, _t, _tr, io = ood.step(defer_all(ood))
        hb.append(ib["outcomes"])
        ho.append(io["outcomes"])


def test_emergency_surge_only_promotes_inside_window():
    base, ood = env33(), env33(ood_scenario="emergency_surge")
    base.reset(seed=1006)
    _o, info = ood.reset(seed=1006)
    s, length = info["ood"]["start"], info["ood"]["length"]
    for t in range(base.cfg.n_slots):
        cb, co = base.task_classes, ood.task_classes
        if s <= t < s + length:
            assert np.all(co[cb == 0] == 0) and np.all(co <= cb)
        else:
            assert np.array_equal(cb, co)
        assert np.array_equal(base.task_sizes, ood.task_sizes)
        base.step(defer_all(base))
        ood.step(defer_all(ood))


def test_cpu_drop_halves_one_uav_inside_window_only():
    e = env33(ood_scenario="cpu_drop")
    _o, info = e.reset(seed=1007)
    s, length, k = info["ood"]["start"], info["ood"]["length"], info["ood"]["uav"]
    f = e.cfg.uav_compute_hz
    for t in range(e.cfg.n_slots):
        now = np.asarray(e.uav_compute_hz_now, float)
        if s <= t < s + length:
            assert now[k] == pytest.approx(0.5 * f) and now[1 - k] == pytest.approx(f)
        else:
            assert np.allclose(now, f)
        e.step(defer_all(e))
