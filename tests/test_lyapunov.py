"""LyapunovEnergyQueue (drift-plus-penalty with a virtual energy-deficit queue). Written before the code.

Only seeds 1000-1099 are used. No success rate of the policy is checked or printed.
"""

import copy

import numpy as np
import pytest

from uavmec.baselines.lyapunov import LyapunovEnergyQueue
from uavmec.config import load_config
from uavmec.env.energy import local_energy_required
from uavmec.env.lin_env import LinMECEnv
from uavmec.env.types import SensorAction

CFG33 = "configs/lin2025_v3_3.yaml"


def env33(**ov):
    return LinMECEnv(load_config(CFG33, **ov), sic=True, mode="POS")


def _run(e, pol, seed, record=False):
    obs, _ = e.reset(seed=seed)
    rng = np.random.default_rng(seed)
    out = []
    while True:
        acts = pol.act(e, obs, rng)
        out.append((e.t, e.battery.copy(), pol.z.copy(), acts))
        obs, _r, _t, trunc, _i = e.step(acts)
        if trunc:
            return out


def _to_t1(e, pol, seed=1000):
    """Reset, act once at t=0 and step, so t=1 with the queue updated from the real battery change."""
    obs, _ = e.reset(seed=seed)
    rng = np.random.default_rng(seed)
    obs, *_ = e.step(pol.act(e, obs, rng))
    return obs, rng


def _set_task(e, n, bits, deadline, cls):
    e.task_sizes = e.task_sizes.copy()
    e.task_deadlines = e.task_deadlines.copy()
    e.task_classes = e.task_classes.copy()
    e.task_sizes[n], e.task_deadlines[n], e.task_classes[n] = bits, deadline, cls


def test_constructor_validation():
    with pytest.raises(ValueError):
        LyapunovEnergyQueue(V=-1.0)
    with pytest.raises(ValueError):
        LyapunovEnergyQueue(V=1.0, margin=0.5)
    assert "V=2" in LyapunovEnergyQueue(V=2.0).name


def test_queue_zero_at_first_slot_and_update_hand_computed():
    e = env33()
    pol = LyapunovEnergyQueue(V=1e9)  # acts whenever feasible, so energy is spent
    obs, _ = e.reset(seed=1000)
    rng = np.random.default_rng(1000)
    b0 = e.battery.copy()
    acts = pol.act(e, obs, rng)
    assert np.all(pol.z == 0.0)  # Z(0) = 0
    e.step(acts)
    spent = b0 - e.battery
    assert spent.max() > 0.0  # at least one sensor spent energy
    pol.act(e, e._observations()[0], rng)  # t = 1: queue updated from the real battery change
    e0, h = e.cfg.sensor_energy_budget_j, e.cfg.n_slots
    want = np.maximum(0.0 + spent / e0 - 1.0 / h, 0.0)  # Z~(1) = max(Z~(0) + e / E0 - 1 / H, 0)
    assert np.allclose(pol.z, want, rtol=0, atol=1e-15)


def test_second_update_accumulates_and_floors_at_zero():
    e = env33()
    pol = LyapunovEnergyQueue(V=1e9)
    _to_t1(e, pol)
    pol.act(e, e._observations()[0], np.random.default_rng(0))
    z1 = pol.z.copy()
    b1 = e.battery.copy()
    e.step(pol.act(e, e._observations()[0], np.random.default_rng(0)))
    spent = b1 - e.battery
    pol.act(e, e._observations()[0], np.random.default_rng(0))
    want = np.maximum(z1 + spent / e.cfg.sensor_energy_budget_j - 1.0 / e.cfg.n_slots, 0.0)
    assert np.allclose(pol.z, want, rtol=0, atol=1e-15)
    assert np.all(pol.z >= 0.0)


def test_act_twice_in_one_slot_is_idempotent():
    e = env33()
    pol = LyapunovEnergyQueue(V=1e9)
    obs, _ = _to_t1(e, pol)
    a1 = pol.act(e, obs, np.random.default_rng(0))
    z1 = pol.z.copy()
    a2 = pol.act(e, obs, np.random.default_rng(0))
    assert a1 == a2 and np.array_equal(z1, pol.z)


def test_spent_energy_is_the_real_battery_change_not_the_plan():
    """Action overridden by the caller: the queue must follow the battery, not the policy's own plan."""
    e = env33()
    pol = LyapunovEnergyQueue(V=1e9)
    obs, _ = e.reset(seed=1000)
    rng = np.random.default_rng(1000)
    pol.act(e, obs, rng)
    skip = [SensorAction(1, 0, 0.0, 0.0) for _ in range(e.cfg.n_sensors)]  # nobody spends
    e.step(skip)
    pol.act(e, e._observations()[0], rng)
    assert np.all(pol.z == 0.0)  # no energy actually spent: Z stays at max(0 + 0 - 1/H, 0) = 0


def test_reset_between_episodes_and_policy_reuse():
    e = env33()
    pol = LyapunovEnergyQueue(V=1e9)
    first = _run(e, pol, 1000)
    assert max(float(x[2].max()) for x in first) > 0.0  # the queue did grow in episode 1
    again = _run(e, pol, 1001)
    assert np.all(again[0][2] == 0.0)  # Z reset at t = 0 of the next episode
    fresh = _run(env33(), LyapunovEnergyQueue(V=1e9), 1001)
    assert [x[3] for x in again] == [x[3] for x in fresh]  # reused instance == fresh instance
    # an aborted episode (reset after 3 slots) leaves no trace either
    obs, _ = e.reset(seed=1002)
    for _ in range(3):
        obs, *_ = e.step(pol.act(e, obs, np.random.default_rng(0)))
    again2 = _run(e, pol, 1001)
    assert [x[3] for x in again2] == [x[3] for x in fresh]


def test_gap_in_slots_is_refused():
    e = env33()
    pol = LyapunovEnergyQueue(V=1.0)
    obs, _ = e.reset(seed=1000)
    pol.act(e, obs, None)
    e.t = 3  # the policy was not called in slots 1-2
    with pytest.raises(RuntimeError):
        pol.act(e, obs, None)


@pytest.mark.parametrize("v", [0.1, 1.0, 1e9])
@pytest.mark.parametrize("seed", [1000, 1001, 1002])
def test_planned_energy_never_exceeds_remaining_battery(v, seed):
    e = env33()
    pol = LyapunovEnergyQueue(V=v)
    cfg = e.cfg
    obs, _ = e.reset(seed=seed)
    rng = np.random.default_rng(seed)
    while True:
        acts = pol.act(e, obs, rng)
        for n, a in enumerate(acts):
            if a.target == 0:
                el = float(local_energy_required(e.task_sizes[n], cfg.c_cyc, cfg.kappa, cfg.f_sensor_hz))
                assert el == pytest.approx(pol.planned_energy_j[n]) or pol.planned_energy_j[n] == 0.0
                assert pol.planned_energy_j[n] <= e.battery[n] + 1e-18
            else:
                assert pol.planned_energy_j[n] <= e.battery[n] + 1e-18
        assert np.all(pol.planned_energy_j >= 0.0)
        obs, _r, _t, trunc, _i = e.step(acts)
        assert np.all(e.battery >= 0.0)
        if trunc:
            break


def test_v_zero_never_spends():
    e = env33()
    pol = LyapunovEnergyQueue(V=0.0)
    for seed in (1000, 1001):
        for _t, _b, _z, acts in _run(e, pol, seed):
            assert all(a.power_frac == 0.0 and a.target != 0 for a in acts)  # skip = offload target, power 0
    assert np.all(pol.planned_energy_j == 0.0)


def test_v_large_acts_whenever_feasible_with_the_cheapest_feasible_action():
    """V -> infinity: every feasible action scores ~V w, so the rule is 'act, by the cheaper feasible way'."""
    e = env33()
    cfg = e.cfg
    pol = LyapunovEnergyQueue(V=1e12)
    n_acted = 0
    for seed in (1000, 1001, 1002):
        obs, _ = e.reset(seed=seed)
        rng = np.random.default_rng(seed)
        while True:
            a = pol.act(e, obs, rng)
            for n in range(cfg.n_sensors):
                el = float(local_energy_required(e.task_sizes[n], cfg.c_cyc, cfg.kappa, cfg.f_sensor_hz))
                local_ok = e.task_sizes[n] * cfg.c_cyc / cfg.f_sensor_hz <= e.task_deadlines[n] and el <= e.battery[n]
                acted = not (a[n].target != 0 and a[n].power_frac == 0.0)
                if local_ok:
                    assert acted
                    assert pol.planned_energy_j[n] <= el + 1e-18  # never the dearer way
                assert acted == (pol.planned_energy_j[n] > 0.0)
                n_acted += acted
            obs, _r, _t, trunc, _i = e.step(a)
            if trunc:
                break
    assert n_acted > 0


def _slot_with_two_sensors(e, pol, z):
    """t = 1, sensors 0 and 1 get identical feasible local tasks, classes E (0) and N (2); Z set to z for both."""
    obs, _ = _to_t1(e, pol)
    pol.act(e, obs, None)  # sync the queue at t = 1
    e.sensor_pos = e.sensor_pos.copy()
    e.sensor_pos[1] = e.sensor_pos[0]  # same place -> same offload cost; identical tasks except the class
    for n, c in ((0, 0), (1, 2)):
        _set_task(e, n, 2.0e5, 0.049, c)  # local latency 2e5*24.5/1e9 = 4.9 ms, within the 49 ms deadline
    e.battery = e.battery.copy()
    e.battery[:] = e.cfg.sensor_energy_budget_j
    pol._z[:] = z
    return e._observations()[0]


def _min_cost(e, pol_cls=LyapunovEnergyQueue):
    """Normalised energy e~ of the cheaper feasible action of sensor 0 in the constructed slot (probe with V huge)."""
    probe = pol_cls(V=1e12)
    probe._z, probe._prev_batt, probe._last_t, probe._env = np.zeros(e.cfg.n_sensors), e.battery.copy(), int(e.t) - 1, e
    probe.act(e, None, None)
    return float(probe.planned_energy_j[0]) / e.cfg.sensor_energy_budget_j


def test_same_z_serves_high_priority_skips_low_priority():
    e = env33()
    pol = LyapunovEnergyQueue(V=1.0)
    w = e.cfg.class_weights
    obs = _slot_with_two_sensors(e, pol, 0.0)
    cost = _min_cost(e)
    assert cost > 0.0
    pol._z[:] = 2.0 / cost  # Z~ e~ = 2 V: between V w_N = 1 and V w_E = 3
    acts = pol.act(e, obs, None)
    served = lambda a: not (a.target != 0 and a.power_frac == 0.0)
    assert served(acts[0]) and not served(acts[1])  # class E served, class N skipped, same Z, same task
    assert w[0] > 2.0 > w[2]


def test_same_class_flips_with_z():
    e = env33()
    pol = LyapunovEnergyQueue(V=1.0)
    obs = _slot_with_two_sensors(e, pol, 0.0)
    cost = _min_cost(e)
    served = lambda a: not (a.target != 0 and a.power_frac == 0.0)
    pol._z[:] = 0.5 / cost  # Z~ e~ = 0.5 < 1: both served
    a = pol.act(e, obs, None)
    assert served(a[0]) and served(a[1])
    pol._z[:] = 4.0 / cost  # Z~ e~ = 4 > 3: both skipped
    a = pol.act(e, obs, None)
    assert not served(a[0]) and not served(a[1])


def test_no_other_sensor_private_state_is_read():
    """Changing sensors j != 0 (position, task, class, battery) must not change sensor 0's action or queue."""
    e1, e2 = env33(), env33()
    p1, p2 = LyapunovEnergyQueue(V=1.0), LyapunovEnergyQueue(V=1.0)
    for e in (e1, e2):
        e.reset(seed=1003)
    rng = np.random.default_rng(0)
    for step in range(e1.cfg.n_slots):
        # perturb every other sensor in e2 only
        e2.sensor_pos = e2.sensor_pos.copy()
        e2.sensor_pos[1:] = np.random.default_rng(step).uniform(0.0, e2.cfg.area_m, size=e2.sensor_pos[1:].shape)
        e2.task_sizes = e2.task_sizes.copy()
        e2.task_sizes[1:] *= 0.5
        e2.task_deadlines = e2.task_deadlines.copy()
        e2.task_deadlines[1:] *= 0.7
        e2.task_classes = e2.task_classes.copy()
        e2.task_classes[1:] = (e2.task_classes[1:] + 1) % 3
        e2.battery = e2.battery.copy()
        e2.battery[1:] *= 0.3
        e2.channel_gain = e2.channel_gain.copy()
        e2.channel_gain[1:] *= 0.1
        a1 = p1.act(e1, e1._observations()[0], rng)
        a2 = p2.act(e2, e2._observations()[0], rng)
        assert a1[0] == a2[0]
        assert p1.z[0] == p2.z[0]
        # both envs advance with the SAME actions for sensor 0 only; the others skip so the broadcast load stays equal
        skip = [SensorAction(1, 0, 0.0, 0.0)] * e1.cfg.n_sensors
        step_acts = [a1[0]] + skip[1:]
        e1.step(step_acts)
        e2.step(step_acts)


def test_does_not_read_global_channel_gain():
    """The own gain is recomputed from positions (as the Dec policies): corrupting env.channel_gain changes nothing."""
    e1, e2 = env33(), env33()
    for e in (e1, e2):
        e.reset(seed=1004)
    e2.channel_gain = e2.channel_gain * 1e-3
    a1 = LyapunovEnergyQueue(V=1.0).act(e1, None, None)
    a2 = LyapunovEnergyQueue(V=1.0).act(e2, None, None)
    assert a1 == a2


def test_deterministic_and_rng_unused():
    e = env33()
    a = _run(e, LyapunovEnergyQueue(V=1.0), 1005)
    b = _run(env33(), LyapunovEnergyQueue(V=1.0), 1005)
    assert [x[3] for x in a] == [x[3] for x in b]
    assert all(np.array_equal(x[2], y[2]) for x, y in zip(a, b, strict=True))
    e = env33()
    obs, _ = e.reset(seed=1005)
    pol = LyapunovEnergyQueue(V=1.0)
    s0 = copy.deepcopy(np.random.default_rng(7).bit_generator.state)
    rng = np.random.default_rng(7)
    pol.act(e, obs, rng)
    assert rng.bit_generator.state == s0  # the policy never draws


def test_needs_energy_budget_env():
    env = LinMECEnv(load_config("configs/lin2025_v1_2.yaml"), sic=True, mode="POS")
    env.reset(seed=1000)
    with pytest.raises(ValueError):
        LyapunovEnergyQueue(V=1.0).act(env, None, None)


def test_small_positive_v_acts_when_z_is_zero_and_skips_when_z_positive():
    """V > 0 is not 'never spends': it acts whenever Z = 0 (slot 0) and skips once Z e exceeds V w."""
    e = env33()
    tiny, big = LyapunovEnergyQueue(V=1e-9), LyapunovEnergyQueue(V=1e12)
    obs, _ = e.reset(seed=1000)
    a_tiny, a_big = tiny.act(e, obs, None), big.act(e, obs, None)
    assert a_tiny == a_big  # slot 0: Z = 0, so every feasible action scores V w > 0
    assert any(not (a.target != 0 and a.power_frac == 0.0) for a in a_tiny)
    obs = _slot_with_two_sensors(e, tiny, 0.0)
    cost = _min_cost(e)
    tiny._z[:] = 1.0  # Z~ e~ = cost > 0 >> V w = 1e-9 * 3 once the queue is positive
    assert cost > 1e-9
    assert all(a.target != 0 and a.power_frac == 0.0 for a in tiny.act(e, obs, None)[:2])


def test_bound_z_times_e_at_most_quarter_and_v_above_quarter_equals_v_infinity():
    """Z~ e~ <= (1 - B~) B~ <= 1/4 (B~ = battery / E0, e~ <= B~, Z~ <= spent so far / E0 = 1 - B~), so for
    V > 1/4 and w >= 1 every feasible action scores > 0 and the rule equals V -> infinity."""
    worst = 0.0
    for seed in range(1000, 1010):
        runs = {}
        for v in (0.3, 1e12):
            e, pol = env33(), LyapunovEnergyQueue(V=v)
            obs, _ = e.reset(seed=seed)
            rng, acts_all = np.random.default_rng(seed), []
            while True:
                acts = pol.act(e, obs, rng)
                worst = max(worst, float(np.max(pol.z * pol.planned_energy_j / e.cfg.sensor_energy_budget_j)))
                acts_all.append(acts)
                obs, _r, _t, trunc, _i = e.step(acts)
                if trunc:
                    break
            runs[v] = acts_all
        assert runs[0.3] == runs[1e12]
    assert worst <= 0.25 + 1e-12


def test_one_instance_shared_by_two_envs_is_refused_but_new_episode_may_change_env():
    e1, e2 = env33(), env33()
    pol = LyapunovEnergyQueue(V=1.0)
    o1, _ = e1.reset(seed=1000)
    o2, _ = e2.reset(seed=1000)
    e1.step(pol.act(e1, o1, None))
    e2.step([SensorAction(1, 0, 0.0, 0.0)] * e2.cfg.n_sensors)
    with pytest.raises(RuntimeError):
        pol.act(e2, o2, None)  # t = 1 on another env: the queue belongs to e1
    pol.act(e2, e2.reset(seed=1001)[0], None)  # a new episode (t = 0) on another env is fine
