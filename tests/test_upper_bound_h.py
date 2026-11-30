"""UB-H (docs/extension_design.md Section 11.3): MILP equals brute force, reduces to UB-0, monotone in the budget."""

import numpy as np

from uavmec.eval.upper_bound import ub0_arrays, ubh_arrays, ubh_bruteforce

P0 = {"c_cyc": 24.5, "f_sensor_hz": 1.0e9, "bw_hz": 250.0e6, "p_max_w": 1.0, "noise_w": 1.0e-10,
      "rate_req_bps": 10.0e6}
PARAMS = {**P0, "kappa": 1.0009e-27}
KW0 = {k: v for k, v in P0.items()}


def instance(rng, n, h, k=2):
    sizes = rng.uniform(1e5, 1.5e6, (h, n))
    dl = rng.uniform(0.001, 0.05, (h, n))
    gains = 10 ** rng.uniform(-12, -7, (h, n, k))
    f_c = 10 ** rng.uniform(9.5, 10.7)
    return sizes, dl, gains, f_c


def costs(sizes, dl, gains, f_c):
    """Return (min cost, sum of local costs) per sensor, to place budgets in the binding range."""
    e_loc = PARAMS["kappa"] * PARAMS["f_sensor_hz"] ** 2 * PARAMS["c_cyc"] * sizes
    return e_loc


def test_milp_equals_bruteforce_binding_and_slack():
    rng = np.random.default_rng(1)
    binding_differs = 0
    for i in range(160):
        n, h = int(rng.integers(1, 3)), int(rng.integers(1, 4))
        sizes, dl, gains, f_c = instance(rng, n, h)
        e_loc = costs(sizes, dl, gains, f_c)
        tot = float(e_loc.sum(axis=0).max())
        if i % 3 == 0:
            budget = 1e3  # does not bind
        else:
            budget = float(rng.uniform(0.05, 0.9)) * tot  # between min and sum of costs
        a = ubh_arrays(sizes, dl, gains, f_c=f_c, budget_j=budget, **PARAMS)
        b = ubh_bruteforce(sizes, dl, gains, f_c=f_c, budget_j=budget, **PARAMS)
        assert a == b, (i, a, b)
        if i % 3 == 0:
            continue
        free = ubh_arrays(sizes, dl, gains, f_c=f_c, budget_j=1e3, **PARAMS)
        binding_differs += a < free
    assert binding_differs >= 5


def test_huge_budget_equals_sum_of_ub0():
    rng = np.random.default_rng(2)
    for _ in range(20):
        sizes, dl, gains, f_c = instance(rng, 8, 10)
        want = sum(ub0_arrays(sizes[t], dl[t], gains[t], f_c=f_c, **P0) for t in range(10))
        got = ubh_arrays(sizes, dl, gains, f_c=f_c, budget_j=1e9, **PARAMS)
        assert got == want


def test_gains_broadcast_over_slots():
    rng = np.random.default_rng(3)
    sizes, dl, gains, f_c = instance(rng, 3, 4)
    g2 = gains[0]
    a = ubh_arrays(sizes, dl, g2, f_c=f_c, budget_j=1e9, **PARAMS)
    b = ubh_arrays(sizes, dl, np.broadcast_to(g2, gains.shape), f_c=f_c, budget_j=1e9, **PARAMS)
    assert a == b


def test_monotone_in_budget():
    rng = np.random.default_rng(4)
    for _ in range(10):
        sizes, dl, gains, f_c = instance(rng, 4, 5)
        tot = float(costs(sizes, dl, gains, f_c).sum(axis=0).max())
        vals = [ubh_arrays(sizes, dl, gains, f_c=f_c, budget_j=b * tot, **PARAMS)
                for b in (0.0, 0.1, 0.2, 0.4, 0.7, 1.0, 3.0)]
        assert vals == sorted(vals)


def test_zero_budget_gives_zero():
    rng = np.random.default_rng(5)
    for _ in range(5):
        sizes, dl, gains, f_c = instance(rng, 4, 3)
        assert ubh_arrays(sizes, dl, gains, f_c=f_c, budget_j=0.0, **PARAMS) == 0


def test_hand_case_energy_chooses_slot():
    # One sensor, 2 slots, offload impossible (tiny gain). Local energy of a task: kappa F^2 c C = 1.0009e-27*1e18*24.5*C
    # = 2.452e-8 * C. C1 = 1e6 -> 24.52 mJ; C2 = 2e6 -> 49.04 mJ. D = 0.1 so both are locally feasible (24.5 / 49 ms).
    sizes = np.array([[1e6], [2e6]])
    dl = np.full((2, 1), 0.1)
    gains = np.full((1, 2), 1e-16)
    e1 = PARAMS["kappa"] * 1e18 * 24.5 * 1e6
    kw = {"f_c": 1e10, **PARAMS}
    assert ubh_arrays(sizes, dl, gains, budget_j=e1 * 1.01, **kw) == 1  # only the cheap task
    assert ubh_arrays(sizes, dl, gains, budget_j=e1 * 3.01, **kw) == 2  # e1 + 2 e1 = 3 e1 needed
    assert ubh_arrays(sizes, dl, gains, budget_j=e1 * 0.99, **kw) == 0
    assert ubh_bruteforce(sizes, dl, gains, budget_j=e1 * 1.01, **kw) == 1


def test_eo_is_lower_bound_on_offload_energy():
    rng = np.random.default_rng(6)
    b, s2, pmax, r0 = P0["bw_hz"], P0["noise_w"], P0["p_max_w"], P0["rate_req_bps"]
    checked = 0
    for _ in range(300):
        g = 10 ** rng.uniform(-10, -7)
        c = rng.uniform(1e5, 1.5e6)
        d = rng.uniform(0.002, 0.05)
        pn = c * P0["c_cyc"] / 1e10
        if d - pn <= 0:
            continue
        r_req = max(r0, c / (d - pn))
        pmin = (2 ** (r_req / b) - 1) * s2 / g
        if pmin > pmax:
            continue
        eo = pmin * c / r_req
        for p in np.linspace(pmin, pmax, 40):
            rate = b * np.log2(1 + g * p / s2)
            if rate < r_req * (1 - 1e-9):
                continue
            assert p * c / rate >= eo * (1 - 1e-9)
            checked += 1
    assert checked > 1000


# ---- spec Section 16.2: solver time limit and dual bound for UB-H ----

def test_ubh_flag_variant_and_time_limit(monkeypatch):
    import types

    import uavmec.eval.upper_bound as ub

    rng = np.random.default_rng(4)
    sizes, dl, gains, f_c = instance(rng, 2, 3)
    v, ok = ub.ubh_arrays_flag(sizes, dl, gains, f_c=f_c, budget_j=1e3, time_limit=60.0, **PARAMS)
    assert ok is True and v == ub.ubh_arrays(sizes, dl, gains, f_c=f_c, budget_j=1e3, **PARAMS)
    fake = types.SimpleNamespace(success=False, status=1, message="tl", fun=-1.0, x=None, mip_dual_bound=-4.2)
    monkeypatch.setattr(ub, "milp", lambda *a, **k: fake)
    v2, ok2 = ub.ubh_arrays_flag(sizes, dl, gains, f_c=f_c, budget_j=1e3, **PARAMS)
    assert ok2 is False and v2 == 4
    seen = []
    monkeypatch.setattr(ub, "milp", lambda *a, **k: seen.append(k["options"]) or fake)
    ub.ubh_arrays(sizes, dl, gains, f_c=f_c, budget_j=1e3, **PARAMS)
    assert seen[0]["time_limit"] == 120.0
