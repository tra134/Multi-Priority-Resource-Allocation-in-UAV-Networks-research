"""M4 upgrade, spec 19.6b (a)-(d) and tests (k)(1)-(4),(7): window statistics, hybrid trigger, thresholds, inert flags.

No network, no real LLM. Untrained learners on validation seeds only for the series collector."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from uavmec.agents.factory import make_learner
from uavmec.config import load_config
from uavmec.control.arbiter import DEFAULT_DIRECTIVE, ArbiterRuntime, Directive, RuleArbiter
from uavmec.control.m4 import (
    HybridTrigger,
    SlotWindow,
    check_run_seeds,
    classify_components,
    collect_validation_series,
    compute_thresholds,
    directive_active,
    fire_rates,
    slot_stats,
    trigger_degenerate,
)
from uavmec.env.lin_env import LinMECEnv

TCFG = yaml.safe_load(Path("configs/train_lin2025.yaml").read_text())


def out(c, ok):
    return SimpleNamespace(task_class=c, success=ok)


def setup(**ov):
    e = LinMECEnv(load_config("configs/lin2025_v3_3.yaml", **ov), sic=True, mode="POS")
    return e, make_learner("fast_loop", e, TCFG, fos=False, seed=0)


# ------------------------------------------------------------------------------------------------ (1) k_t and b_s
def test_slot_stats_c_and_b():
    assert slot_stats([]) == (1.0, 0)  # empty slot: c = 1, b = 0 (A-51, A-53)
    assert slot_stats([out(1, False), out(2, True)]) == (0.5, 0)  # no Emergency task: b = 0
    c, b = slot_stats([out(0, True), out(0, False), out(1, True), out(2, True)])
    assert c == 0.75 and b == 1  # >= 1 Emergency miss -> b = 1
    assert slot_stats([out(0, True)]) == (1.0, 0)


@pytest.mark.parametrize("k", range(11))
def test_k_t_is_count_of_miss_slots_in_window(k):
    w = SlotWindow(10)
    for s in range(10):
        w.push([out(0, s >= k)])  # first k slots miss
    assert w.full and w.k == k
    assert isinstance(w.k, int)


def test_window_keeps_last_W_slots_and_carries_over():
    w = SlotWindow(10)
    assert not w.full and w.k == 0 and w.v == 0.0  # empty at run start
    for s in range(9):
        w.push([out(0, False)])
        assert not w.full  # cannot fire before W slots
    w.push([out(0, False)])
    assert w.full and w.k == 10
    for _ in range(4):  # slides: older misses drop out (carried across any cycle boundary: no reset method)
        w.push([out(0, True)])
    assert w.k == 6
    assert not hasattr(w, "reset")


def test_slot_without_emergency_task_has_b_zero_in_window():
    w = SlotWindow(10)
    for _ in range(10):
        w.push([out(1, False), out(2, False)])
    assert w.k == 0


# ------------------------------------------------------------------------------------------------ (2) v_t
def test_v_t_population_variance_and_empty_slot_c_is_one():
    w = SlotWindow(10)
    cs = [0.0, 1.0, 0.5, 1.0, 0.0, 1.0, 1.0, 0.25, 0.75, 0.5]
    for c in cs:
        w.push([out(2, True)] * round(4 * c) + [out(2, False)] * (4 - round(4 * c)))
    assert w.v == pytest.approx(np.var(cs, ddof=0))  # divisor W, not W - 1
    w2 = SlotWindow(10)
    for _ in range(10):
        w2.push([])  # no task: c = 1
    assert w2.v == 0.0


# ------------------------------------------------------------------------------------------------ (4) rule
def test_union_rule_strict_and_geq_and_nan_u():
    tr = HybridTrigger(tau_u=1.0, tau_v=0.2, tau_k=3)
    assert tr.fires(1.5, 0.0, 0, True, active=False)  # u alone
    assert not tr.fires(1.0, 0.0, 0, True, active=False)  # (i) strict
    assert not tr.fires(0.0, 0.2, 0, True, active=False)  # (ii-a) strict
    assert tr.fires(0.0, 0.2000001, 0, True, active=False)
    assert not tr.fires(0.0, 0.0, 2, True, active=False)
    assert tr.fires(0.0, 0.0, 3, True, active=False)  # (ii-b) >=
    assert not tr.fires(9.0, 9.0, 9, True, active=True)  # cool-down
    assert not tr.fires(0.0, 9.0, 9, False, active=False)  # window not full: v and k cannot fire
    assert tr.fires(5.0, 0.0, 0, False, active=False)  # u still can
    assert not tr.fires(float("nan"), 0.0, 0, True, active=False)  # no ensemble heads -> no u component
    tk = HybridTrigger(1.0, 0.2, 2.5)
    assert not tk.fires(0, 0, 2, True, active=False) and tk.fires(0, 0, 3, True, active=False)  # >= ceil(tau_k)


def test_inert_components_never_fire_and_all_inert_never_fires():
    tr = HybridTrigger(0.0, 0.0, 0, inert=("u",))
    assert not tr.components(9.0, 0.0, 0, True)["u"]
    assert tr.fires(0.0, 0.0, 0, True, active=False)  # k >= 0 holds, not inert
    allin = HybridTrigger(-1.0, -1.0, 0, inert=("u", "v", "k"))
    assert not allin.fires(9.0, 9.0, 9, True, active=False)


def test_active_or_pending_includes_fallback_waiting_for_next_slot():
    rule = RuleArbiter(1.0, 0.25, 0, ttl_slots=3, class_first=False)
    rt = ArbiterRuntime(fallback_rule=rule, timeout_slots=1)
    summary = {"n_subcarriers": 4}
    assert not directive_active(rt, 0)
    rt.submit('{"alpha_cap": [2.5, 1.0, 0.5], "reserved_subcarriers": [], "class_first": false, "ttl_slots": 2,'
              ' "source": "llm"}', 3, 1.001, summary)  # discarded: rule directive starts at 4
    assert directive_active(rt, 3)  # pending (start 4 > 3)
    assert rt.directive_for_slot(3) is DEFAULT_DIRECTIVE
    assert rt.directive_for_slot(4).source == "fallback_rule" and directive_active(rt, 4)
    assert directive_active(rt, 6) and not directive_active(rt, 7)  # ttl 3: 4, 5, 6
    rt2 = ArbiterRuntime(fallback_rule=rule, timeout_slots=1)
    rt2.submit(Directive(ttl_slots=2, source="rule"), 0, 0.0, summary)
    assert not directive_active(rt2, 2)


# ------------------------------------------------------------------------------------------------ (3) thresholds
def test_thresholds_quantile_of_known_series_exclude_nonfull_windows():
    n = 100
    u = np.arange(n, dtype=float)
    v = np.arange(n, dtype=float) * 0.01
    k = np.arange(n) % 11
    full = np.arange(n) >= 10
    v[:10] = 1e6  # garbage in the non-full part must not enter the quantile
    k[:10] = 10
    t = compute_thresholds(u, v, k, full)
    assert t["tau_u"] == pytest.approx(np.quantile(u, 0.95))  # u: all slots
    assert t["tau_v"] == pytest.approx(np.quantile(v[full], 0.95))
    assert t["tau_k"] == pytest.approx(np.quantile(k[full], 0.95))
    assert t["tau_k_int"] == math.ceil(t["tau_k"]) and isinstance(t["tau_k_int"], int)
    assert t["q"] == 0.95


def test_tau_k_non_integer_is_equivalent_to_ceil():
    k = np.array([0] * 90 + [4] * 6 + [3] * 4)
    t = compute_thresholds(np.zeros(100), np.zeros(100), k, np.ones(100, bool))
    assert t["tau_k"] == pytest.approx(np.quantile(k, 0.95)) and t["tau_k_int"] == math.ceil(t["tau_k"])
    for kk in range(11):
        assert (kk >= t["tau_k"]) == (kk >= t["tau_k_int"])


def _rates(u=None, v=None, k=None, tau=None):
    n = 100
    u = np.zeros(n) if u is None else np.asarray(u, float)
    v = np.zeros(n) if v is None else np.asarray(v, float)
    k = np.zeros(n, int) if k is None else np.asarray(k)
    full = np.ones(n, bool)
    return fire_rates(u, v, k, full, tau)


def test_fire_rates_use_strict_and_geq_and_full_windows_only():
    u = np.array([0.0, 1.0, 2.0, 3.0])
    v = np.array([9.0, 0.5, 0.5, 0.1])
    k = np.array([9, 3, 4, 2])
    full = np.array([False, True, True, True])
    r = fire_rates(u, v, k, full, {"tau_u": 2.0, "tau_v": 0.5, "tau_k": 3})
    assert r["u"] == 0.25  # u > 2 over all 4 slots
    assert r["v"] == 0.0  # strict: 0.5 > 0.5 false; the non-full slot is excluded from the denominator
    assert r["k"] == pytest.approx(2 / 3)  # k >= 3 on full slots 1 and 2 of 3
    assert r["union"] == pytest.approx(0.75)  # slots 1, 2 (by k) and 3 (by u) of all 4; slot 0 (non-full): u only


def test_degenerate_flags():
    n = 100
    never = classify_components({"u": 0.0, "v": 0.2, "k": 0.1})
    assert never["u"]["inert"] and never["u"]["reason"] == "never_fires"
    assert not never["v"]["inert"] and not never["k"]["inert"]
    assert classify_components({"u": 0.51, "v": 0.5, "k": 0.5})["u"]["reason"] == "fire_rate_above_50pct"
    c = classify_components({"u": 0.51, "v": 0.5, "k": 0.5})
    assert c["u"]["inert"] and not c["v"]["inert"] and not c["k"]["inert"]  # exactly 50% is not > 50%
    # tau_k = W with fire rate > 0 is NOT flagged (a 0.95 quantile at W implies >= 5% of slots at W)
    k = np.array([0] * 94 + [10] * 6)
    t = compute_thresholds(np.arange(n, dtype=float), np.arange(n, dtype=float), k, np.ones(n, bool))
    assert t["tau_k"] == 10 and t["tau_k_int"] == 10
    r = _rates(u=np.arange(n, dtype=float), v=np.arange(n, dtype=float), k=k, tau=t)
    assert r["k"] == pytest.approx(0.06) and not classify_components(r)["k"]["inert"]
    # tau_v = 0 is not degenerate by itself
    r0 = {"u": 0.05, "v": 0.3, "k": 0.05}
    assert not classify_components(r0)["v"]["inert"]
    # tau_u = max u under the strict comparison never fires
    u = np.arange(n, dtype=float)
    rr = _rates(u=u, tau={"tau_u": u.max(), "tau_v": 9.0, "tau_k": 11})
    assert rr["u"] == 0.0 and classify_components(rr)["u"]["inert"]
    # no ensemble heads: component (i) does not exist -> inert/untested with its own reason
    nh = classify_components({"u": float("nan"), "v": 0.1, "k": 0.1}, has_u=False)
    assert nh["u"]["inert"] and nh["u"]["reason"] == "no_ensemble_heads"


def test_union_is_over_non_inert_components_only():
    n = 100
    u = np.array([5.0] * 60 + [0.0] * 40)  # fires on 60%: degenerate -> inert
    v = np.array([0.0] * 97 + [5.0] * 3)  # 3%
    k = np.zeros(n, int)  # never fires -> inert
    full = np.ones(n, bool)
    tau = {"tau_u": 1.0, "tau_v": 1.0, "tau_k": 1}
    raw = fire_rates(u, v, k, full, tau)
    assert raw["union"] == pytest.approx(0.63)  # all components OR-ed (descriptive)
    cls = classify_components(raw)
    inert = [c for c in ("u", "v", "k") if cls[c]["inert"]]
    assert inert == ["u", "k"]
    act = fire_rates(u, v, k, full, tau, inert=inert)
    assert act["union"] == pytest.approx(0.03) and not trigger_degenerate(act["union"])  # denominator: all slots
    assert act["u"] == raw["u"]  # per-component rates unchanged
    allin = fire_rates(u, v, k, full, tau, inert=("u", "v", "k"))
    assert allin["union"] == 0.0 and trigger_degenerate(allin["union"])


def test_compute_thresholds_without_full_window_raises():
    with pytest.raises(ValueError, match="full-window"):
        compute_thresholds(np.zeros(5), np.zeros(5), np.zeros(5), np.zeros(5, bool))
    with pytest.raises(ValueError, match="full-window"):
        compute_thresholds([], [], [], [])


def test_union_degenerate():
    assert trigger_degenerate(0.0) and trigger_degenerate(0.51)
    assert not trigger_degenerate(0.5) and not trigger_degenerate(0.1)


def test_series_collector_default_directive_continuous_and_full_flags():
    e, lrn = setup()
    s = collect_validation_series(e, lrn, [2000, 2001, 2002])
    assert len(s["u"]) == len(s["v"]) == len(s["k"]) == len(s["full"]) == 30
    assert not s["full"][:10].any() and s["full"][10:].all()  # window carried across the cycle boundary
    assert (s["k"] >= 0).all() and (s["k"] <= 10).all()


@pytest.mark.parametrize("seeds", [[1000], [2100], [1999, 2000], [5000], [7000]])
def test_series_collector_refuses_seeds_outside_validation(seeds):
    e, lrn = setup()
    with pytest.raises(ValueError, match="2000-2099"):
        collect_validation_series(e, lrn, seeds)


def test_series_collector_refuses_ood_config_and_ood_info():
    e, lrn = setup(ood_scenario="cpu_drop")
    with pytest.raises(ValueError, match="ood"):
        collect_validation_series(e, lrn, [2000])

    class OodInfo:  # nominal config but the env reports an OOD label on a step: refuse
        def __init__(self, env):
            self._e = env

        def __getattr__(self, n):
            return getattr(self._e, n)

        def step(self, a):
            r = self._e.step(a)
            r[4]["ood"] = {"scenario": "x"}
            return r

    e2, lrn2 = setup()
    with pytest.raises(ValueError, match="ood"):
        collect_validation_series(OodInfo(e2), lrn2, [2000])


# ------------------------------------------------------------------------------------------------ (7) seed list
def test_run_seeds_must_be_one_ascending_list():
    check_run_seeds([2000, 2001, 2002])
    check_run_seeds(list(range(8000, 8100)))
    with pytest.raises(ValueError):
        check_run_seeds([2001, 2000])
    with pytest.raises(ValueError):
        check_run_seeds([2000, 2000])
    with pytest.raises(ValueError):
        check_run_seeds([])
