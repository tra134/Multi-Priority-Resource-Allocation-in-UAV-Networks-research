"""M4 threshold report and loader, spec 19.6b (c), (d), (j): report fields, k distribution, cool-down simulation,
thresholds.json round trip and validation, inert components disabled, seed-range refusal. No network, no LLM."""

import copy
import json
import math

import numpy as np
import pytest

from uavmec.control import m4

W = 10


def series(n_cycles=4, slots=20, seed=0):
    """Synthetic validation series with a full-window flag (first W slots of the run not full)."""
    rng = np.random.default_rng(seed)
    n = n_cycles * slots
    k = rng.integers(0, 6, n).astype(float)
    return {"u": rng.random(n), "v": rng.random(n) * 0.1, "k": k, "full": np.arange(n) >= W,
            "no_emergency": rng.random(n) < 0.2}


def entry_and_report(**kw):
    s = series()
    return m4.threshold_report(s, n_cycles=4, **kw), s


def test_report_fields_complete():
    (entry, rep), _ = entry_and_report()
    for c in ("u", "v", "k"):
        for f in ("threshold", "fire_rate", "n_distinct", "inert", "reason"):
            assert f in rep["components"][c], (c, f)
    assert "tau_k_int" in rep["components"]["k"]
    assert math.isclose(sum(rep["k_distribution"].values()), 1.0)
    assert sorted(int(x) for x in rep["k_distribution"]) == list(range(W + 1))
    for f in ("v_fraction_zero", "frac_no_emergency", "union_fire_rate", "trigger_degenerate",
              "expected_calls_per_cycle_raw", "expected_calls_per_cycle_cooldown", "ttl", "n_cycles", "n_slots",
              "n_full_slots", "total_calls_raw", "total_calls_cooldown"):
        assert f in rep, f
    for f in ("q", "tau_u", "tau_v", "tau_k", "tau_k_int", "components", "inert", "trigger_degenerate", "W"):
        assert f in entry, f


def test_k_distribution_known():
    s = {"u": np.zeros(30), "v": np.zeros(30), "k": np.array([0] * 10 + [0, 0, 1, 1, 2, 2, 2, 3, 10, 10] + [0] * 10),
         "full": np.arange(30) >= 10, "no_emergency": np.zeros(30, bool)}
    d = m4.k_distribution(s["k"], s["full"], W)
    assert d["0"] == pytest.approx(12 / 20) and d["1"] == pytest.approx(2 / 20) and d["10"] == pytest.approx(2 / 20)
    assert sum(d.values()) == pytest.approx(1.0)


def test_cooldown_simulation_hand_made():
    mask = np.array([1, 0, 1, 1, 0, 0, 1, 1, 1, 0], bool)
    assert m4.simulate_cooldown(mask, ttl=2) == 3  # fires at 0, 3, 6; blocked 1-2, 4-5, 7-8
    assert m4.simulate_cooldown(mask, ttl=0) == int(mask.sum())
    assert m4.simulate_cooldown(np.zeros(5, bool), ttl=2) == 0


def test_expected_calls_use_rule_mask():
    (entry, rep), s = entry_and_report()
    tau = {k: entry[k] for k in ("tau_u", "tau_v", "tau_k")}
    masks = m4.fire_masks(s["u"], s["v"], s["k"], s["full"], tau)
    union = np.zeros(len(s["u"]), bool)
    for c in ("u", "v", "k"):
        if c not in entry["inert"]:
            union |= masks[c]
    assert rep["expected_calls_per_cycle_raw"] == pytest.approx(union.sum() / 4)
    assert rep["expected_calls_per_cycle_cooldown"] == pytest.approx(m4.simulate_cooldown(union, 2) / 4)
    assert rep["expected_calls_per_cycle_cooldown"] <= rep["expected_calls_per_cycle_raw"]


def test_inert_flags_in_entry():
    s = series()
    s["u"] = np.full(80, 0.3)  # constant u: strict > never fires -> inert
    entry, rep = m4.threshold_report(s, n_cycles=4)
    assert "u" in entry["inert"] and entry["components"]["u"]["reason"] == "never_fires"
    assert rep["components"]["u"]["inert"] is True


def test_no_heads_u_inert():
    s = series()
    s["u"] = np.full(80, np.nan)
    entry, _ = m4.threshold_report(s, n_cycles=4, has_u=False)
    assert entry["components"]["u"]["reason"] == "no_ensemble_heads" and entry["tau_u"] is None


def doc(tmp_path, entry=None, name="runA"):
    e = entry or entry_and_report()[0][0]
    p = tmp_path / "thresholds.json"
    p.write_text(json.dumps(m4.make_thresholds_doc({name: e}, {"git_commit": "x"})))
    return p, e


def test_loader_round_trip(tmp_path):
    p, e = doc(tmp_path)
    got = m4.load_thresholds(p, "runA")
    assert got["tau_v"] == e["tau_v"] and got["tau_k_int"] == e["tau_k_int"] and got["inert"] == e["inert"]
    trig = m4.trigger_from_thresholds(p, "runA")
    assert isinstance(trig, m4.HybridTrigger)
    assert trig.tau_v == pytest.approx(e["tau_v"]) and trig.tau_k_int == e["tau_k_int"]


def test_inert_components_disabled_when_applied(tmp_path):
    e = copy.deepcopy(entry_and_report()[0][0])
    e["components"]["k"].update(inert=True, reason="fire_rate_above_50pct", fire_rate=0.9)
    e["inert"] = ["k"]
    e["trigger_degenerate"] = m4.trigger_degenerate(e["union_rate_noninert"])
    p, _ = doc(tmp_path, e)
    trig = m4.trigger_from_thresholds(p, "runA")
    assert "k" in trig.inert
    assert not trig.components(0.0, 0.0, W, True)["k"]  # k = W would fire if active


@pytest.mark.parametrize("mut", [
    lambda d: d.update(schema="other"),
    lambda d: d.pop("checkpoints"),
    lambda d: d["checkpoints"]["runA"].pop("tau_v"),
    lambda d: d["checkpoints"]["runA"].update(tau_v=float("nan")),
    lambda d: d["checkpoints"]["runA"].update(tau_k=float("inf")),
    lambda d: d["checkpoints"]["runA"].update(tau_k_int=d["checkpoints"]["runA"]["tau_k_int"] + 1),
    lambda d: d["checkpoints"]["runA"].update(inert=["u"]),  # flags inconsistent with components
    lambda d: d["checkpoints"]["runA"]["components"]["v"].update(inert=True, reason="never_fires"),
    lambda d: d["checkpoints"]["runA"]["components"]["v"].update(fire_rate=0.9),  # 0.9 > 50% but not flagged
])
def test_loader_rejects_malformed(tmp_path, mut):
    p, _ = doc(tmp_path)
    d = json.loads(p.read_text())
    mut(d)
    p.write_text(json.dumps(d, allow_nan=True))
    with pytest.raises(ValueError):
        m4.load_thresholds(p, "runA")


def test_loader_rejects_unknown_checkpoint_and_missing_file(tmp_path):
    p, _ = doc(tmp_path)
    with pytest.raises(ValueError):
        m4.load_thresholds(p, "nope")
    with pytest.raises(ValueError):
        m4.load_thresholds(tmp_path / "missing.json", "runA")
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(ValueError):
        m4.load_thresholds(tmp_path / "bad.json", "runA")


def test_seed_range_refusal():
    assert m4.validation_seeds(2000, 100) == list(range(2000, 2100))
    assert m4.validation_seeds(2000, 2) == [2000, 2001]
    for start, n in ((1999, 2), (2050, 51), (8000, 1), (5000, 1), (2000, 0)):
        with pytest.raises(ValueError):
            m4.validation_seeds(start, n)


# ------------------------------------------------------------------------------------------------ review additions
def test_loader_rejects_null_tau_u_when_u_not_inert(tmp_path):
    p, _ = doc(tmp_path)
    d = json.loads(p.read_text())
    assert not d["checkpoints"]["runA"]["components"]["u"]["inert"]
    d["checkpoints"]["runA"]["tau_u"] = None
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="tau_u"):
        m4.load_thresholds(p, "runA")


def test_fire_masks_equal_hybrid_trigger_at_equality_edges():
    tau = {"tau_u": 0.5, "tau_v": 0.04, "tau_k": 8.0}
    u = np.array([0.5, 0.51, 0.49, 0.5, 0.9, 0.1])
    v = np.array([0.04, 0.0, 0.041, 0.04, 0.0, 0.0])
    k = np.array([8, 7, 9, 8, 7, 8])
    full = np.array([True, True, True, False, True, False])
    masks = m4.fire_masks(u, v, k, full, tau)
    trig = m4.HybridTrigger(**tau)
    for i in range(len(u)):
        c = trig.components(u[i], v[i], int(k[i]), bool(full[i]))
        assert {n: bool(masks[n][i]) for n in "uvk"} == c, i
    assert not masks["u"][0] and not masks["v"][0] and masks["k"][0]  # strict, strict, >=


def test_fire_rates_reuse_fire_masks():
    s = series(seed=3)
    tau = m4.compute_thresholds(s["u"], s["v"], s["k"], s["full"])
    masks = m4.fire_masks(s["u"], s["v"], s["k"], s["full"], tau)
    r = m4.fire_rates(s["u"], s["v"], s["k"], s["full"], tau)
    nf = s["full"].sum()
    assert r["u"] == pytest.approx(masks["u"].mean())
    assert r["v"] == pytest.approx(masks["v"].sum() / nf) and r["k"] == pytest.approx(masks["k"].sum() / nf)


def test_report_excludes_inert_component_from_union_and_calls():
    s = series(seed=5)
    s["u"] = np.full(80, 0.3)  # u inert (never fires)
    entry, rep = m4.threshold_report(s, n_cycles=4)
    assert entry["inert"] == ["u"]
    tau = {k: entry[k] for k in ("tau_u", "tau_v", "tau_k")}
    m = m4.fire_masks(s["u"], s["v"], s["k"], s["full"], tau)
    union = m["v"] | m["k"]
    assert entry["union_rate_noninert"] == pytest.approx(union.mean())
    assert rep["total_calls_raw"] == int(union.sum())
    assert rep["total_calls_cooldown"] == m4.simulate_cooldown(union, 2)
    assert rep["union_fire_rate"] == pytest.approx(union.mean())


def test_frac_no_emergency_and_v_fraction_zero_values():
    n = 30
    v = np.zeros(n)
    v[20:] = 0.1  # all-slot zero fraction 20/30; full-slot (slots 10..29) zero fraction 10/20
    ne = np.zeros(n, bool)
    ne[:6] = True
    s = {"u": np.linspace(0, 1, n), "v": v, "k": np.arange(n) % 3, "full": np.arange(n) >= 10, "no_emergency": ne}
    _, rep = m4.threshold_report(s, n_cycles=3)
    assert rep["frac_no_emergency"] == pytest.approx(6 / 30)
    assert rep["v_fraction_zero"] == pytest.approx(0.5)
    assert rep["components"]["v"]["fraction_zero"] == pytest.approx(0.5)


class _FakeEnv:
    def __init__(self, n_slots=4):
        self.cfg = type("C", (), {"n_slots": n_slots, "ood_scenario": None})()

    def reset(self, seed):
        return 0, {"state": 0}

    def set_directive(self, d):
        pass

    def step(self, acts):
        from types import SimpleNamespace
        o = [SimpleNamespace(task_class=0, success=False)]
        return 0, 0.0, False, False, {"state": 0, "outcomes": o}


class _FakeLearner:
    def uncertainty(self, state):
        return 0.1

    def act(self, obs, state, explore=False):
        return []


def test_window_carries_across_episodes_full_only_after_W_slots():
    ser = m4.collect_validation_series(_FakeEnv(4), _FakeLearner(), [2000, 2001, 2002, 2003])  # 16 slots, W = 10
    assert list(ser["full"]) == [False] * 10 + [True] * 6
    assert ser["k"][10] == 10 and ser["k"][3] == 3  # k carried over the episode boundary at slot 4


def test_loader_validates_q_W_rates_and_types(tmp_path):
    for mut in (lambda e: e.update(q=0.9), lambda e: e.update(W=0), lambda e: e["components"]["v"].update(fire_rate=1.5),
                lambda e: e.update(inert=[1]), lambda e: e["components"].update(v=5),
                lambda e: e.update(components=[])):
        e = copy.deepcopy(entry_and_report()[0][0])
        mut(e)
        p, _ = doc(tmp_path, e)
        with pytest.raises(ValueError):
            m4.load_thresholds(p, "runA")


def test_trigger_exposes_degenerate_flag_without_raising(tmp_path):
    e = copy.deepcopy(entry_and_report()[0][0])
    for c in ("u", "v", "k"):
        e["components"][c].update(inert=True, reason="never_fires", fire_rate=0.0)
    e["inert"] = ["u", "v", "k"]
    e["union_rate_noninert"] = 0.0
    e["trigger_degenerate"] = True
    p, _ = doc(tmp_path, e)
    trig = m4.trigger_from_thresholds(p, "runA")
    assert trig.trigger_degenerate is True
    p2, _ = doc(tmp_path)
    assert m4.trigger_from_thresholds(p2, "runA").trigger_degenerate is False


def test_script_refuses_nonempty_out(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("m4thr", Path(__file__).resolve().parents[1] / "scripts" / "m4_thresholds.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    (tmp_path / "other.txt").write_text("x")
    with pytest.raises(SystemExit):
        mod.main(["--runs", "nonexistent", "--out", str(tmp_path)])


def test_union_excludes_inert_component_that_would_fire():
    s = series(seed=7)
    s["k"] = np.where(np.arange(80) % 5 == 4, 6.0, 10.0)  # k = 10 on 80% of slots: tau_k = 10, fire rate > 50%
    entry, rep = m4.threshold_report(s, n_cycles=4)
    assert entry["inert"] == ["k"] and entry["components"]["k"]["reason"] == "fire_rate_above_50pct"
    tau = {k: entry[k] for k in ("tau_u", "tau_v", "tau_k")}
    m = m4.fire_masks(s["u"], s["v"], s["k"], s["full"], tau)
    assert m["k"].sum() > 0
    union = m["u"] | m["v"]
    with_k = union | m["k"]
    assert with_k.sum() > union.sum()
    assert entry["union_rate_noninert"] == pytest.approx(union.mean())
    assert rep["union_fire_rate"] == pytest.approx(union.mean())
    assert rep["total_calls_raw"] == int(union.sum())
    assert rep["total_calls_cooldown"] == m4.simulate_cooldown(union, 2)


def test_loader_rejects_tampered_trigger_degenerate_only(tmp_path):
    p, _ = doc(tmp_path)
    d = json.loads(p.read_text())
    assert d["checkpoints"]["runA"]["trigger_degenerate"] is False
    d["checkpoints"]["runA"]["trigger_degenerate"] = True
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="trigger_degenerate"):
        m4.load_thresholds(p, "runA")
