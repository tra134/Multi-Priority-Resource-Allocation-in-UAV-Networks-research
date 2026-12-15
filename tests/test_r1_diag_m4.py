"""Diagnostic of stronger slow-loop actions S1-S3 (src/uavmec/control/m4_strong.py, scripts/r1_diag_m4.py).

Written before the code. Policy-level tests use seeds 1000-1099. The one reproduction test runs the unchanged
config 9 arm on 3 validation seeds and compares with a stored artifact; it runs no S1-S3 arm on validation seeds.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from uavmec.agents import residual_m2 as r
from uavmec.config import load_config
from uavmec.control import m4_strong as ms
from uavmec.env.lin_env import LinMECEnv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
CFG33 = "configs/lin2025_v3_3.yaml"
C9 = r.DirectiveV2(2.0, frozenset(), 5, "rule")
HAVE = (ROOT / "results/r1_thresholds_2026-12-14/thresholds.json").is_file() and all(
    (ROOT / f"results/r1_m3_train_2026-12-14/seed{i}/final.pt").is_file() for i in range(3)) and (
    ROOT / "results/r1_select_rule_2026-12-14/per_episode.csv").is_file()
needs = pytest.mark.skipif(not HAVE, reason="gitignored results missing")


@pytest.fixture(scope="module")
def d():
    spec = importlib.util.spec_from_file_location("r1_diag_m4", ROOT / "scripts" / "r1_diag_m4.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def env33():
    return LinMECEnv(load_config(CFG33), sic=True, mode="POS")


def key(a):
    return (a.target, a.subcarrier, round(a.power_frac, 12), a.bw_frac)


def slots(env, seed=1000, n=25):
    """(env, obs) for n slots of an episode advanced with the stock M2 (the policy under test is called on each)."""
    obs, _ = env.reset(seed=seed)
    stock = r.ResidualM2(2.0, 3.0, 2.0)
    for _ in range(n):
        yield obs
        obs, *_ = env.step(stock.act(env, obs, None))


def classes(env):
    from uavmec.baselines.policies import _class_of

    return [_class_of(env, n) for n in range(env.cfg.n_sensors)]


def test_default_directive_is_bit_identical_to_frozen_policy():
    env, base, strong = env33(), r.ResidualM2(2.0, 3.0, 2.0), ms.StrongM2(2.0, 3.0, 2.0, 0.25)
    for obs in slots(env):
        for dr in (None, r.DEFAULT_DIRECTIVE_V2):
            assert [key(a) for a in strong.act(env, obs, None, directive=dr)] == \
                   [key(a) for a in base.act(env, obs, None, directive=dr)]


def test_config9_with_scale_one_is_bit_identical_to_frozen_policy():
    env, base, strong = env33(), r.ResidualM2(2.0, 3.0, 2.0), ms.StrongM2(2.0, 3.0, 2.0, 1.0)
    for obs in slots(env):
        assert [key(a) for a in strong.act(env, obs, None, directive=C9)] == \
               [key(a) for a in base.act(env, obs, None, directive=C9)]


def test_s2_is_the_existing_directive_with_one_reserved_carrier():
    arb, scale = ms.arm_parts("S2")
    dr = arb.decide({"n_subcarriers": 4})
    assert scale == 1.0 and dr.gamma_emg == 2.0 and dr.ttl_slots == 5 and len(dr.reserved_subcarriers) == 1
    env, base, strong = env33(), r.ResidualM2(2.0, 3.0, 2.0), ms.StrongM2(2.0, 3.0, 2.0, scale)
    m = env.cfg.n_subcarriers
    for obs in slots(env):
        got = strong.act(env, obs, None, directive=r.DirectiveV2(2.0, frozenset({m - 1}), 5, "rule"))
        ref = base.act(env, obs, None, directive=r.DirectiveV2(2.0, frozenset({m - 1}), 5, "rule"))
        assert [key(a) for a in got] == [key(a) for a in ref]
        cl = classes(env)
        assert all(a.subcarrier == m - 1 for a, c in zip(got, cl, strict=True) if c == 0 and a.target > 0)


def test_s1_changes_normal_sensors_only_and_never_adds_offloads():
    env, base, strong = env33(), r.ResidualM2(2.0, 3.0, 2.0), ms.StrongM2(2.0, 3.0, 2.0, 0.25)
    changed = 0
    for obs in slots(env, n=60):
        cl = classes(env)
        got, ref = strong.act(env, obs, None, directive=C9), base.act(env, obs, None, directive=C9)
        for n, (a, b) in enumerate(zip(got, ref, strict=True)):
            if key(a) != key(b):
                assert cl[n] == 2
                assert a.target == 0 and a.power_frac == 0.0 or a.target > 0 and b.target > 0 or b.target == 0
                changed += cl[n] == 2
    assert changed > 0  # the stronger action does something on the calibration seed


def test_expiry_no_leak_and_exception_safe():
    env, base, strong = env33(), r.ResidualM2(2.0, 3.0, 2.0), ms.StrongM2(2.0, 3.0, 2.0, 0.25)
    for obs in slots(env, n=40):
        strong.act(env, obs, None, directive=C9)
        assert strong._strong is False
        after = strong.act(env, obs, None, directive=r.DEFAULT_DIRECTIVE_V2)
        assert [key(a) for a in after] == [key(a) for a in base.act(env, obs, None)]
    obs, _ = env.reset(seed=1001)
    with pytest.raises(ValueError):  # wrong residual shape raises inside the parent act
        strong.act(env, obs, None, residual=np.zeros((1, 2)), directive=C9)
    assert strong._strong is False


def test_runtime_expiry_returns_the_default_object():
    rt = r.ArbiterRuntimeV2(r.rule_from_config(9))
    rt.submit(r.rule_from_config(9).decide({"n_subcarriers": 4}), 10, 0.0, {"n_subcarriers": 4})
    assert ms.directive_in_force(rt.directive_for_slot(14)) and not ms.directive_in_force(rt.directive_for_slot(15))
    assert not ms.directive_in_force(None)


def test_variants_are_exactly_s1_s2_s3():
    assert ms.VARIANTS == {"S1": (2.0, 0, 5, 0.25), "S2": (2.0, 1, 5, 1.0), "S3": (2.0, 1, 5, 0.25)}
    assert r.M4_RULE_GRID[9] == (2.0, 0, 5)  # config 9 is the base of all three
    with pytest.raises(ValueError):
        ms.StrongM2(normal_scale=0.0)


# ------------------------------------------------------------------------------------------------ runner
@pytest.mark.parametrize("bad", [[9000], [5000], [1000], [2100], [1999], [], [2001, 2000], [2000, 2000], [2099, 9000]])
def test_only_validation_seeds(d, bad, tmp_path):
    with pytest.raises(ValueError):
        d.check_seeds(bad)
    with pytest.raises(ValueError):
        d.run_diag(tmp_path / "o", bad, runner=lambda *a: [])
    assert not (tmp_path / "o").exists()


def test_never_overwrites(d, tmp_path):
    with pytest.raises(FileExistsError):
        d.run_diag(tmp_path, [2000], runner=lambda *a: [])


def test_refuses_unknown_arm_or_mode(d, tmp_path):
    with pytest.raises(ValueError):
        d.run_diag(tmp_path / "a", [2000], arms=["S9"], runner=lambda *a: [])
    with pytest.raises(ValueError):
        d.run_diag(tmp_path / "b", [2000], modes=["O9"], runner=lambda *a: [])


def _fake(d, shift=None):
    """Synthetic rows (not environment outcomes) with known arm offsets, to test the report."""
    shift = shift or {}

    def runner(arm, mode, ck, seeds, trigger_factory):
        out = []
        for s in seeds:
            base = 0.5 + 0.001 * (s - 2000) + (0.1 if mode == "O1" else 0.0)
            x = base + shift.get(arm, 0.0)
            out.append({"seed": s, "ws": x, "success_E": x, "success_I": x, "success_N": x, "window_success_E": x,
                        "window_n_E": 5 if mode != "nominal" else 0, "violations": 0, "cap_violations": 0,
                        "reserved_violations": 0, "gamma_violations": 0, "n_triggers": 1, "n_directive_slots": 5})
        return out
    return runner


def test_report_and_manifest(d, tmp_path):
    shift = {"M2+M3'+M4'-Rule": 0.01, "S1": 0.03, "S2": 0.02, "S3": 0.05}
    rep = d.run_diag(tmp_path / "o", [2000, 2001, 2002], modes=["nominal", "O1", "O2"], runner=_fake(d, shift),
                     trigger_factory=lambda ck: None, check_inputs=False)
    c = rep["differences"]["S1_minus_M2+M3'"]
    assert c["window_success_E_ood"]["mean"] == pytest.approx(0.03) and c["ws_nominal"]["n"] == 3
    assert rep["differences"]["S3_minus_config9"]["window_success_E_ood"]["mean"] == pytest.approx(0.04)
    assert rep["differences"]["S1_minus_M2+M3'"]["window_success_E_ood"]["n"] == 2 * 3
    assert set(rep["differences"]["S1_minus_M2+M3'"]) >= {"ws_nominal", "ws_ood", "success_E_nominal", "success_E_ood",
                                                          "success_I_ood", "success_N_ood", "window_success_E_ood"}
    assert "ci_lo" in c["ws_ood"] and rep["g_e4"]["S3"]["violations"] == 0
    man = __import__("json").loads((tmp_path / "o" / "manifest.json").read_text())
    assert man["llm_client"] == "none" and man["completed"] is True and man["seeds"] == [2000, 2001, 2002]
    assert {"git_commit", "git_dirty", "timestamp", "inputs_sha256"} <= set(man)
    per = pd.read_csv(tmp_path / "o" / "per_episode.csv")
    assert set(per["arm"]) == set(d.ARMS) and len(per) == 5 * 3 * 3 * 3 and (tmp_path / "o" / "report.json").is_file()


def test_failed_run_leaves_incomplete_manifest(d, tmp_path):
    def boom(*a):
        raise RuntimeError("x")
    with pytest.raises(RuntimeError):
        d.run_diag(tmp_path / "o", [2000], modes=["nominal"], runner=boom, check_inputs=False)
    assert __import__("json").loads((tmp_path / "o" / "manifest.json").read_text())["completed"] is False


def test_no_label_reading_trigger_is_offered(d):
    import inspect

    src = inspect.getsource(d)
    assert "info[\"ood\"]" not in src and "['ood']" not in src and ".get(\"ood\")" not in src


@needs
def test_real_arms_count_safety_and_accept_an_injected_trigger(d):
    from uavmec.control.m4 import HybridTrigger

    always = lambda ck: HybridTrigger(-1.0, 1e9, 1e9, inert=("v", "k"))  # fires on u > -1
    ck = d.rt.M3_RUNS[0]
    for arm in d.ARMS[1:]:
        rows = d.run_arm(arm, "nominal", ck, [1000], always)
        assert rows[0]["n_directive_slots"] > 0 and rows[0]["n_triggers"] > 0
        assert all(rows[0][c] == 0 for c in ("violations", "cap_violations", "reserved_violations", "gamma_violations"))
    inert = d.run_arm("M2+M3'", "nominal", ck, [1000], always)
    assert inert[0]["n_directive_slots"] == 0 and inert[0]["n_triggers"] == 0


@needs
def test_unchanged_config9_reproduces_the_stored_selection_rows(d):
    ck, seeds = d.rt.M3_RUNS[0], [2000, 2001, 2002]
    st = pd.read_csv(ROOT / "results/r1_select_rule_2026-12-14/per_episode.csv")
    st = st[st["checkpoint"] == ck]
    for arm, (sa, cfg) in {"M2+M3'+M4'-Rule": ("arm6", 9), "M2+M3'": ("arm5", -1)}.items():
        ref = st[(st["arm"] == sa) & (st["config"] == cfg) & st["seed"].isin(seeds)].sort_values("seed")
        rows = d.run_arm(arm, "nominal", ck, seeds, None)
        for c in ("ws", "success_E", "n_triggers", "violations"):
            assert np.allclose([x[c] for x in rows], ref[c].to_numpy(), rtol=0, atol=1e-12), (arm, c)


# ------------------------------------------------------------------------------------------------ additions (review)
def _slots_fake(n=6):
    """Slot records (synthetic) with known firing components for thresholds tau_u=1, tau_v=1, tau_k=2."""
    spec = [(2.0, 0.0, 0, False, True), (0.0, 2.0, 0, True, True), (0.0, 0.0, 3, True, True),
            (2.0, 2.0, 0, True, True), (0.0, 0.0, 0, True, False), (2.0, 0.0, 0, True, False)]
    return [{"seed": 2000, "t": i, "t_abs": i, "u": u, "v": v, "k": k, "full": f, "fired": fired, "source": "rule",
             "gamma_emg": 2.0} for i, (u, v, k, f, fired) in enumerate(spec[:n])]


def test_fire_counts_by_component(d):
    from uavmec.control.m4 import HybridTrigger

    f = d.fire_counts(_slots_fake(), HybridTrigger(1.0, 1.0, 2.0))
    assert f == {"total": 4, "u": 1, "v": 1, "k": 1, "multiple": 1, "other": 0}
    assert d.fire_counts(_slots_fake(), object()) == {"total": 4}  # no components: totals only
    assert d.fire_counts(_slots_fake(), None) == {"total": 4}


def _runner_with_slots(d, base):
    from uavmec.control.m4 import HybridTrigger

    trig = HybridTrigger(1.0, 1.0, 2.0)

    def runner(arm, mode, ck, seeds, tf):
        return base(arm, mode, ck, seeds, tf), _slots_fake(), trig
    return runner


def test_per_slot_partial_and_slow_loop_summary(d, tmp_path):
    rep = d.run_diag(tmp_path / "o", [2000, 2001], modes=["nominal", "O1"], arms=[d.ARMS[0], "S1"],
                     runner=_runner_with_slots(d, _fake(d)), check_inputs=False)
    slot = pd.read_csv(tmp_path / "o" / "per_slot.csv")
    assert {"arm", "mode", "checkpoint", "u", "v", "k", "fired", "gamma_emg"} <= set(slot.columns)
    assert len(slot) == 2 * 2 * 3 * 6 and set(slot["arm"]) == {d.ARMS[0], "S1"}
    part = pd.read_csv(tmp_path / "o" / "per_episode.partial.csv")
    assert len(part) == 2 * 2 * 3 * 2
    c = rep["slow_loop"]["S1"]["O1"]
    assert c["mean_n_triggers"] == 1 and c["mean_n_directive_slots"] == 5 and c["episodes"] == 6
    assert c["fires_by_component"] == {"total": 4 * 3, "u": 3, "v": 3, "k": 3, "multiple": 3, "other": 0}


def test_summary_totals_only_without_components(d, tmp_path):
    rep = d.run_diag(tmp_path / "o", [2000], modes=["nominal"], arms=["S1"], runner=_fake(d), check_inputs=False)
    assert rep["slow_loop"]["S1"]["nominal"]["fires_by_component"] == {"total": 3}
    assert not (tmp_path / "o" / "per_slot.csv").exists()


def test_pairing_check_runs_one_seed_first_and_catches_a_mismatch(d, tmp_path):
    calls = []
    base = _fake(d)

    def runner(arm, mode, ck, seeds, tf):
        calls.append(len(seeds))
        rows = base(arm, mode, ck, seeds, tf)
        if arm == "S2":
            for x in rows:
                x["window_n_E"] += 1
        return rows
    with pytest.raises(ValueError, match="pairing"):
        d.run_diag(tmp_path / "o", [2000, 2001], modes=["O1"], arms=["S1", "S2"], runner=runner, check_inputs=False)
    assert set(calls) == {1}  # failed on the one-seed check, before any long job
    assert not (tmp_path / "o" / "per_episode.csv").exists()
    assert __import__("json").loads((tmp_path / "o" / "manifest.json").read_text())["completed"] is False
    assert "pairing" in (tmp_path / "o" / "errors.txt").read_text()


def test_late_crash_keeps_finished_jobs_and_stays_incomplete(d, tmp_path):
    base, n = _fake(d), []

    def runner(arm, mode, ck, seeds, tf):
        n.append(1)
        if arm == "S2" and len(seeds) > 1:
            raise RuntimeError("late")
        return base(arm, mode, ck, seeds, tf)
    with pytest.raises(RuntimeError):
        d.run_diag(tmp_path / "o", [2000, 2001], modes=["O1"], arms=["S1", "S2"], runner=runner, check_inputs=False,
                   check_pairs=False)
    part = pd.read_csv(tmp_path / "o" / "per_episode.partial.csv")
    assert set(part["arm"]) == {"S1"} and len(part) == 3 * 2
    assert __import__("json").loads((tmp_path / "o" / "manifest.json").read_text())["completed"] is False
    assert not (tmp_path / "o" / "per_episode.csv").exists()


def test_old_interfaces_unchanged(d):
    import inspect

    assert list(inspect.signature(d.run_arm).parameters)[:5] == ["arm", "mode", "ck", "seeds", "trigger_factory"]
    assert list(inspect.signature(d.run_diag).parameters)[:7] == ["out", "seeds", "modes", "arms", "trigger_factory",
                                                                  "runner", "check_inputs"]


@needs
def test_real_run_arm_full_returns_slots_and_trigger(d):
    from uavmec.control.m4 import HybridTrigger

    ck = d.rt.M3_RUNS[0]
    rows, slots, trig = d.run_arm_full("S1", "nominal", ck, [1000], lambda c: HybridTrigger(-1.0, 1e9, 1e9, inert=("v", "k")))
    assert len(rows) == 1 and len(slots) == env33().cfg.n_slots and set(d.SLOT_COLUMNS[3:]) <= set(slots[0]) and hasattr(trig, "components")
    f = d.fire_counts(slots, trig)
    assert f["total"] == rows[0]["n_triggers"] and f["u"] == f["total"]
    assert d.run_arm("S1", "nominal", ck, [1000], lambda c: HybridTrigger(-1.0, 1e9, 1e9, inert=("v", "k")))[0]["ws"] == rows[0]["ws"]
