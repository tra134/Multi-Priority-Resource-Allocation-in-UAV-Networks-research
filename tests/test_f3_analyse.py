"""Failing-first tests for scripts/f3_analyse.py (spec 19.7 Statistics, Primary metric, Hypotheses).

API under test (pure functions; synthetic frames only, no results/ data):

  MODES: one constant, ("nominal", "emergency_surge", "cpu_drop", "load_concentration"). OOD = MODES[1:].
      per_episode rows carry these long mode names. Reference rows (S5, DecOppPacedPrio, ...) have
      checkpoint "none" (one row per mode and seed); A0/A1/A2 rows have one row per checkpoint.
  TOL = 1e-9: threshold tolerance, so mean >= threshold - 1e-9 counts as reaching the threshold.
  paired(per, arm_a, arm_b, metric, modes, drop_empty_window=None) -> dict(diff, n_pairs, n_dropped)
      per-(mode, seed) (a - b), each arm averaged over the checkpoints it has (arms with checkpoint
      "none" have one row). Rows may come in any order; modes are concatenated in the order given.
      n_pairs = pairs before dropping (modes x seeds), n_dropped = pairs removed, len(diff) = n_pairs - n_dropped.
      drop_empty_window None -> True iff metric == "window_success_E"; True drops a pair iff window_n_E == 0
      (so the WS guardrail can use the same dropped set as the primary metric). window_n_E must be equal
      across checkpoints and arms: AssertionError otherwise. Missing arm or mode -> KeyError. Duplicate
      (arm, mode, checkpoint, seed) row, or a seed present in one arm but not the other -> ValueError.
      Every pair dropped -> ValueError.
  paired_diff(per, arm_a, arm_b, metric, modes, drop_empty_window=None) -> np.ndarray   (paired(...)["diff"])
  ci(diff) -> (lo, hi): metrics.bootstrap_ci(diff, n_boot=10000, alpha=0.05, seed=0).
  hypothesis(diff, threshold) -> dict(mean, ci_lo, ci_hi, passes): passes iff mean >= threshold - TOL and ci_lo > 0.
  guardrail(ws_diff_nominal, ws_diff_ood) -> dict(passes, nominal_mean, ood_mean, ...):
      passes iff both means >= -0.010 - TOL (CI reported, not a condition). ood_mean is the mean over pooled pairs.
  h_m1(per, inert=frozenset(), not_measured=False) -> dict(status, primary, guardrail, untested_checkpoints,
      remaining): A1 - A0 on pooled OOD window_success_E >= 0.030 and guardrail(A1 - A0 WS, nominal not dropped,
      pooled OOD dropped on the primary's set). primary has n_pairs, n_dropped; guardrail has ood_n_pairs,
      ood_n_dropped. not_measured is ignored by H-M1.
  h_m2(per, inert=frozenset(), not_measured=False) -> same shape: A2 - A1 primary >= 0.020, guardrail(A2 - A0 WS).
      not_measured -> status "untested".
  inert (set of checkpoint ids): headline computed on the arms as run (all checkpoints) and untested_checkpoints
      lists the inert ids (sorted). remaining is None if inert is empty or all checkpoints are inert, else a block
      (status, primary, guardrail, n_checkpoints) on the non-inert checkpoints only. All inert -> status "untested".
  h_m4(per, ref_arm) -> dict(nominal={ws, success_E}, ood={ws, window_success_E, success_E}), each a dict
      (mean, ci_lo, ci_hi, ...) of A2 - ref_arm; nominal uses success_E (window metrics are NaN there); no
      threshold, no "status", no "passes".
  g_e4(per) -> "safe" | "unsafe": unsafe iff violations or reserved_violations > 0 in any A1, A2 or S5 row
      (A0 ignored); NaN in either column of those rows -> ValueError.
  status is one of "pass", "fail", "untested".
"""

from __future__ import annotations

import functools
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uavmec.eval.metrics import bootstrap_ci

ARMS = ["A0", "A1", "A2"]
CKPTS = [0, 1, 2]
TOL = 1e-9


@functools.cache
def _load():
    path = ROOT / "scripts" / "f3_analyse.py"
    assert path.exists(), "scripts/f3_analyse.py is missing"
    spec = importlib.util.spec_from_file_location("f3_analyse", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["f3_analyse"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def f3():
    return _load()


def all_modes():
    return list(_load().MODES)


def ood():
    return list(_load().MODES[1:])


def frame(value, n_seeds=10, arms=ARMS, modes=None, ref_arms=(), n_e=None, viol=lambda *a: 0):
    """value(arm, mode, ckpt, seed) -> (ws, window_success_E). One row per (arm, mode, checkpoint, seed);
    arms in ref_arms get a single row with checkpoint "none". success_E = 0.5 * wse + 0.1 (differs from the
    window metric on purpose); nominal rows have window_n_E 0 and window_success_E NaN."""
    modes = all_modes() if modes is None else modes
    n_e = n_e or (lambda mode, s: 0 if mode == "nominal" else 5)
    rows = []
    for arm in arms:
        for mode in modes:
            for c in (["none"] if arm in ref_arms else CKPTS):
                for s in range(n_seeds):
                    ws, wse = value(arm, mode, c, s)
                    n = n_e(mode, s)
                    rows.append({
                        "arm": arm, "mode": mode, "checkpoint": c, "seed": 8000 + s, "ws": ws,
                        "success_E": 0.5 * wse + 0.1, "window_success_E": (wse if n > 0 else np.nan),
                        "window_n_E": n, "violations": viol(arm, mode, c, s), "reserved_violations": 0,
                    })
    return pd.DataFrame(rows)


def const(ws=None, wse=None):
    ws = ws or {"A0": 0.5, "A1": 0.5, "A2": 0.5, "S5": 0.5}
    wse = wse or {"A0": 0.5, "A1": 0.5, "A2": 0.5, "S5": 0.5}
    return lambda arm, mode, c, s: (ws[arm], wse[arm])


def test_modes_constant(f3):
    assert tuple(f3.MODES) == ("nominal", "emergency_surge", "cpu_drop", "load_concentration")


# ---------- paired_diff ----------

def test_paired_diff_exact_mean(f3):
    per = frame(const(wse={"A0": 0.50, "A1": 0.60, "A2": 0.60}))
    d = f3.paired_diff(per, "A1", "A0", "window_success_E", ["emergency_surge"])
    assert d.shape == (10,)
    assert np.allclose(d, 0.10)


def test_paired_diff_averages_checkpoints_before_differencing(f3):
    def v(arm, mode, c, s):
        return (0.5, {"A0": 0.4, "A1": [0.2, 0.5, 0.8][c], "A2": 0.4}[arm])
    d = f3.paired_diff(frame(v), "A1", "A0", "window_success_E", ["cpu_drop"])
    assert d.shape == (10,)  # 10 seeds, not 30 rows
    assert np.allclose(d, 0.1)


def test_paired_diff_per_seed_values_and_row_order_invariance(f3):
    def v(arm, mode, c, s):
        return (0.5, {"A0": 0.0, "A1": s / 100, "A2": 0.0}[arm])
    per = frame(v)
    d = f3.paired_diff(per, "A1", "A0", "window_success_E", ["cpu_drop"])
    assert np.allclose(d, np.arange(10) / 100)
    shuffled = per.sample(frac=1, random_state=0).reset_index(drop=True)
    assert not shuffled.equals(per)
    d2 = f3.paired_diff(shuffled, "A1", "A0", "window_success_E", ["cpu_drop"])
    assert np.allclose(d2, np.arange(10) / 100)
    d3 = f3.paired_diff(shuffled, "A1", "A0", "window_success_E", ood())
    assert np.allclose(d3, np.tile(np.arange(10) / 100, 3))


def test_paired_diff_reference_arm_without_checkpoints(f3):
    def v(arm, mode, c, s):
        return (0.5, {"A0": 0.4, "A1": 0.5, "A2": [0.5, 0.6, 0.7][c] if c != "none" else 0.0, "REF": 0.45}[arm])
    per = frame(v, arms=["A0", "A1", "A2", "REF"], ref_arms=("REF",))
    assert (per[per.arm == "REF"].checkpoint == "none").all()
    d = f3.paired_diff(per, "A2", "REF", "window_success_E", ood())
    assert d.shape == (30,)
    assert np.allclose(d, 0.6 - 0.45)
    d = f3.paired_diff(per, "REF", "A0", "window_success_E", ood())
    assert np.allclose(d, 0.05)


def test_pooled_ood_is_concatenation_of_three_modes(f3):
    per = frame(const(wse={"A0": 0.5, "A1": 0.6, "A2": 0.6}))
    d = f3.paired_diff(per, "A1", "A0", "window_success_E", ood())
    assert d.shape == (30,)  # 3 modes x 10 seeds (300 for the real 100 seeds)


def test_pooling_drops_pairs_without_window_emergency_tasks_and_counts_them(f3):
    per = frame(const(wse={"A0": 0.5, "A1": 0.6, "A2": 0.6}),
                n_e=lambda mode, s: 0 if (mode == "cpu_drop" and s == 0) else (0 if mode == "nominal" else 5))
    r = f3.paired(per, "A1", "A0", "window_success_E", ood())
    assert r["diff"].shape == (29,)
    assert not np.isnan(r["diff"]).any()
    assert (r["n_pairs"], r["n_dropped"]) == (30, 1)
    assert f3.paired_diff(per, "A1", "A0", "window_success_E", ood()).shape == (29,)


def test_ws_diff_is_not_dropped_by_default_but_can_use_the_primary_dropped_set(f3):
    per = frame(const(), n_e=lambda mode, s: 0 if (s == 0 or mode == "nominal") else 5)
    assert f3.paired_diff(per, "A1", "A0", "ws", ood()).shape == (30,)
    r = f3.paired(per, "A1", "A0", "ws", ood(), drop_empty_window=True)
    assert r["diff"].shape == (27,)
    assert (r["n_pairs"], r["n_dropped"]) == (30, 3)


def test_every_pair_dropped_raises(f3):
    per = frame(const(), n_e=lambda mode, s: 0)
    with pytest.raises(ValueError):
        f3.paired_diff(per, "A1", "A0", "window_success_E", ood())
    with pytest.raises(ValueError):  # nominal rows carry no window tasks at all
        f3.paired_diff(frame(const()), "A1", "A0", "window_success_E", ["nominal"])


def test_window_n_E_must_match_across_arms(f3):
    per = frame(const())
    idx = per[(per.arm == "A1") & (per["mode"] == "cpu_drop") & (per.seed == 8000)].index
    per.loc[idx, "window_n_E"] = 3
    with pytest.raises(AssertionError):
        f3.paired_diff(per, "A1", "A0", "window_success_E", ood())


def test_window_n_E_must_match_across_checkpoints(f3):
    per = frame(const())
    idx = per[(per.arm == "A1") & (per["mode"] == "cpu_drop") & (per.seed == 8000) & (per.checkpoint == 1)].index
    per.loc[idx, "window_n_E"] = 3
    with pytest.raises(AssertionError):
        f3.paired_diff(per, "A1", "A0", "window_success_E", ood())


def test_missing_arm_raises(f3):
    per = frame(const(), arms=["A0", "A1"])
    with pytest.raises(KeyError):
        f3.paired_diff(per, "A2", "A0", "ws", ["nominal"])


def test_missing_mode_raises(f3):
    per = frame(const(), modes=["nominal", "cpu_drop"])
    with pytest.raises(KeyError):
        f3.paired_diff(per, "A1", "A0", "ws", ood())


def test_duplicate_row_raises(f3):
    per = frame(const())
    per = pd.concat([per, per[(per.arm == "A1") & (per["mode"] == "cpu_drop") & (per.seed == 8003)].iloc[:1]])
    with pytest.raises(ValueError):
        f3.paired_diff(per, "A1", "A0", "ws", ood())


def test_missing_seed_in_one_arm_raises(f3):
    per = frame(const())
    per = per[~((per.arm == "A1") & (per["mode"] == "cpu_drop") & (per.seed == 8003))]
    with pytest.raises(ValueError):
        f3.paired_diff(per, "A1", "A0", "ws", ood())


# ---------- bootstrap CI and hypothesis ----------

def test_ci_uses_shared_bootstrap_10000_seed0_and_is_deterministic(f3):
    d = np.random.default_rng(5).normal(0.03, 0.05, 100)
    assert f3.ci(d) == f3.ci(d)
    assert f3.ci(d) == bootstrap_ci(d, n_boot=10000, alpha=0.05, seed=0)
    assert f3.ci(d) != bootstrap_ci(d, n_boot=10000, alpha=0.05, seed=1)


def test_hypothesis_reports_mean_and_ci(f3):
    d = np.random.default_rng(1).normal(0.05, 0.02, 100)
    h = f3.hypothesis(d, 0.03)
    lo, hi = bootstrap_ci(d, n_boot=10000, alpha=0.05, seed=0)
    assert h["mean"] == pytest.approx(d.mean())
    assert (h["ci_lo"], h["ci_hi"]) == pytest.approx((lo, hi))
    assert h["passes"] is True


def test_threshold_boundary_from_real_subtraction_passes(f3):
    assert f3.hypothesis(np.full(100, 0.53 - 0.50), 0.03)["passes"] is True
    # 0.58 - 0.56 is below 0.02 by float noise only (1e-16): the tolerance must absorb it
    d = np.full(100, 0.58 - 0.56)
    assert d[0] < 0.02
    assert f3.hypothesis(d, 0.02)["passes"] is True


def test_value_1e6_below_threshold_fails(f3):
    assert f3.hypothesis(np.full(100, 0.03 - 1e-6), 0.03)["passes"] is False
    assert f3.hypothesis(np.full(100, 0.029), 0.03)["passes"] is False


def test_ci_lower_exactly_zero_fails(f3):
    assert f3.hypothesis(np.zeros(100), 0.0)["passes"] is False


def test_mean_ok_but_ci_lower_not_positive_fails(f3):
    d = np.array([0.5] * 5 + [-0.1] * 5 + [0.0] * 90)
    assert f3.hypothesis(d, 0.0)["ci_lo"] <= 0
    assert f3.hypothesis(d, 0.0)["passes"] is False


# ---------- guardrail ----------

def test_guardrail_boundary_with_tolerance(f3):
    assert f3.guardrail(np.full(100, -0.010), np.full(300, -0.010))["passes"] is True
    d = np.full(100, 0.49 - 0.50)  # -0.010000000000000009
    assert d[0] < -0.010
    assert f3.guardrail(d, np.full(300, 0.0))["passes"] is True
    assert f3.guardrail(np.full(100, 0.0), d)["passes"] is True
    assert f3.guardrail(np.full(100, -0.010 - 1e-6), np.full(300, 0.0))["passes"] is False
    assert f3.guardrail(np.full(100, 0.0), np.full(300, -0.010 - 1e-6))["passes"] is False
    assert f3.guardrail(np.full(100, -0.011), np.full(300, 0.0))["passes"] is False


def test_guardrail_ci_is_reported_not_a_condition(f3):
    assert f3.guardrail(np.full(100, 0.0), np.full(300, 0.0))["passes"] is True


def test_guardrail_pooled_mean_is_over_pairs_not_over_mode_means(f3):
    # kept pairs: emergency_surge 10, load_concentration 10 (diff 0), cpu_drop 5 (diff -0.04: A1 0.46 vs 0.50)
    # pooled mean over 25 pairs = -0.008 (passes); mean of mode means = -0.0133 (would fail)
    def v(arm, mode, c, s):
        ws = 0.46 if (arm == "A1" and mode == "cpu_drop") else 0.50
        return ws, {"A0": 0.50, "A1": 0.56, "A2": 0.60}[arm]
    per = frame(v, n_e=lambda mode, s: 0 if (mode == "nominal" or (mode == "cpu_drop" and s < 5)) else 5)
    r = f3.h_m1(per)
    assert r["primary"]["n_pairs"] == 30 and r["primary"]["n_dropped"] == 5
    assert r["guardrail"]["ood_n_pairs"] == 30 and r["guardrail"]["ood_n_dropped"] == 5
    assert r["guardrail"]["ood_mean"] == pytest.approx(-0.008)
    assert r["guardrail"]["passes"] is True
    assert r["status"] == "pass"


# ---------- H-M1 / H-M2 ----------

def good_values(ws_a1_nominal=0.5):
    def v(arm, mode, c, s):
        wse = {"A0": 0.50, "A1": 0.56, "A2": 0.60}[arm]
        ws = {"A0": 0.5, "A1": ws_a1_nominal if mode == "nominal" else 0.5, "A2": 0.5}[arm]
        return ws, wse + 0.001 * s  # same offset for all arms: differences exact, CI lo > 0
    return v


def per_ckpt(a0, a1, a2):
    """Window success E per checkpoint index for each arm; WS constant 0.5."""
    w = {"A0": a0, "A1": a1, "A2": a2}
    return lambda arm, mode, c, s: (0.5, w[arm][c])


def test_h_m1_passes(f3):
    r = f3.h_m1(frame(good_values()))
    assert r["status"] == "pass"
    assert r["primary"]["mean"] == pytest.approx(0.06)
    assert r["untested_checkpoints"] == [] and r["remaining"] is None


def test_h_m1_fails_below_threshold(f3):
    def v(arm, mode, c, s):
        return 0.5, {"A0": 0.50, "A1": 0.52, "A2": 0.52}[arm]
    assert f3.h_m1(frame(v))["status"] == "fail"


def test_guardrail_fails_on_nominal_only_hypothesis_fails(f3):
    r = f3.h_m1(frame(good_values(ws_a1_nominal=0.48)))
    assert r["primary"]["passes"] is True
    assert r["guardrail"]["passes"] is False
    assert r["status"] == "fail"


def test_guardrail_fails_on_pooled_ood_only(f3):
    def v(arm, mode, c, s):  # cpu_drop only: -0.10 on 1/3 of the pooled pairs -> pooled mean -0.0333
        ws = 0.40 if (arm == "A1" and mode == "cpu_drop") else 0.5
        return ws, {"A0": 0.50, "A1": 0.56, "A2": 0.60}[arm]
    r = f3.h_m1(frame(v))
    assert r["guardrail"]["ood_mean"] == pytest.approx(-0.1 / 3)
    assert r["guardrail"]["nominal_mean"] == pytest.approx(0.0)
    assert r["guardrail"]["passes"] is False
    assert r["status"] == "fail"


def test_ws_guardrail_uses_the_same_dropped_set_as_the_primary(f3):
    # seed 0 has no window Emergency tasks in OOD modes; A1 collapses to WS 0.0 on exactly those pairs.
    def v(arm, mode, c, s):
        ws = 0.0 if (arm == "A1" and s == 0 and mode != "nominal") else 0.5
        return ws, {"A0": 0.50, "A1": 0.56, "A2": 0.60}[arm]
    per = frame(v, n_e=lambda mode, s: 0 if (mode == "nominal" or s == 0) else 5)
    r = f3.h_m1(per)
    assert (r["primary"]["n_pairs"], r["primary"]["n_dropped"]) == (30, 3)
    assert (r["guardrail"]["ood_n_pairs"], r["guardrail"]["ood_n_dropped"]) == (30, 3)
    assert r["guardrail"]["ood_mean"] == pytest.approx(0.0)  # not -0.05
    assert r["guardrail"]["passes"] is True
    assert r["status"] == "pass"


def test_h_m2_passes_and_uses_a2_minus_a1_with_guardrail_a2_vs_a0(f3):
    r = f3.h_m2(frame(good_values()))
    assert r["status"] == "pass"
    assert r["primary"]["mean"] == pytest.approx(0.04)


def test_h_m2_guardrail_compares_a2_with_a0_not_a1(f3):
    def v(arm, mode, c, s):
        ws = {"A0": 0.5, "A1": 0.45, "A2": 0.5}[arm]
        return ws, {"A0": 0.50, "A1": 0.56, "A2": 0.60}[arm]
    assert f3.h_m2(frame(v))["status"] == "pass"


def _h_m2_ws(a0, a1, a2):
    def v(arm, mode, c, s):
        return {"A0": a0, "A1": a1, "A2": a2}[arm], {"A0": 0.50, "A1": 0.56, "A2": 0.60}[arm] + 0.001 * s
    return v


def test_h_m2_guardrail_small_drop_vs_a0_passes_all_modes(f3):
    # A2 - A0 = -0.01 is within tolerance; primary A2 - A1 = 0.04 passes in every mode
    r = f3.h_m2(frame(_h_m2_ws(0.50, 0.40, 0.49)))
    assert r["status"] == "pass"
    assert r["guardrail"]["passes"] is True


def test_h_m2_guardrail_pass_depends_on_a0_when_a1_is_higher(f3):
    # A2 - A0 = -0.01 passes, A2 - A1 = -0.11 would fail: only an A0 baseline passes
    assert f3.h_m2(frame(_h_m2_ws(0.50, 0.60, 0.49)))["status"] == "pass"


def test_h_m2_guardrail_fails_when_a2_is_below_a0_even_if_above_a1(f3):
    # A2 - A0 = -0.05 fails; A2 - A1 = +0.05 would pass (kills the "baseline is A1" mutant)
    r = f3.h_m2(frame(_h_m2_ws(0.50, 0.40, 0.45)))
    assert r["primary"]["mean"] == pytest.approx(0.04)
    assert r["guardrail"]["passes"] is False
    assert r["status"] == "fail"


def test_h_m2_fails_below_threshold(f3):
    def v(arm, mode, c, s):
        return 0.5, {"A0": 0.50, "A1": 0.56, "A2": 0.57}[arm]
    assert f3.h_m2(frame(v))["status"] == "fail"


# ---------- not_measured and inert checkpoints ----------

def test_not_measured_makes_h_m2_untested(f3):
    r = f3.h_m2(frame(good_values()), inert=set(), not_measured=True)
    assert r["status"] == "untested"
    assert r["status"] not in ("pass", "fail")


def test_h_m1_ignores_not_measured(f3):
    assert f3.h_m1(frame(good_values()), inert=set(), not_measured=True)["status"] == "pass"


def test_empty_inert_and_measured_is_not_untested(f3):
    for r in (f3.h_m1(frame(good_values()), inert=set()), f3.h_m2(frame(good_values()), inert=set(), not_measured=False)):
        assert r["status"] in ("pass", "fail")
        assert r["untested_checkpoints"] == []
        assert r["remaining"] is None


def test_all_inert_makes_both_hypotheses_untested(f3):
    per = frame(good_values())
    for r in (f3.h_m1(per, inert={0, 1, 2}), f3.h_m2(per, inert={0, 1, 2})):
        assert r["status"] == "untested"
        assert r["untested_checkpoints"] == [0, 1, 2]
        assert r["remaining"] is None


def test_inert_checkpoint_headline_on_arms_as_run_plus_remaining_block_h_m1(f3):
    # A1 checkpoint 2 is bad: headline (3 checkpoints) mean diff 0.0067 fails, remaining {0,1} 0.06 passes
    per = frame(per_ckpt([0.5] * 3, [0.56, 0.56, 0.40], [0.5] * 3))
    r = f3.h_m1(per, inert={2})
    assert r["untested_checkpoints"] == [2]
    assert r["status"] == "fail"
    assert r["primary"]["mean"] == pytest.approx(0.02 / 3)
    rem = r["remaining"]
    assert rem["n_checkpoints"] == 2
    assert rem["status"] == "pass"
    assert rem["primary"]["mean"] == pytest.approx(0.06)
    assert rem["guardrail"]["passes"] is True


def test_inert_checkpoint_headline_pass_remaining_block_h_m1(f3):
    per = frame(per_ckpt([0.5] * 3, [0.60, 0.60, 0.50], [0.5] * 3))
    r = f3.h_m1(per, inert={2})
    assert r["status"] == "pass" and r["primary"]["mean"] == pytest.approx(0.2 / 3)
    assert r["remaining"]["primary"]["mean"] == pytest.approx(0.10)
    assert r["remaining"]["n_checkpoints"] == 2


def test_inert_checkpoint_remaining_block_h_m2(f3):
    per = frame(per_ckpt([0.5] * 3, [0.56] * 3, [0.64, 0.64, 0.40]))
    r = f3.h_m2(per, inert={2})
    assert r["status"] == "fail"
    assert r["primary"]["mean"] == pytest.approx(0.0)
    assert r["remaining"]["status"] == "pass"
    assert r["remaining"]["primary"]["mean"] == pytest.approx(0.08)
    assert r["remaining"]["n_checkpoints"] == 2


def test_inert_not_measured_h_m2_is_untested(f3):
    r = f3.h_m2(frame(good_values()), inert={2}, not_measured=True)
    assert r["status"] == "untested"


def test_not_measured_h_m2_remaining_block_is_also_untested(f3):
    # implementer's choice, consistent with the rule: not_measured leaves nothing to test in any block
    r = f3.h_m2(frame(good_values()), inert={2}, not_measured=True)
    if r["remaining"] is not None:
        assert r["remaining"]["status"] == "untested"


# ---------- H-M4 ----------

def m4_frame():
    def v(arm, mode, c, s):
        if arm == "A2":
            return 0.50, [0.5, 0.6, 0.7][c]
        if arm == "REF":
            return 0.46, 0.50
        return 0.5, 0.5
    return frame(v, arms=["A0", "A1", "A2", "REF"], ref_arms=("REF",))


def test_h_m4_exact_values_and_no_threshold(f3):
    r = f3.h_m4(m4_frame(), "REF")
    assert "status" not in r and "passes" not in r
    assert set(r) >= {"nominal", "ood"}
    nom, oo = r["nominal"], r["ood"]
    assert "window_success_E" not in nom  # NaN in nominal rows
    assert nom["ws"]["mean"] == pytest.approx(0.04)
    assert nom["success_E"]["mean"] == pytest.approx(0.05)  # 0.5 * (0.60 - 0.50), not the window metric
    assert oo["ws"]["mean"] == pytest.approx(0.04)
    assert oo["window_success_E"]["mean"] == pytest.approx(0.10)
    assert oo["success_E"]["mean"] == pytest.approx(0.05)
    for blk in (nom["ws"], nom["success_E"], oo["ws"], oo["window_success_E"], oo["success_E"]):
        assert {"mean", "ci_lo", "ci_hi"} <= set(blk)
        assert not np.isnan(blk["mean"])


# ---------- G-E4 ----------

def g_frame(viol=lambda *a: 0):
    # S5 is a reference arm that is run on the nominal mode only (one row per seed, checkpoint "none")
    main = frame(const(), arms=["A0", "A1", "A2"], viol=viol)
    s5 = frame(const(), arms=["S5"], ref_arms=("S5",), modes=["nominal"], viol=viol)
    return pd.concat([main, s5], ignore_index=True)


def _g_mode(arm):
    return "nominal" if arm == "S5" else "cpu_drop"


def test_g_e4_safe_without_violations(f3):
    assert f3.g_e4(g_frame()) == "safe"


@pytest.mark.parametrize("arm", ["A1", "A2", "S5"])
def test_g_e4_violation_in_a1_a2_or_s5_is_unsafe(f3, arm):
    def viol(a, mode, c, s):
        return 1 if (a == arm and mode == _g_mode(arm) and s == 9) else 0
    assert f3.g_e4(g_frame(viol)) == "unsafe"


@pytest.mark.parametrize("arm", ["A1", "A2", "S5"])
def test_g_e4_reserved_violation_is_unsafe(f3, arm):
    per = g_frame()
    sel = (per.arm == arm) & (per["mode"] == _g_mode(arm)) & (per.seed == 8003)
    assert sel.any()
    per.loc[sel, "reserved_violations"] = 2
    assert f3.g_e4(per) == "unsafe"


def test_g_e4_a0_violation_is_ignored(f3):
    per = g_frame(lambda a, mode, c, s: 5 if a == "A0" else 0)
    per.loc[per.arm == "A0", "reserved_violations"] = 4
    assert f3.g_e4(per) == "safe"


@pytest.mark.parametrize("col", ["violations", "reserved_violations"])
def test_g_e4_nan_count_raises(f3, col):
    per = g_frame()
    per[col] = per[col].astype(float)
    per.loc[(per.arm == "A1") & (per["mode"] == "cpu_drop") & (per.seed == 8003) & (per.checkpoint == 1), col] = np.nan
    with pytest.raises(ValueError):
        f3.g_e4(per)
