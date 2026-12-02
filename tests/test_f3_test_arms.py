"""scripts/f3_test.py arm construction and reference policies (spec 19.7 / 19.7b / 19.7c). Written before the code.
Validation seeds 2000-2001 only (never 8000-8099); no network, no client, no .env.

API under test (module scripts/f3_test.py):
  make_env(mode) -> LinMECEnv, mode in MODES = ("nominal", "O1", "O2", "O3") (CLI keys);
      load_config(CONFIG, ood_scenario=None | "emergency_surge" | "cpu_drop" | "load_concentration"), sic=True, mode="POS".
  guard_test_env(env, mode) -> env: raises RuntimeError if env.cfg.ood_scenario does not match the mode (None for nominal).
  build_run(arm, checkpoint_dir, mode, thresholds_path, rule_conf) -> dict(env, learner, trigger, arbiter, fallback)
      arm in {"A0", "A1"}. Fresh env and learner objects at every call.
      A1: trigger = m4.trigger_from_thresholds(thresholds_path, norm_run(checkpoint_dir)) (per checkpoint); arbiter is
          fallback is ONE RuleArbiter built by f3_reselect.wire_rule(build_rule(rule_conf)).
      A0: the SAME run_m4_episodes path with HybridTrigger(nan, 1e9, 1e9, inert={"u","v","k"}) (finite dummies: inf
          raises OverflowError in k_threshold_int), never fires; arbiter/fallback = an unused rule. Seeds [2000, 2001]
          in one continuous call equal the `episodes` of results/f2_eval_2026-12-02/eval_fast_loop_gru_seed0.json.
  run_reference(policy_name, mode, seeds, checkpoint_dir=None) -> list of per-episode row dicts, policy_name in
      {"DecOppPacedPrio", "DecOppPaced", "PD", "UB-H-prio"}; DecOppPacedPrio reads results/f3_reselect_2026-12-02/
      heuristic/selection_heuristic.json (m 2, k 3, s 2), DecOppPaced is (2, 2); PD: ONE run per checkpoint, lambda_E
      carried across ascending seeds, run_episodes + SlowLoop("pd", PDArbiter(eta_E, 0.5, lam0, class_first=False)) as
      in scripts/e2_tune._job, eta_E and lam0 from pd/selection_pd.json; needs checkpoint_dir.
      Every row: arm (= method name), checkpoint ("none" for heuristics and UB-H-prio), mode (LONG scenario name:
      nominal, emergency_surge, cpu_drop, load_concentration), seed, ws; and, except UB-H-prio's extras, success_E/I/N,
      miss_E, n_E, window_success_E, window_n_E (class-0 outcomes in OOD window slots; nominal: 0 and NaN),
      violations, reserved_violations. A0/A1 rows (from the runner) are annotated by the caller; method = arm name.
"""

import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CK = "results/f2_runs_2026-12-02/fast_loop_gru_seed0"
THR = ROOT / "results/m4_thresholds_2026-12-02_frozen/thresholds.json"
SEL = ROOT / "results/f3_reselect_2026-12-02"
HAVE = (ROOT / CK / "final.pt").exists() and THR.exists() and (SEL / "rule/selection_rule.json").exists()
pytestmark = pytest.mark.skipif(not HAVE, reason="results/ checkpoints or thresholds absent")
OOD = {"nominal": None, "O1": "emergency_surge", "O2": "cpu_drop", "O3": "load_concentration"}
LONG = {"nominal": "nominal", "O1": "emergency_surge", "O2": "cpu_drop", "O3": "load_concentration"}
ROW_COLS = {"arm", "checkpoint", "seed", "ws", "success_E", "success_I", "success_N", "miss_E", "n_E",
            "window_success_E", "window_n_E", "violations", "reserved_violations", "mode", "method"}
EVAL = ROOT / "results/f2_eval_2026-12-02/eval_fast_loop_gru_seed0.json"
CK1 = "results/f2_runs_2026-12-02/fast_loop_gru_seed1"
PDSEL = SEL / "pd/selection_pd.json"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def f3t():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    return _load("f3_test")


@pytest.fixture(scope="module")
def f3r():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    return _load("f3_reselect")


@pytest.fixture(scope="module")
def conf():
    return json.loads((SEL / "rule/selection_rule.json").read_text())["choice"]


def _build(f3t, arm, conf, mode="nominal"):
    return f3t.build_run(arm, str(ROOT / CK), mode, THR, conf)


# ------------------------------------------------------------------------------------------------ env modes
@pytest.mark.parametrize("mode", list(OOD))
def test_make_env_mode_switch(f3t, mode):
    env = f3t.make_env(mode)
    assert getattr(env.cfg, "ood_scenario", None) == OOD[mode]
    assert env.sic is True and env.mode == "POS"
    f3t.guard_test_env(env, mode)  # matching mode: no error


@pytest.mark.parametrize("mode", list(OOD))
def test_guard_test_env_refuses_wrong_mode(f3t, mode):
    other = "O1" if mode == "nominal" else "nominal"
    with pytest.raises(RuntimeError):
        f3t.guard_test_env(f3t.make_env(other), mode)


def test_info_ood_absent_in_nominal_present_in_ood(f3t):
    _, info = f3t.make_env("nominal").reset(seed=2000)
    assert info.get("ood") is None
    for mode in ("O1", "O2", "O3"):
        _, info = f3t.make_env(mode).reset(seed=2000)
        assert info["ood"] is not None, mode
        assert (info["ood"]["scenario"] if isinstance(info["ood"], dict) else info["ood"].scenario) == LONG[mode]


# ------------------------------------------------------------------------------------------------ build_run
@pytest.mark.parametrize("arm", ["A0", "A1"])
def test_build_run_keys_and_fresh_objects(f3t, conf, arm):
    a, b = _build(f3t, arm, conf), _build(f3t, arm, conf)
    assert set(a) == {"env", "learner", "trigger", "arbiter", "fallback"}
    for k in ("env", "learner", "trigger"):
        assert a[k] is not b[k], k
    assert a["env"].cfg.ood_scenario is None


def test_build_run_env_follows_mode(f3t, conf):
    assert _build(f3t, "A1", conf, "O2")["env"].cfg.ood_scenario == "cpu_drop"


def test_a1_arbiter_is_fallback_with_selected_rule(f3t, conf):
    r = _build(f3t, "A1", conf)
    assert r["arbiter"] is r["fallback"]
    assert (conf["a_I"], conf["a_N"], int(conf["r"])) == (1.5, 1.0, 0)
    rule = r["arbiter"]
    assert rule.a_I == 1.5 and rule.a_N == 1.0 and int(rule.r) == 0 and rule.class_first is False


def test_a1_rule_object_not_shared_between_runs(f3t, conf):
    assert _build(f3t, "A1", conf)["arbiter"] is not _build(f3t, "A1", conf)["arbiter"]


def test_a0_never_fires(f3t, conf):
    from uavmec.control import m4

    r = _build(f3t, "A0", conf)
    assert isinstance(r["trigger"], m4.HybridTrigger) and r["trigger"].inert == frozenset({"u", "v", "k"})
    rows, slots = m4.run_m4_episodes(r["env"], r["learner"], [2000], r["trigger"], arbiter=r["arbiter"],
                                     fallback=r["fallback"])
    assert len(rows) == 1 and rows[0]["n_triggers"] == 0 and rows[0]["n_calls"] == 0
    assert rows[0]["n_directive_slots"] == 0 and rows[0]["n_fallbacks"] == 0
    assert not any(s["fired"] or s["comp_u"] or s["comp_v"] or s["comp_k"] for s in slots)
    assert {s["source"] for s in slots} == {"default"} and not any(s["class_first"] for s in slots)


@pytest.mark.skipif(not EVAL.exists(), reason="f2 eval file absent")
def test_a0_equals_f2_eval_episodes(f3t, conf):
    from uavmec.control import m4

    r = _build(f3t, "A0", conf)
    rows, _ = m4.run_m4_episodes(r["env"], r["learner"], [2000, 2001], r["trigger"], arbiter=r["arbiter"],
                                 fallback=r["fallback"])
    ref = {e["seed"]: e for e in json.loads(EVAL.read_text())["episodes"]}
    assert ref[2000]["ws"] == 0.4305555555555556 and ref[2001]["ws"] == 0.484375
    assert [x["seed"] for x in rows] == [2000, 2001]
    for x in rows:
        for k in ("ws", "success_E", "success_I", "success_N", "n_E"):
            assert x[k] == ref[x["seed"]][k], (x["seed"], k)


def test_a1_equals_f3_reselect_rule_path(f3t, f3r, conf):
    from uavmec.control import m4

    r = _build(f3t, "A1", conf)
    rows, slots = m4.run_m4_episodes(r["env"], r["learner"], [2000], r["trigger"], arbiter=r["arbiter"],
                                     fallback=r["fallback"])
    ref_rows, ref_slots = f3r.run_job(("rule", conf, CK, [2000], {"thresholds": str(THR)}))
    assert len(rows) == len(ref_rows) == 1

    def same(x, y):
        return x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y))

    for k in rows[0]:
        assert same(rows[0][k], ref_rows[0][k]), k
    assert len(slots) == len(ref_slots)
    for s, t in zip(slots, ref_slots, strict=True):
        assert all(same(s[k], t[k]) for k in s)


def test_a1_trigger_per_checkpoint(f3t, f3r, conf):
    from uavmec.control import m4

    for ck in (CK, CK1):
        r = f3t.build_run("A1", str(ROOT / ck), "nominal", THR, conf)
        e = m4.load_thresholds(THR, f3r.norm_run(str(ROOT / ck)))
        assert r["trigger"].tau_v == e["tau_v"] and r["trigger"].tau_k == e["tau_k"], ck


# ------------------------------------------------------------------------------------------------ references
@pytest.mark.parametrize("name", ["DecOppPacedPrio", "DecOppPaced", "PD", "UB-H-prio"])
def test_run_reference_rows(f3t, name):
    ck = str(ROOT / CK) if name == "PD" else None
    rows = f3t.run_reference(name, "nominal", [2000], checkpoint_dir=ck)
    assert len(rows) == 1 and rows[0]["seed"] == 2000 and rows[0]["mode"] == "nominal"
    assert rows[0]["arm"] == name and 0.0 <= rows[0]["ws"] <= 1.0
    assert (CK in rows[0]["checkpoint"]) if name == "PD" else rows[0]["checkpoint"] == "none"
    if name != "UB-H-prio":
        assert ROW_COLS <= set(rows[0])


@pytest.mark.parametrize("mode", ["O1", "O2", "O3"])
def test_run_reference_mode_is_long_name(f3t, mode):
    rows = f3t.run_reference("DecOppPacedPrio", mode, [2000])
    assert rows[0]["mode"] == LONG[mode]


def test_run_reference_ood_window_columns(f3t):
    rows = f3t.run_reference("DecOppPacedPrio", "O1", [2000, 2001])
    assert [r["seed"] for r in rows] == [2000, 2001]
    assert all(r["window_n_E"] >= 0 for r in rows) and any(r["window_n_E"] > 0 for r in rows)


def test_reference_window_n_E_equals_a0(f3t, conf):
    from uavmec.control import m4

    r = f3t.build_run("A0", str(ROOT / CK), "O1", THR, conf)
    a0, _ = m4.run_m4_episodes(r["env"], r["learner"], [2000], r["trigger"], arbiter=r["arbiter"],
                               fallback=r["fallback"])
    ref = f3t.run_reference("DecOppPacedPrio", "O1", [2000])
    assert ref[0]["window_n_E"] == a0[0]["window_n_E"] > 0


def test_reference_nominal_window_empty(f3t):
    rows = f3t.run_reference("DecOppPacedPrio", "nominal", [2000])
    assert rows[0]["window_n_E"] == 0 and math.isnan(rows[0]["window_success_E"])


def test_heuristic_parameters_constructed(f3t, monkeypatch):
    from uavmec.baselines import policies

    seen = {}
    for cls in ("DecOpportunisticPacedPrio", "DecOpportunisticPaced"):
        def make(c):
            orig = getattr(policies, c).__init__

            def spy(self, *a, **k):
                seen[c] = [float(x) for x in a]
                orig(self, *a, **k)

            return spy

        monkeypatch.setattr(getattr(policies, cls), "__init__", make(cls))
    f3t.run_reference("DecOppPacedPrio", "nominal", [2000])
    f3t.run_reference("DecOppPaced", "nominal", [2000])
    assert seen["DecOpportunisticPacedPrio"] == [2.0, 3.0, 2.0] and seen["DecOpportunisticPaced"] == [2.0, 2.0]
    sel = json.loads((SEL / "heuristic/selection_heuristic.json").read_text())["choice"]
    assert (sel["m"], sel["k"], sel["s"]) == (2.0, 3.0, 2.0)


def test_decopp_paced_prio_uses_selected_config(f3t):
    a = f3t.run_reference("DecOppPacedPrio", "nominal", [2000])
    b = f3t.run_reference("DecOppPaced", "nominal", [2000])
    assert a[0]["method"] != b[0]["method"] and a[0]["arm"] == "DecOppPacedPrio" and b[0]["arm"] == "DecOppPaced"


# ------------------------------------------------------------------------------------------------ PD
def test_pd_lambda_carried_across_seeds(f3t, f3r):
    sel = json.loads(PDSEL.read_text())["choice"]
    ck = str(ROOT / CK)
    rows = f3t.run_reference("PD", "nominal", [2000, 2001], checkpoint_dir=ck)
    assert [r["seed"] for r in rows] == [2000, 2001] and all(CK in r["checkpoint"] for r in rows)
    assert rows[0]["lam_start"] == sel["lam0"]
    assert rows[1]["lam_start"] == rows[0]["lam_end"]
    from uavmec.control.arbiter import PDArbiter
    from uavmec.control.two_timescale import SlowLoop, run_episodes

    env = f3t.make_env("nominal")
    lrn, _algo = f3r.e2._learner(str(f3r._abs(ck)), env)
    loop = SlowLoop("pd", arbiter=PDArbiter(sel["eta_E"], f3r.e2.EPS_E, sel["lam0"], class_first=False))
    direct, _ = run_episodes(env, lrn, [2000, 2001], loop)
    assert len(direct) == 2
    for r, d in zip(rows, direct):
        for k in ("seed", "ws", "success_E", "success_I", "success_N", "lam_start", "lam_end"):
            assert r[k] == d[k], k





def test_check_test_seeds(f3t):
    f3t.check_test_seeds(list(range(8000, 8100)))
    for bad in ([2000, 2001], list(range(2000, 2100)), list(range(8000, 8099)), []):
        with pytest.raises(ValueError):
            f3t.check_test_seeds(bad)
