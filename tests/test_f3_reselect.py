"""scripts/f3_reselect.py (spec 19.7b): guards, selection, paired bootstrap, determinism control, one rule object,
manifest. Written before the script. No network, no LLM client is constructed."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNS = [f"results/f2_runs_2026-12-02/fast_loop_gru_seed{i}" for i in range(3)]
GATES = ROOT / "results/f2_eval_2026-12-02/gates.json"
HAVE_RESULTS = (ROOT / RUNS[0] / "final.pt").exists() and GATES.exists()


def _load():
    spec = importlib.util.spec_from_file_location("f3_reselect", ROOT / "scripts" / "f3_reselect.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def f3():
    return _load()


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------------ grids and reuse
def test_grids_are_the_e2_grids(f3):
    e2 = f3.e2
    assert f3.GRIDS["heuristic"] is e2.HEUR_GRID and f3.GRIDS["pd"] is e2.PD_GRID and f3.GRIDS["rule"] is e2.RULE_GRID
    assert all(len(g) == 12 for g in f3.GRIDS.values())
    assert f3.select_e3 is e2.select_e3 and f3.WS_MARGIN == 0.01 and f3.EPS_E == 0.50


# ------------------------------------------------------------------------------------------------ seed guard
def test_check_seeds_accepts_validation_range(f3):
    assert f3.check_seeds(2000, 100) == list(range(2000, 2100))
    assert f3.check_seeds(2005, 3) == [2005, 2006, 2007]


@pytest.mark.parametrize("start,n", [(1999, 2), (2099, 2), (2000, 101), (8000, 100), (8000, 1), (1000, 5),
                                     (7000, 3), (2000, 0), (5000, 2)])
def test_check_seeds_refuses_outside_validation(f3, start, n):
    with pytest.raises(ValueError):
        f3.check_seeds(start, n)


@pytest.mark.parametrize("start", [8000, 1000, 5000, 7000])
def test_main_refuses_other_seed_ranges(f3, tmp_path, start):
    out = tmp_path / "o"
    assert f3.main(["heuristic", "--out", str(out), "--seeds-start", str(start), "--n-seeds", "2"]) == 2
    assert not out.exists()


# ------------------------------------------------------------------------------------------------ ood guard
class FakeCfg:
    ood_scenario = None


class FakeEnv:
    def __init__(self, ood=None, scenario=None):
        self.cfg = FakeCfg()
        self.cfg.ood_scenario = scenario
        self._info = {"state": 0} if ood is None else {"state": 0, "ood": ood}
        self.calls = []

    def reset(self, seed=None):
        self.calls.append(seed)
        return "obs", dict(self._info)


def test_guard_env_passes_nominal_and_logs_seed(f3):
    env = f3.guard_env(FakeEnv())
    obs, info = env.reset(seed=2003)
    assert obs == "obs" and "ood" not in info


def test_guard_env_refuses_ood_in_info(f3):
    env = f3.guard_env(FakeEnv(ood={"scenario": "emergency_surge", "start": 1, "length": 3}))
    with pytest.raises(RuntimeError, match="ood"):
        env.reset(seed=2003)


def test_guard_env_refuses_ood_none_value_only_if_key_set(f3):
    # info.get("ood") is None is the criterion: an explicit None is nominal
    env = f3.guard_env(FakeEnv(ood=None))
    env.reset(seed=2000)


def test_guard_env_refuses_ood_config_and_foreign_seed(f3):
    with pytest.raises(RuntimeError, match="OOD"):
        f3.guard_env(FakeEnv(scenario="cpu_drop"))
    env = f3.guard_env(FakeEnv())
    for bad in (1999, 2100, 8000):
        with pytest.raises(ValueError):
            env.reset(seed=bad)


@pytest.mark.skipif(not HAVE_RESULTS, reason="needs results/")
def test_real_env_is_nominal(f3):
    env = f3.make_env()
    _, info = env.reset(seed=2000)
    assert info.get("ood") is None


# ------------------------------------------------------------------------------------------------ out folder
def test_main_refuses_existing_nonempty_out(f3, tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    assert f3.main(["heuristic", "--out", str(out), "--n-seeds", "1"]) == 2
    assert (out / "keep.txt").read_text() == "x" and [p.name for p in out.iterdir()] == ["keep.txt"]


def test_main_rule_requires_thresholds(f3, tmp_path):
    assert f3.main(["rule", "--out", str(tmp_path / "o"), "--n-seeds", "1"]) == 2


# ------------------------------------------------------------------------------------------------ thresholds guards
def fake_runs(tmp_path, n=3):
    runs = []
    for i in range(n):
        d = tmp_path / f"run{i}"
        d.mkdir()
        (d / "final.pt").write_bytes(f"weights{i}".encode())
        runs.append(str(d))
    return runs


def fake_thr(tmp_path, runs, dirty=False, sha_override=None, drop=None, extra=None, seeds=(2000, 2099),
             m4_sha=None, env_sha=None, w=10, raw=None):
    cps = {r: {"algo": "fast_loop_gru", "final_pt_sha256": _sha((Path(r) / "final.pt").read_bytes())} for r in runs}
    if sha_override:
        cps[runs[0]]["final_pt_sha256"] = sha_override
    if drop is not None:
        cps.pop(runs[drop])
    if extra:
        cps[extra] = {"algo": "fast_loop_gru", "final_pt_sha256": "0" * 64}
    doc = {"schema": "m4_thresholds_v1", "checkpoints": {r: {"W": w} for r in runs},
           "manifest": {"git_dirty": dirty, "git_commit": "abc", "checkpoints": cps, "runs": list(cps),
                        "seeds": list(seeds), "mode": "nominal", "llm_client": "none",
                        "m4_py_sha256": m4_sha or _sha((ROOT / "src/uavmec/control/m4.py").read_bytes()),
                        "env_config_sha256": env_sha or _sha((ROOT / "configs/lin2025_v3_3.yaml").read_bytes())}}
    p = tmp_path / "thresholds.json"
    p.write_text(raw if raw is not None else json.dumps(doc))
    return p


def test_thresholds_ok(f3, tmp_path):
    runs = fake_runs(tmp_path)
    info = f3.check_thresholds_manifest(fake_thr(tmp_path, runs), runs)
    assert info["git_dirty"] is False and len(info["sha256"]) == 64


def test_thresholds_refuses_dirty_unless_allowed(f3, tmp_path):
    runs = fake_runs(tmp_path)
    p = fake_thr(tmp_path, runs, dirty=True)
    with pytest.raises(ValueError, match="git_dirty"):
        f3.check_thresholds_manifest(p, runs)
    assert f3.check_thresholds_manifest(p, runs, allow_dirty=True)["git_dirty"] is True


def test_thresholds_refuses_checkpoint_mismatch(f3, tmp_path):
    runs = fake_runs(tmp_path)
    with pytest.raises(ValueError, match="sha256"):
        f3.check_thresholds_manifest(fake_thr(tmp_path, runs, sha_override="1" * 64), runs)
    with pytest.raises(ValueError, match="checkpoints"):
        f3.check_thresholds_manifest(fake_thr(tmp_path, runs, drop=2), runs)
    with pytest.raises(ValueError, match="checkpoints"):
        f3.check_thresholds_manifest(fake_thr(tmp_path, runs, extra="other/run"), runs)


def test_thresholds_refuses_non_validation_seeds(f3, tmp_path):
    runs = fake_runs(tmp_path)
    with pytest.raises(ValueError, match="seeds"):
        f3.check_thresholds_manifest(fake_thr(tmp_path, runs, seeds=(8000, 8099)), runs)


def test_allow_dirty_refused_with_full_seed_range(f3, tmp_path):
    runs = fake_runs(tmp_path)
    p = fake_thr(tmp_path, runs, dirty=True)
    out = tmp_path / "o"
    args = ["rule", "--out", str(out), "--runs", *runs, "--thresholds", str(p), "--allow-dirty-thresholds"]
    assert f3.main(args) == 2 and not out.exists()  # default = the full 100 seeds
    assert f3.main(args + ["--n-seeds", "100"]) == 2
    # dirty thresholds without the flag are refused too
    assert f3.main(["rule", "--out", str(out), "--runs", *runs, "--thresholds", str(p), "--n-seeds", "2"]) == 2
    assert not out.exists()


# ------------------------------------------------------------------------------------------------ means and selection
def test_ws_fast_read_from_gates(f3):
    if not GATES.exists():
        pytest.skip("needs results/")
    ws, thr = f3.read_ws_fast(GATES)
    assert ws == pytest.approx(0.4545702080601491, abs=1e-15) and thr == pytest.approx(0.4445702080601491, abs=1e-12)


def test_aggregate_means_skip_nan_over_all_rows(f3):
    per = pd.DataFrame({"config": [0, 0, 0, 0, 1, 1], "run": ["a", "a", "b", "b", "a", "b"],
                        "ws": [0.5, 0.6, 0.7, 0.8, 0.1, 0.3], "success_E": [0.2, np.nan, 0.4, 0.6, 0.0, 1.0],
                        "success_I": 0.5, "success_N": 0.5, "miss_E": 0.5, "violations": [0, 1, 0, 0, 0, 0],
                        "reserved_violations": 0, "n_triggers": [1, 2, 3, 4, 0, 0],
                        "n_directive_slots": [3, 3, 3, 3, 0, 0]})
    g = f3.aggregate(per, [{"x": 1.0}, {"x": 2.0}])
    assert g.ws[0] == pytest.approx(0.65)
    assert g.success_E[0] == pytest.approx((0.2 + 0.4 + 0.6) / 3)  # NaN row skipped, not zero-filled
    assert g.success_E[1] == pytest.approx(0.5)
    assert g.violations[0] == 1 and g.n_triggers[0] == pytest.approx(2.5) and g.x.tolist() == [1.0, 2.0]


def test_selection_rule_and_artifact(f3):
    g = pd.DataFrame({"config": [0, 1, 2, 3], "ws": [0.46, 0.4446, 0.40, 0.4446], "success_E": [0.30, 0.50, 0.90, 0.50]})
    sel = f3.build_selection("rule", g, [{}] * 4, 0.4545702080601491, {})
    assert sel["threshold"] == pytest.approx(0.4445702080601491)
    assert sel["qualifying"] == [0, 1, 3] and sel["choice"]["config"] == 1  # tie 1 vs 3 -> first listed
    g2 = g.assign(ws=[0.40, 0.41, 0.43, 0.42])
    sel2 = f3.build_selection("rule", g2, [{}] * 4, 0.4545702080601491, {})
    assert sel2["qualifying"] == [] and sel2["choice"]["config"] == 2  # none qualifies: highest WS
    assert sel["choice"]["qualified"] is True and sel2["choice"]["qualified"] is False
    assert isinstance(sel["choice"]["config"], int)
    assert len(sel["rows"]) == 4 and sel["method"] == "rule" and sel["ws_fast"] == 0.4545702080601491


def test_selection_tolerance_1e12(f3):
    thr = 0.4545702080601491 - 0.01
    g = pd.DataFrame({"config": [0, 1], "ws": [thr - 5e-13, 0.9], "success_E": [0.9, 0.1]})
    assert f3.build_selection("pd", g, [{}] * 2, 0.4545702080601491, {})["choice"]["config"] == 0


# ------------------------------------------------------------------------------------------------ paired bootstrap
def test_paired_bootstrap_constant_difference(f3):
    r = f3.paired_bootstrap(np.full(100, 0.02))
    assert r["mean"] == pytest.approx(0.02) and r["ci95"][0] == pytest.approx(0.02) and r["n"] == 100


def test_paired_bootstrap_matches_f2_recipe_and_is_deterministic(f3):
    x = np.random.default_rng(5).normal(0.01, 0.05, 100)
    idx = np.random.default_rng(0).integers(0, 100, size=(10000, 100))
    m = x[idx].mean(1)
    want = [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
    r = f3.paired_bootstrap(x)
    assert r["ci95"] == pytest.approx(want, abs=1e-15) and r == f3.paired_bootstrap(x)
    assert (r["B"], r["rng_seed"]) == (10000, 0)


def test_paired_bootstrap_drops_nan_pairs(f3):
    x = np.array([0.1, np.nan, 0.3, 0.2])
    r = f3.paired_bootstrap(x)
    assert r["n"] == 3 and r["mean"] == pytest.approx(0.2)


def test_paired_diffs_vs_a0_per_episode_mean_over_checkpoints(f3):
    seeds = [2000, 2001, 2002]
    a0 = {"ws": pd.Series([0.5, 0.5, 0.5], index=seeds), "success_E": pd.Series([0.2, np.nan, 0.4], index=seeds)}
    per = pd.DataFrame({"config": [0] * 6, "run": ["a"] * 3 + ["b"] * 3, "seed": seeds * 2,
                        "ws": [0.6, 0.6, 0.6, 0.8, 0.8, 0.8], "success_E": [0.3, np.nan, 0.5, 0.5, np.nan, 0.7]})
    d = f3.paired_vs_a0(per, a0)
    assert d[0]["ws"]["mean"] == pytest.approx(0.2)  # mean over checkpoints 0.7 vs 0.5
    assert d[0]["success_E"]["mean"] == pytest.approx(0.2) and d[0]["success_E"]["n"] == 2


@pytest.mark.skipif(not HAVE_RESULTS, reason="needs results/")
def test_a0_from_eval_files(f3):
    a0 = f3.load_a0(ROOT / "results/f2_eval_2026-12-02", RUNS, ROOT)
    assert list(a0["ws"].index) == list(range(2000, 2100))
    ws_fast = json.loads(GATES.read_text())["ws_gru_mean"]
    assert float(a0["ws"].mean()) == pytest.approx(ws_fast, abs=1e-12)


# ------------------------------------------------------------------------------------------------ determinism control
def test_heuristic_control(f3, tmp_path):
    ref = pd.DataFrame({"config": [0, 1], "ws": [0.5, 0.6], "miss_E": [0.5, 0.4], "success_E": [0.5, 0.6],
                        "success_I": [0.1, 0.2], "success_N": [0.3, 0.4], "m": [2.0, 2.0], "k": [2.0, 2.0],
                        "s": [1.0, 1.25]})
    p = tmp_path / "grid.csv"
    ref.to_csv(p, index=False)
    ok = f3.heuristic_control(ref.copy(), p)
    assert ok["passed"] and ok["max_abs_diff"] == 0.0 and len(ok["sha256"]) == 64
    bad = ref.copy()
    bad.loc[1, "ws"] += 1e-9
    r = f3.heuristic_control(bad, p)
    assert not r["passed"] and r["max_abs_diff"] == pytest.approx(1e-9, rel=1e-3)
    nan = ref.copy()
    nan.loc[0, "success_E"] = np.nan
    assert not f3.heuristic_control(nan, p)["passed"]
    sub = f3.heuristic_control(ref.iloc[[1]].reset_index(drop=True).assign(config=1), p)  # configs matched by id
    assert sub["passed"]


# ------------------------------------------------------------------------------------------------ one rule object
def test_rule_values_and_single_object(f3):
    from uavmec.control.arbiter import RuleArbiter
    from uavmec.control.m4 import M4LLMArbiter

    conf = {"a_I": 1.5, "a_N": 0.25, "r": 1}
    rule = f3.build_rule(conf)
    assert isinstance(rule, RuleArbiter)
    assert (rule.a_I, rule.a_N, rule.r, rule.ttl, rule.class_first) == (1.5, 0.25, 1, 3, False)
    w = f3.wire_rule(rule, client=object())
    assert w["arbiter"] is w["fallback"] is rule
    assert isinstance(w["llm"], M4LLMArbiter) and w["llm"].rule is rule and w["llm"].reference is None


def test_prompt_reference_and_fallback_come_from_the_rule(f3):
    from uavmec.control.m4 import TriggerStats, post_estimates

    sm = {"slot": 4, "slots_left": 6, "n_slots": 10, "n_sensors": 24, "n_uavs": 2, "n_subcarriers": 4,
          "uav_prev_arrivals": [3.0, 4.0], "uav_prev_missed": [1.0, 0.0], "energy_frac_by_class": [0.5, 0.6, 0.7],
          "last_slot_tasks_success_by_class": [(2, 1), (3, 2), (4, 2)],
          "cycle_tasks_success_by_class": [(5, 2), (6, 3), (7, 4)]}

    class Rec:
        def __init__(self):
            self.prompts = []

        def complete(self, prompt):
            self.prompts.append(prompt)
            return "{}", 0.1

    seen = {}
    for conf in ({"a_I": 1.5, "a_N": 0.25, "r": 0}, {"a_I": 2.5, "a_N": 1.0, "r": 1}):
        rule = f3.build_rule(conf)
        cli = Rec()
        w = f3.wire_rule(rule, client=cli)
        w["llm"].decide(sm, TriggerStats(0.1, 0.02, 3))
        prompt = cli.prompts[0]
        d = rule.decide(sm)
        assert f"reference a_E=2.5 a_I={conf['a_I']:g} a_N={conf['a_N']:g} reserved={sorted(d.reserved_subcarriers)}" in prompt
        est = post_estimates(sm, d)["reference"]
        assert f"energy_allowance_reference E={est[0]:.3f} I={est[1]:.3f} N={est[2]:.3f}" in prompt
        assert w["fallback"].decide(sm) == d  # same directive as the one the prompt shows
        seen[conf["a_I"]] = prompt
    assert seen[1.5] != seen[2.5]


def test_rule_job_passes_one_object_to_runner(f3, monkeypatch):
    captured = {}

    def fake_run(env, lrn, seeds, trigger, arbiter, fallback, **kw):
        captured.update(arbiter=arbiter, fallback=fallback, trigger=trigger, seeds=list(seeds))
        return [{"seed": s, "ws": 0.5, "success_E": 0.5, "success_I": 0.5, "success_N": 0.5, "miss_E": 0.5,
                 "violations": 0, "reserved_violations": 0, "n_directive_slots": 0, "n_triggers": 0}
                for s in seeds], []

    monkeypatch.setattr(f3.m4, "run_m4_episodes", fake_run)
    monkeypatch.setattr(f3.m4, "trigger_from_thresholds", lambda p, k: ("trig", p, k))
    monkeypatch.setattr(f3, "make_env", lambda: FakeEnv())
    monkeypatch.setattr(f3.e2, "_learner", lambda run, env: ("lrn", "fast_loop_gru"))
    rows, _ = f3.run_job(("rule", {"a_I": 1.5, "a_N": 0.25, "r": 1}, "results/x/run0", [2000, 2001],
                          {"thresholds": "/t.json", "root": "/r"}))
    assert captured["arbiter"] is captured["fallback"] and captured["trigger"] == ("trig", "/t.json", "results/x/run0")
    assert captured["seeds"] == [2000, 2001] and len(rows) == 2 and rows[0]["run"] == "results/x/run0"


# ------------------------------------------------------------------------------------------------ manifest
def test_manifest_fields(f3, tmp_path):
    runs = fake_runs(tmp_path)
    thr = fake_thr(tmp_path, runs)
    m = f3.build_manifest("rule", seeds=[2000, 2001], runs=runs, thresholds=f3.check_thresholds_manifest(thr, runs),
                          workers=2, configs=[0, 1], started="t0")
    for k in ("git_commit", "git_dirty_tracked", "git_status_porcelain", "timestamp", "seeds", "checkpoint_sha256",
              "thresholds_sha256", "script_sha256", "e2_tune_sha256", "env_config_sha256", "torch_version",
              "numpy_version", "llm_client", "method", "workers", "configs", "full_validation"):
        assert k in m, k
    assert m["llm_client"] == "none" and m["seeds"] == [2000, 2001] and m["full_validation"] is False
    assert set(m["checkpoint_sha256"]) == set(runs) and m["script_sha256"] == _sha(
        (ROOT / "scripts/f3_reselect.py").read_bytes())
    assert m["e2_tune_sha256"] == _sha((ROOT / "scripts/e2_tune.py").read_bytes())


# ------------------------------------------------------------------------------------------------ end to end (tiny)
@pytest.mark.skipif(not HAVE_RESULTS, reason="needs results/")
def test_heuristic_end_to_end_tiny(f3, tmp_path):
    out = tmp_path / "h"
    assert f3.main(["heuristic", "--out", str(out), "--n-seeds", "2", "--configs", "0", "10"]) == 0
    for name in ("per_episode.csv", "grid.csv", "selection_heuristic.json", "manifest.json"):
        assert (out / name).exists(), name
    g = pd.read_csv(out / "grid.csv")
    assert g.config.tolist() == [0, 10]
    sel = json.loads((out / "selection_heuristic.json").read_text())
    assert len(sel["rows"]) == 2 and sel["control"]["passed"] in (None, True)  # subset of seeds: control skipped
    assert json.loads((out / "manifest.json").read_text())["llm_client"] == "none"
    assert f3.main(["heuristic", "--out", str(out), "--n-seeds", "1"]) == 2  # now non-empty


# ------------------------------------------------------------------------------------------------ review fixes
FROZEN = ROOT / "results/m4_thresholds_2026-12-02_frozen/thresholds.json"
HEUR_STORED = ROOT / "results/e2_heuristic_grid_2026-12-01/grid.csv"


def test_heuristic_control_nan_mismatch_is_finite_and_flagged(f3, tmp_path):
    ref = pd.DataFrame({"config": [0], "ws": [0.5], "success_E": [0.5]})
    p = tmp_path / "g.csv"
    ref.to_csv(p, index=False)
    r = f3.heuristic_control(pd.DataFrame({"config": [0], "ws": [0.5], "success_E": [np.nan]}), p)
    assert r["passed"] is False and r["nan_mismatch"] is True
    json.dumps(r, allow_nan=False)  # must not raise
    ok = f3.heuristic_control(ref.copy(), p)
    assert ok["nan_mismatch"] is False and ok["passed"]


@pytest.mark.skipif(not HAVE_RESULTS or not HEUR_STORED.exists(), reason="needs results/")
def test_main_heuristic_nan_mismatch_exit1_all_files(f3, tmp_path):
    bad = pd.read_csv(HEUR_STORED)
    bad.loc[bad.config == 10, "success_E"] = np.nan
    p = tmp_path / "bad_grid.csv"
    bad.to_csv(p, index=False)
    out = tmp_path / "h"
    assert f3.main(["heuristic", "--out", str(out), "--configs", "10", "--heuristic-control", str(p)]) == 1
    for name in ("per_episode.csv", "grid.csv", "selection_heuristic.json", "manifest.json"):
        assert (out / name).exists(), name
    sel = json.loads((out / "selection_heuristic.json").read_text())
    assert sel["control"]["passed"] is False and sel["control"]["nan_mismatch"] is True


def test_run_job_restores_e2_env(f3, monkeypatch):
    orig = f3.e2._env
    monkeypatch.setattr(f3.e2, "_job", lambda job: ([{"seed": 2000}], []))
    f3.run_job(("heuristic", {"m": 2.0, "k": 2.0, "s": 1.0}, None, [2000], {}))
    assert f3.e2._env is orig

    def boom(job):
        assert f3.e2._env is f3.make_env  # swapped while the e2 job runs
        raise RuntimeError("x")

    monkeypatch.setattr(f3.e2, "_job", boom)
    with pytest.raises(RuntimeError):
        f3.run_job(("heuristic", {"m": 2.0, "k": 2.0, "s": 1.0}, None, [2000], {}))
    assert f3.e2._env is orig


@pytest.mark.skipif(not HAVE_RESULTS or not FROZEN.exists(), reason="needs results/")
def test_rule_end_to_end_tiny_real_runner(f3, tmp_path):
    out = tmp_path / "r"
    assert f3.main(["rule", "--out", str(out), "--n-seeds", "2", "--configs", "0", "--thresholds", str(FROZEN)]) == 0
    per = pd.read_csv(out / "per_episode.csv")
    assert len(per) == 6 and per.run.nunique() == 3 and (per.violations == 0).all()
    assert (per.reserved_violations == 0).all() and "n_triggers" in per
    sel = json.loads((out / "selection_rule.json").read_text())
    assert sel["g_e4"]["zero"] is True


@pytest.mark.skipif(not HAVE_RESULTS, reason="needs results/")
def test_pd_end_to_end_tiny_real_runner(f3, tmp_path):
    out = tmp_path / "p"
    assert f3.main(["pd", "--out", str(out), "--n-seeds", "2", "--configs", "0", "--runs", RUNS[0]]) == 0
    per = pd.read_csv(out / "per_episode.csv")
    assert len(per) == 2 and (per.violations == 0).all()
    assert (per.n_directive_slots == 10).all()  # directive at slot 0 with ttl = H: active in all 10 slots


def test_load_a0_keeps_nan_success_e(f3, tmp_path):
    run = fake_runs(tmp_path, 1)[0]
    ev = {"final_pt_sha256": _sha((Path(run) / "final.pt").read_bytes()),
          "episodes": [{"seed": 2000, "ws": 0.5, "success_E": float("nan")},
                       {"seed": 2001, "ws": 0.6, "success_E": 0.4}]}
    d = tmp_path / "ev"
    d.mkdir()
    (d / f"eval_{Path(run).name}.json").write_text(json.dumps(ev))
    a0 = f3.load_a0(d, [run])
    assert np.isnan(a0["success_E"][2000]) and a0["success_E"][2001] == pytest.approx(0.4)
    assert a0["ws"][2000] == pytest.approx(0.5)


def test_full_validation_requires_default_runs(f3, tmp_path):
    seeds = list(range(2000, 2100))
    m = f3.build_manifest("pd", seeds=seeds, runs=RUNS[:1], thresholds=None, workers=1, configs=list(range(12)),
                          started="t")
    assert m["full_validation"] is False
    if HAVE_RESULTS:
        m = f3.build_manifest("pd", seeds=seeds, runs=RUNS, thresholds=None, workers=1, configs=list(range(12)),
                              started="t")
        assert m["full_validation"] is True


def test_main_refuses_run_subset_at_100_seeds(f3, tmp_path):
    out = tmp_path / "o"
    assert f3.main(["pd", "--out", str(out), "--runs", RUNS[0]]) == 2 and not out.exists()
    assert f3.main(["pd", "--out", str(out), "--runs", RUNS[0], "--n-seeds", "100"]) == 2


@pytest.mark.skipif(not HAVE_RESULTS, reason="needs results/")
def test_manifest_has_a0_eval_sha256(f3, tmp_path):
    out = tmp_path / "h"
    assert f3.main(["heuristic", "--out", str(out), "--n-seeds", "1", "--configs", "0"]) == 0
    man = json.loads((out / "manifest.json").read_text())
    want = {f"eval_fast_loop_gru_seed{i}.json": _sha((ROOT / f"results/f2_eval_2026-12-02/eval_fast_loop_gru_seed{i}.json").read_bytes())
            for i in range(3)}
    assert man["a0_eval_sha256"] == want


def test_thresholds_non_dict_json_refused(f3, tmp_path):
    runs = fake_runs(tmp_path)
    p = fake_thr(tmp_path, runs, raw="[]")
    with pytest.raises(ValueError):
        f3.check_thresholds_manifest(p, runs)
    out = tmp_path / "o"
    assert f3.main(["rule", "--out", str(out), "--runs", *runs, "--thresholds", str(p), "--n-seeds", "2"]) == 2


def test_thresholds_refuse_stale_code_config_or_window(f3, tmp_path):
    runs = fake_runs(tmp_path)
    with pytest.raises(ValueError, match="m4_py_sha256"):
        f3.check_thresholds_manifest(fake_thr(tmp_path, runs, m4_sha="0" * 64), runs)
    with pytest.raises(ValueError, match="env_config_sha256"):
        f3.check_thresholds_manifest(fake_thr(tmp_path, runs, env_sha="0" * 64), runs)
    with pytest.raises(ValueError, match="W"):
        f3.check_thresholds_manifest(fake_thr(tmp_path, runs, w=5), runs)
    out = tmp_path / "o"
    p = fake_thr(tmp_path, runs, w=5)
    assert f3.main(["rule", "--out", str(out), "--runs", *runs, "--thresholds", str(p), "--n-seeds", "2"]) == 2
