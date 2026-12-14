"""scripts/r1_thresholds.py: trigger thresholds for X1 and M3' (spec 20.6 (d), A-80, A-81). Written before the code.

Seeds used: 2000-2002 only (validation range, tiny sets; an episode has 10 slots, so 3 seeds give 20 full-window
slots). Never 5000-8099 or 9000-9099 (only the refusal is tested). No network, no client, no .env, no real checkpoint.
"""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("r1_thresholds", ROOT / "scripts" / "r1_thresholds.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def rt():
    return _load()


def _env():
    from uavmec.config import load_config
    from uavmec.env.lin_env import LinMECEnv

    return LinMECEnv(load_config(ROOT / "configs" / "lin2025_v3_3.yaml"), sic=True, mode="POS")


def _fresh_learner(env):
    from uavmec.agents.factory import make_learner

    tcfg = yaml.safe_load((ROOT / "configs" / "train_residual.yaml").read_text())
    return make_learner("res_gru", env, tcfg, False, 0)


def test_constants(rt):
    assert rt.M3_RUNS == [f"results/r1_m3_train_2026-12-14/seed{i}" for i in range(3)]
    assert rt.W == 10 and rt.QUANTILE == 0.95


@pytest.mark.parametrize("seeds", [[1999, 2000], [2000, 2100], [1000], [5000], [8099], [9000], [9099]])
def test_seeds_outside_validation_refused(rt, seeds):
    with pytest.raises(ValueError):
        rt.check_seeds(seeds)


def test_seeds_must_be_unique_ascending(rt):
    with pytest.raises(ValueError):
        rt.check_seeds([2001, 2000])
    with pytest.raises(ValueError):
        rt.check_seeds([2000, 2000])
    rt.check_seeds(list(range(2000, 2100)))


def test_collect_m3_has_u_and_x1_has_no_u(rt):
    env = _env()
    ser = rt.collect_series(env, _fresh_learner(env), [2000, 2001, 2002])
    assert np.isfinite(ser["u"]).all() and len(ser["u"]) == 30 and int(ser["full"].sum()) == 20
    env = _env()
    ser = rt.collect_series(env, rt.M2Acting(env), [2000, 2001, 2002])
    assert np.isnan(ser["u"]).all() and int(ser["full"].sum()) == 20


def test_zero_residual_statistics_equal_plain_m2(rt):
    """E-26 identity: a fresh (zero-residual) M3' gives the same v, k, window flags and Emergency-slot flags as M2."""
    seeds = [2000, 2001, 2002]
    env = _env()
    a = rt.collect_series(env, _fresh_learner(env), seeds)
    env = _env()
    b = rt.collect_series(env, rt.M2Acting(env), seeds)
    for key in ("v", "k", "full", "no_emergency"):
        assert np.array_equal(a[key], b[key]), key


def test_series_refuses_ood_env(rt):
    from uavmec.config import load_config
    from uavmec.env.lin_env import LinMECEnv

    env = LinMECEnv(load_config(ROOT / "configs" / "lin2025_v3_3.yaml", ood_scenario="cpu_drop"), sic=True, mode="POS")
    with pytest.raises(ValueError, match="ood"):
        rt.collect_series(env, rt.M2Acting(env), [2000, 2001, 2002])


def test_x1_entry_untested_u(rt):
    env = _env()
    ser = rt.collect_series(env, rt.M2Acting(env), [2000, 2001, 2002])
    entry, rep = rt.entry_for(ser, n_cycles=3, has_u=False)
    assert entry["components"]["u"]["inert"] and entry["components"]["u"]["reason"] == "no_ensemble_heads"
    assert entry["tau_u"] is None and "u" in entry["inert"]
    assert rep["components"]["u"]["status"] == "untested"


def test_m3_entry_has_u_threshold(rt):
    env = _env()
    ser = rt.collect_series(env, _fresh_learner(env), [2000, 2001, 2002])
    entry, rep = rt.entry_for(ser, n_cycles=3, has_u=True)
    assert entry["tau_u"] is not None and rep["components"]["u"]["status"] != "untested"
    for n in ("u", "v", "k"):
        assert {"fire_rate", "n_distinct", "inert"} <= set(rep["components"][n])
    assert 0.0 <= rep["union_fire_rate"] <= 1.0


def _fake_runner(rt, monkeypatch):
    """Replace checkpoint loading by fresh learners; the file hashing is bypassed too."""
    monkeypatch.setattr(rt, "load_m3", lambda run, env: _fresh_learner(env))
    monkeypatch.setattr(rt, "_sha", lambda p: "sha-" + Path(p).name)
    monkeypatch.setattr(rt, "_files_exist", lambda runs: None)


def test_run_writes_thresholds_and_manifest(rt, monkeypatch, tmp_path):
    _fake_runner(rt, monkeypatch)
    out = tmp_path / "o"
    rt.run_thresholds(out, [2000, 2001, 2002], ["a", "b"], x1=True)
    th = json.loads((out / "thresholds.json").read_text())
    man = json.loads((out / "manifest.json").read_text())
    assert th["schema"] == "m4_thresholds_v1" and set(th["checkpoints"]) == {"a", "b", "X1"}
    assert man["llm_client"] == "none" and man["seeds"] == [2000, 2002] and "git_commit" in man and "git_dirty" in man
    assert man["checkpoints_sha256"] == {"a": "sha-final.pt", "b": "sha-final.pt"} and "timestamp" in man
    assert man["mode"] == "nominal" and man["directive"] == "default" and man["cooldown"] is False
    from uavmec.control import m4

    for name in ("a", "b", "X1"):
        m4.load_thresholds(out / "thresholds.json", name)  # validated by the frozen loader
    assert th["checkpoints"]["X1"]["tau_u"] is None
    assert math.isfinite(th["checkpoints"]["a"]["tau_u"])


def test_x1_equals_m3_zero_residual_for_v_and_k(rt, monkeypatch, tmp_path):
    _fake_runner(rt, monkeypatch)
    out = tmp_path / "o"
    rt.run_thresholds(out, [2000, 2001, 2002], ["a"], x1=True)
    c = json.loads((out / "thresholds.json").read_text())["checkpoints"]
    for key in ("tau_v", "tau_k", "tau_k_int"):
        assert c["a"][key] == c["X1"][key]


def test_refuses_nonempty_out_and_closed_seeds(rt, monkeypatch, tmp_path):
    _fake_runner(rt, monkeypatch)
    out = tmp_path / "o"
    out.mkdir()
    (out / "x").write_text("1")
    with pytest.raises(FileExistsError):
        rt.run_thresholds(out, [2000, 2001, 2002], ["a"], x1=True)
    with pytest.raises(ValueError):
        rt.run_thresholds(tmp_path / "p", [5000, 5001, 5002], ["a"], x1=True)
    assert not (tmp_path / "p").exists()


def test_cli_requires_out_and_rejects_bad_seed_range(rt, tmp_path):
    with pytest.raises(SystemExit):
        rt.main([])
    with pytest.raises(SystemExit):
        rt.main(["--out", str(tmp_path / "q"), "--seeds-start", "9000", "--n-seeds", "10"])


def test_collect_series_matches_run_m4v2_episodes_statistics(rt):
    """u, v, k, full of collect_series equal, slot by slot, what the trigger of run_m4v2_episodes receives."""
    from uavmec.agents import residual_m2 as r
    from uavmec.control.m4 import HybridTrigger

    seeds = [2000, 2001, 2002]
    seen = []

    class Spy(HybridTrigger):
        def fires(self, u, v, k, full, active):
            seen.append((u, v, k, full))
            return super().fires(u, v, k, full, active)

    env = _env()
    spy = Spy(0.0, 0.0, 1.0, inert=("u", "v", "k"))  # all inert: never fires
    fb = r.RuleArbiterV2(2.0, 1, 3)
    _rows, recs = r.run_m4v2_episodes(env, _fresh_learner(env), seeds, spy, fb, fb)
    assert not any(x["fired"] for x in recs) and len(seen) == 30
    env = _env()
    ser = rt.collect_series(env, _fresh_learner(env), seeds)
    for i, (u, v, k, full) in enumerate(seen):
        assert (ser["u"][i], ser["v"][i], ser["k"][i], bool(ser["full"][i])) == (u, v, k, full), i


def test_collect_series_matches_frozen_m4_collector_for_plain_m2(rt):
    """Plain M2 ignores the directive, so only the directive object differs from the frozen collector."""
    from uavmec.control import m4

    class Plain:  # plain M2, no `directive` attribute read: the directive object cannot matter
        def __init__(self, env):
            from uavmec.agents.residual_m2 import ResidualM2

            self.env, self.policy, self.rng = env, ResidualM2(2.0, 3.0, 2.0), np.random.default_rng(0)

        def act(self, obs, state, explore=False):
            return self.policy.act(self.env, obs, self.rng, residual=None, directive=None)

    seeds = [2000, 2001, 2002]
    env = _env()
    a = rt.collect_series(env, Plain(env), seeds)
    env = _env()
    b = m4.collect_validation_series(env, Plain(env), seeds)
    for key in ("u", "v", "k", "full", "no_emergency"):
        assert np.array_equal(a[key], b[key], equal_nan=True), key


def test_manifest_has_porcelain_versions_and_no_a82(rt, monkeypatch, tmp_path):
    _fake_runner(rt, monkeypatch)
    rt.run_thresholds(tmp_path / "o", [2000, 2001, 2002], ["a"], x1=True)
    man = json.loads((tmp_path / "o" / "manifest.json").read_text())
    assert isinstance(man["git_status_porcelain"], list)
    assert {"python", "torch", "numpy"} <= set(man["versions"])
    assert man["assumptions"] == ["A-80", "A-81"]
