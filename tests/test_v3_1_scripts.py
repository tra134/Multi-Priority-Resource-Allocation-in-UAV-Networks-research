"""Smoke tests of the env-v3.1 scripts; everything is written to tmp_path only."""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    s = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m  # needed to pickle job functions for multiprocessing
    s.loader.exec_module(m)
    return m


calib = load("v3_1_rho_calibrate")
sweep = load("run_v3_1_sweep")


def test_calibrate_refuses_test_seeds_and_existing(tmp_path):
    assert calib.main(["--out", str(tmp_path / "a"), "--seeds-start", "5000", "--n-seeds", "2"]) == 2
    assert calib.main(["--out", str(tmp_path)]) == 2


def test_calibrate_smoke(tmp_path):
    out = tmp_path / "c"
    assert calib.main(["--out", str(out), "--seeds-start", "1000", "--n-seeds", "3"]) == 0
    f = json.loads((out / "f_values.json").read_text())
    dbar = f["Dbar"]
    assert dbar > 0
    for rho in ("0.8", "1.2", "1.6", "2.0"):
        assert f["f_c"][rho] == pytest.approx(dbar / (2 * float(rho)))
    q = json.loads((out / "demand_quantiles.json").read_text())
    assert set(q) >= {"mean", "p10", "p50", "p90"} and q["mean"] == pytest.approx(dbar)
    man = json.loads((out / "manifest.json").read_text())
    assert man["llm_client"] == "none" and "git_dirty" in man and len(man["config_sha256"]) == 64
    assert not (ROOT / "results" / out.name).exists()


def test_sweep_refuses(tmp_path):
    fv = tmp_path / "f.json"
    fv.write_text(json.dumps({"Dbar": 1.0, "f_c": {"1.2": 5e9}}))
    assert sweep.main(["--out", str(tmp_path / "a"), "--f-values", str(fv), "--seeds-start", "5000",
                       "--n-seeds", "1"]) == 2
    assert sweep.main(["--out", str(tmp_path), "--f-values", str(fv)]) == 2


def test_sweep_smoke(tmp_path):
    fv = tmp_path / "f.json"
    fv.write_text(json.dumps({"Dbar": 1.0, "f_c": {"1.2": 6e9, "2.0": 3e9}}))
    out = tmp_path / "s"
    assert sweep.main(["--out", str(out), "--f-values", str(fv), "--seeds-start", "2000", "--n-seeds", "3",
                       "--workers", "1"]) == 0
    pe = pd.read_csv(out / "per_episode.csv")
    assert set(pe["policy"]) >= {"UB0", "LocalComputing", "LoadAwareGreedy", "InformedEDFGreedy"}
    assert len(pe) == 2 * 3 * 7
    ub = pe[pe["policy"] == "UB0"].set_index(["rho", "seed"])["success_rate"]
    non = pe[pe["policy"] != "UB0"]
    for _, r in non.iterrows():
        assert r["success_rate"] <= ub[(r["rho"], r["seed"])] + 1e-12
    s = pd.read_csv(out / "summary.csv")
    assert len(s) == 2 * 7
    g = json.loads((out / "gate.json").read_text())
    assert set(g["levels"]) == {"1.2", "2.0"}
    lv = g["levels"]["1.2"]
    assert {"best_policy", "gap_pp", "ci_lo", "ci_hi", "pass"} <= set(lv) and "pass_overall" in g
    r = pd.read_csv(out / "rho_realised.csv")
    assert {"rho", "mean", "p10", "p90"} <= set(r.columns)
    man = json.loads((out / "manifest.json").read_text())
    assert man["llm_client"] == "none" and "git_commit" in man
    assert not (out / "stop_rule_violation.json").exists()


def test_stop_rule_writes_violation(tmp_path):
    out = tmp_path / "v"
    out.mkdir()
    with pytest.raises(sweep.StopRuleViolation):
        sweep.check_stop_rule(out, rho="1.2", seed=2000, slot=0, policy="X", success=5, ub0=4)
    assert (out / "stop_rule_violation.json").exists()
    sweep.check_stop_rule(out, rho="1.2", seed=2000, slot=0, policy="X", success=4, ub0=4)


def test_sweep_parallel_equals_serial(tmp_path):
    """Pool path runs as a real subprocess (a pool started from inside pytest is not reliable)."""
    import subprocess

    fv = tmp_path / "f.json"
    fv.write_text(json.dumps({"Dbar": 1.0, "f_c": {"1.2": 6e9, "2.0": 3e9}}))
    outs = []
    for w in ("1", "2"):
        out = tmp_path / f"w{w}"
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_v3_1_sweep.py"), "--out", str(out),
                            "--f-values", str(fv), "--n-seeds", "3", "--workers", w],
                           capture_output=True, text=True, timeout=300, check=False)
        assert r.returncode == 0, r.stderr
        outs.append(pd.read_csv(out / "per_episode.csv"))
    pd.testing.assert_frame_equal(outs[0], outs[1])
