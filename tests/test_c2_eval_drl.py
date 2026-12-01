"""Tests for scripts/c2_eval_drl.py (spec Section 16.5). Only validation seeds (2000+) are used, never test seeds."""

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TRAIN = str(ROOT / "scripts" / "train.py")
SCRIPT = ROOT / "scripts" / "c2_eval_drl.py"
SMALL = ["--episodes", "2", "--set", "eval_episodes=1", "--set", "eval_every=1000", "--set", "ckpt_every=2",
         "--set", "warmup=2", "--set", "batch=4", "--set", "rollout_episodes=1", "--set", "minibatch=4",
         "--set", "epochs=1"]
REGIME_CFG = {"v1_2": "configs/lin2025_v1_2.yaml", "v3_2e": "configs/lin2025_v3_2e_eta005_rho16.yaml"}


def load_mod():
    spec = importlib.util.spec_from_file_location("c2_eval_drl", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["c2_eval_drl"] = mod
    spec.loader.exec_module(mod)
    return mod


def sh(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], check=False, capture_output=True, text=True,
                          cwd=ROOT)


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def dec_available():
    from uavmec.baselines.policies import POLICIES
    return "DecGreedy" in POLICIES and "DecOpportunisticPaced" in POLICIES


# ---------------------------------------------------------------- refusals

def test_help():
    r = sh("--help")
    assert r.returncode == 0 and "--runs" in r.stdout and "--curves" in r.stdout


@pytest.mark.parametrize("start,n", [(999, 10), (1095, 10), (1999, 10), (5100, 1), (5050, 100), (4990, 20),
                                     (2000, 0), (5000, 100), (5000, 1), (6000, 100), (6050, 100), (6100, 1)])
def test_refuses_bad_seeds(tmp_path, start, n):
    """Spec 17.1: 5000-5099 closed (F-21); 6000-6099 only with final=True; calibration 1000-1099 allowed."""
    mod = load_mod()
    with pytest.raises(SystemExit):
        mod.check_seeds(start, n)


@pytest.mark.parametrize("start,n", [(5000, 100), (6050, 100), (1000, 10), (2000, 10)])
def test_final_flag_only_for_fresh_test(start, n):
    with pytest.raises(SystemExit):
        load_mod().check_seeds(start, n, final=True)


@pytest.mark.parametrize("start,n", [(2000, 20), (2000, 3000), (1000, 100), (1000, 1)])
def test_accepts_good_seeds(start, n):
    load_mod().check_seeds(start, n)


def test_accepts_fresh_test_only_with_final():
    load_mod().check_seeds(6000, 100, final=True)


def test_refuses_existing_out(tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    r = sh("--runs", str(tmp_path), "--out", str(out), "--seeds-start", "2000", "--n-episodes", "1")
    assert r.returncode == 2 and "exist" in r.stderr
    assert list(out.iterdir()) == []


def test_refuses_run_without_final(tmp_path):
    run = tmp_path / "r"
    run.mkdir()
    r = sh("--runs", str(run), "--out", str(tmp_path / "o"), "--seeds-start", "2000", "--n-episodes", "1")
    assert r.returncode == 2 and "final.pt" in r.stderr
    assert not (tmp_path / "o").exists()


def test_refuses_test_seeds_with_skip_missing_dec(tmp_path):
    r = sh("--runs", str(tmp_path), "--out", str(tmp_path / "o"), "--skip-missing-dec", "--seeds-start", "6000",
           "--final-test")
    assert r.returncode == 2 and "skip-missing-dec" in r.stderr


def test_refuses_seed_range_in_cli(tmp_path):
    r = sh("--runs", str(tmp_path), "--out", str(tmp_path / "o"), "--seeds-start", "5100", "--n-episodes", "1")
    assert r.returncode != 0 and "seed" in r.stderr.lower()


# ---------------------------------------------------------------- bootstrap and comparisons

def test_paired_bootstrap_constant_and_reference():
    mod = load_mod()
    m, lo, hi = mod.paired_bootstrap(np.full(20, -0.25))
    assert m == pytest.approx(-0.25) and lo == pytest.approx(-0.25) and hi == pytest.approx(-0.25)
    d = np.array([0.1, -0.2, 0.3, 0.0, 0.05, -0.1])
    rng = np.random.default_rng(0)
    means = d[rng.integers(0, d.size, size=(10000, d.size))].mean(axis=1)
    ref = np.percentile(means, [2.5, 97.5])
    m, lo, hi = mod.paired_bootstrap(d)
    assert m == pytest.approx(d.mean()) and lo == pytest.approx(ref[0]) and hi == pytest.approx(ref[1])


def synthetic():
    seeds = [2000, 2001, 2002, 2003]
    rows = []

    def add(policy, kind, vals, train_seed=""):
        for s, v in zip(seeds, vals, strict=True):
            rows.append({"regime": "v1_2", "policy": policy, "kind": kind, "train_seed": train_seed, "seed": s,
                         "n_tasks": 80, "n_success": round(80 * v), "success_rate": v,
                         "mean_latency_ms": 5.0, "mean_energy_mw": 2.0})

    add("POS_MADDPG_NOMA", "learned", [0.5, 0.5, 0.6, 0.6], 0)
    add("POS_MADDPG_NOMA", "learned", [0.7, 0.7, 0.6, 0.6], 1)  # mean over training seeds: 0.6 on every seed
    add("DecGreedy", "decentralised", [0.4, 0.4, 0.4, 0.4])
    add("DecOther", "decentralised", [0.1, 0.1, 0.1, 0.1])
    add("GreedyLocalOrOffload", "centralised", [0.5, 0.5, 0.5, 0.5])
    add("NearestUAVFullPower", "centralised", [0.2, 0.2, 0.2, 0.2])
    add("LocalComputing", "control", [0.3, 0.3, 0.3, 0.3])
    add("UB-0", "bound", [0.9, 0.9, 0.9, 0.9])
    return pd.DataFrame(rows)


def test_comparisons_paired_math():
    mod = load_mod()
    comp = mod.build_comparisons(synthetic())
    got = {(r["comparator_kind"]): r for r in comp}
    assert set(got) == {"best_decentralised", "best_centralised", "bound"}
    assert got["best_decentralised"]["comparator"] == "DecGreedy"
    assert got["best_decentralised"]["diff_mean"] == pytest.approx(0.6 - 0.4)
    assert got["best_centralised"]["comparator"] == "GreedyLocalOrOffload"
    assert got["best_centralised"]["diff_mean"] == pytest.approx(0.1)
    assert got["bound"]["comparator"] == "UB-0" and got["bound"]["diff_mean"] == pytest.approx(-0.3)
    for r in comp:  # constant paired difference -> degenerate CI
        assert r["ci_lo"] == pytest.approx(r["diff_mean"]) and r["ci_hi"] == pytest.approx(r["diff_mean"])
        assert r["n_pairs"] == 4 and r["method"] == "POS_MADDPG_NOMA" and r["regime"] == "v1_2"


def test_summary_mean_and_std_over_training_seeds():
    mod = load_mod()
    summ = mod.build_summary(synthetic())
    meth = [r for r in summ if r["kind"] == "learned_method"]
    assert len(meth) == 1 and meth[0]["n_runs"] == 2
    assert meth[0]["success_mean"] == pytest.approx(0.6)
    assert meth[0]["success_std"] == pytest.approx(np.std([0.55, 0.65], ddof=1))
    assert len([r for r in summ if r["kind"] == "learned_run"]) == 2
    b = next(r for r in summ if r["kind"] == "bound")
    assert b["success_mean"] == pytest.approx(0.9)


def test_stop_rule_writes_json_and_raises(tmp_path):
    mod = load_mod()
    with pytest.raises(RuntimeError, match="stop rule"):
        mod.check_stop_rule(tmp_path, regime="v3_2e", policy="X", seed=2000, success=[10], bound=[9],
                            per_slot=False)
    rec = json.loads((tmp_path / "stop_rule_violation.json").read_text())
    assert rec["policy"] == "X" and rec["success"] == 10 and rec["bound"] == 9
    mod.check_stop_rule(tmp_path, regime="v1_2", policy="Y", seed=2000, success=[3, 4], bound=[3, 5], per_slot=True)
    with pytest.raises(RuntimeError):  # per slot: one slot above is enough even when the sum is below
        mod.check_stop_rule(tmp_path, regime="v1_2", policy="Y", seed=2000, success=[4, 1], bound=[3, 5],
                            per_slot=True)


# ---------------------------------------------------------------- end to end (validation seed 2000 only)

@pytest.fixture(scope="module", params=["v1_2", "v3_2e"])
def smoke(request, tmp_path_factory):
    regime = request.param
    base = tmp_path_factory.mktemp(f"c2_{regime}")
    runs = []
    for algo in ("maddpg", "mappo"):
        d = base / f"{algo}_{regime}"
        r = subprocess.run([sys.executable, TRAIN, "--algo", algo, "--mode", "POS", "--env-config",
                            REGIME_CFG[regime], *SMALL, *(["--set", "buffer=64"] if algo == "maddpg" else []),
                            "--out", str(d)],
                           check=False, capture_output=True, text=True, cwd=ROOT)
        assert r.returncode == 0, r.stderr
        runs.append(d)
    out = base / "eval"
    extra = [] if dec_available() else ["--skip-missing-dec"]
    r = sh("--runs", *map(str, runs), "--out", str(out), "--seeds-start", "2000", "--n-episodes", "1",
           "--workers", "1", *extra)
    assert r.returncode == 0, r.stderr
    return regime, out, runs


def test_e2e_outputs(smoke):
    regime, out, _runs = smoke
    for f in ("per_episode.csv", "summary.csv", "comparisons.csv", "manifest.json"):
        assert (out / f).exists(), f
    assert not (out / "stop_rule_violation.json").exists()
    per = read(out / "per_episode.csv")
    assert {r["regime"] for r in per} == {regime}
    pols = {r["policy"] for r in per}
    bound = "UB-0" if regime == "v1_2" else "UB-H"
    assert bound in pols and "LocalComputing" in pols
    assert {"POS_MADDPG_NOMA", "POS_MAPPO_NOMA"} <= pols
    if regime == "v1_2":
        assert {"GreedyLocalOrOffload", "NearestUAVFullPower"} <= pols
    else:
        assert {"BudgetPaced", "MyopicGreedy"} <= pols
        assert any(p.startswith("OpportunisticPaced") for p in pols)
    if dec_available():
        assert "DecGreedy" in pols
        if regime == "v3_2e":
            assert any(p.startswith("DecOpportunisticPaced") for p in pols)
    ub = float(next(r for r in per if r["policy"] == bound)["n_success"])
    assert all(float(r["n_success"]) <= ub for r in per)  # paired seeds, 1 episode
    man = json.loads((out / "manifest.json").read_text())
    assert man["llm_client"] == "none" and man["seeds"] == [2000]
    assert len(man["runs"]) == 2
    for r in man["runs"]:
        assert len(r["final_sha256"]) == 64 and r["manifest_git_commit"] and r["regime"] == regime
    assert "git_commit" in man and "git_dirty" in man and man["timestamp"]
    comp = read(out / "comparisons.csv")
    assert {r["comparator_kind"] for r in comp} >= {"best_centralised", "bound"}
    assert {r["method"] for r in comp} == {"POS_MADDPG_NOMA", "POS_MAPPO_NOMA"}


def test_e2e_curves(tmp_path):
    out = tmp_path / "curves"
    extra = [] if dec_available() else ["--skip-missing-dec"]
    r = sh("--curves", "--out", str(out), "--n-episodes", "1", "--workers", "1", *extra)
    assert r.returncode == 0, r.stderr
    rows = read(out / "curve_refs.csv")
    assert {r["regime"] for r in rows} == {"v1_2", "v3_2e"}
    assert {"UB-0", "UB-H", "LocalComputing"} <= {r["policy"] for r in rows}
    assert (out / "manifest.json").exists()
    r2 = sh("--curves", "--out", str(out))
    assert r2.returncode == 2


def test_extra_decentralised_heuristic_spec():
    """Spec 17.6 (d): the tuned DecOpportunisticPaced(m*, k*) is evaluated next to the default one."""
    mod = load_mod()
    specs = mod._specs("v3_2e", False, [(2.0, 2.0)])
    assert ("decentralised", "DecOpportunisticPaced", (2.0, 2.0)) in specs
    assert ("decentralised", "DecOpportunisticPaced", (1.5, 2.0)) in specs
    assert mod._specs("v1_2", False, [(2.0, 2.0)]) == mod._specs("v1_2", False)
    args = mod.build_parser().parse_args(["--runs", "x", "--out", "y", "--extra-dec", "2", "2"])
    assert args.extra_dec == [[2.0, 2.0]]
