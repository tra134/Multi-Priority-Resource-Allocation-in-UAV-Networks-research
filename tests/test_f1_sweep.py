"""scripts/f1_sweep.py (spec 19.2): seed refusal, overrides, control cell, outputs. Tiny sizes only."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name + "_t", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def f1():
    return _load("f1_sweep")


def test_seed_refusal(f1, tmp_path):
    for s in (5000, 5099, 6000, 7050, 8000, 8099):
        assert f1.check_seeds([s]) is not None
    assert f1.check_seeds(list(range(1000, 1100))) is None and f1.check_seeds(list(range(2000, 2100))) is None
    assert f1.check_seeds([990]) is not None and f1.check_seeds([1000, 2000]) is not None
    assert f1.main(["--out", str(tmp_path / "a"), "--seed-set", "cal", "--n-seeds", "101"]) == 2
    (tmp_path / "ex").mkdir()
    assert f1.main(["--out", str(tmp_path / "ex"), "--seed-set", "cal", "--n-seeds", "1"]) == 2


def test_override_values(f1):
    for n in (8, 16, 24):
        for eta in (0.03, 0.05, 0.07):
            cfg = f1.make_config(n, eta)
            assert cfg.n_sensors == n
            assert cfg.uav_compute_hz == pytest.approx(3037877644.5754967 * n / 8, rel=1e-12)
            assert cfg.sensor_energy_budget_j == pytest.approx(eta * 0.195574077146875, rel=1e-12)
            assert (cfg.n_uavs, cfg.n_subcarriers, cfg.n_slots) == (2, 4, 10)
            assert tuple(cfg.class_weights) == (3, 2, 1)


def test_control_cell_equals_plain_config(f1):
    from uavmec.config import load_config

    assert f1.make_config(8, 0.05) == load_config(ROOT / "configs" / "lin2025_v3_3.yaml")


def test_outputs_and_control_vs_e1_gate(f1, tmp_path):
    out = tmp_path / "f1"
    assert f1.main(["--out", str(out), "--seed-set", "cal", "--n-seeds", "2", "--cells", "8:0.05"]) == 0
    for fn in ("per_episode.csv", "summary.csv", "gaps.csv", "solver_flags.csv", "manifest.json"):
        assert (out / fn).exists()
    man = json.loads((out / "manifest.json").read_text())
    for k in ("git_commit", "git_dirty_tracked", "config_sha256", "grid", "seeds", "workers", "start_utc", "end_utc"):
        assert k in man
    per = pd.read_csv(out / "per_episode.csv")
    assert set(per.policy) == set(f1.POLICY_NAMES) | {f1.UB} and set(per.seed) == {1000, 1001}
    gaps = pd.read_csv(out / "gaps.csv")
    assert len(gaps) == 1 and {"opt_gap_pp", "info_gap_pp", "room_for_learning"} <= set(gaps.columns)
    assert list(per.columns) == OLD_COLS  # schema unchanged by the incremental writer (R2)
    # control (R4): every policy shared with scripts/e1_gate.py matches per episode (atol 1e-12). Shared:
    # OpportunisticPaced(1.5,2), OpportunisticPacedPrio(1.5,2,2,edf), DecOpportunisticPaced(2,2), LocalComputing and
    # UB-H-prio (when both bounds are proven optimal). Absent from e1_gate: DecOpportunisticPacedPrio(m=2,k=3,s=2)
    # (e1_gate only has k=2 for the Dec prio family), so it cannot be compared.
    e1 = _load("e1_gate")
    shared = [*f1.CENTRALISED, "DecOpportunisticPaced(m=2,k=2)", *f1.CONTROL]
    assert f1.DEC_PRIO not in {p.name for p in e1._policies()}
    for seed in (1000, 1001):
        e1rows = {r["policy"]: r for r in e1.run_one(("nominal", seed))}
        for name in shared:
            assert name in e1rows, name
            got = per[(per.policy == name) & (per.seed == seed)].ws.iloc[0]
            assert np.isclose(got, e1rows[name]["ws"], atol=1e-12, rtol=0), (name, seed)
        mine = per[(per.policy == f1.UB) & (per.seed == seed)].iloc[0]
        if bool(mine.ub_optimal) and bool(e1rows[f1.UB]["ub_optimal"]):
            assert np.isclose(mine.ws, e1rows[f1.UB]["ws"], atol=1e-12, rtol=0)


OLD_COLS = ["N", "eta", "seed", "policy", "ws", "success_E", "success_I", "success_N", "n_E", "n_I", "n_N",
            "energy_j", "ub_optimal", "bound_time_s", "job_runtime_s"]


def _fake_job(f1, ub_ws=0.8, bad=None, calls=None):
    """A stand-in for run_job: pol WS 0.5 (0.9 above the bound for the job whose seed is `bad`)."""
    def job(j):
        n, eta, seed, _tl = j
        if calls is not None:
            calls.append(j)
        rows = [{"N": n, "eta": eta, "seed": seed, "policy": p, "ws": 0.9 if seed == bad else 0.5}
                for p in f1.POLICY_NAMES]
        rows.append({"N": n, "eta": eta, "seed": seed, "policy": f1.UB, "ws": ub_ws, "ub_optimal": True})
        return {"rows": rows, "flags": []}
    return job


def test_stop_rule_writes_partial_output_and_exits_3(f1, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(f1, "run_job", _fake_job(f1, bad=1001, calls=calls))
    out = tmp_path / "o"
    rc = f1.main(["--out", str(out), "--seed-set", "cal", "--n-seeds", "3", "--cells", "8:0.05"])
    assert rc == 3
    assert len(calls) == 2  # stopped at the violating job, the third job never ran
    per = pd.read_csv(out / "per_episode.csv")
    assert sorted(set(per.seed)) == [1000, 1001] and list(per.columns) == OLD_COLS
    viol = pd.read_csv(out / "stop_rule_violation.csv")
    assert set(viol.seed) == {1001} and len(viol) == len(f1.POLICY_NAMES)
    assert (out / "manifest.json").exists() and json.loads((out / "manifest.json").read_text())["stop_rule_triggered"]


def test_duplicate_cells_run_once(f1, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(f1, "run_job", _fake_job(f1, calls=calls))
    out = tmp_path / "d"
    assert f1.main(["--out", str(out), "--seed-set", "cal", "--n-seeds", "1", "--cells", "8:0.05", "8:0.05"]) == 0
    assert len(calls) == 1
    assert len(json.loads((out / "manifest.json").read_text())["grid"]) == 1


def test_paired_bootstrap_pairing_resamples_and_determinism(f1, monkeypatch):
    d = np.array([0.1, 0.2, -0.05, 0.3, 0.0])
    assert f1.paired_bootstrap(d) == f1.paired_bootstrap(d)  # RNG seed 0
    assert f1.N_BOOT == 10_000 and f1.BOOT_SEED == 0
    m, lo, hi = f1.paired_bootstrap(d)
    assert m == pytest.approx(d.mean()) and lo <= m <= hi
    assert f1.paired_bootstrap(np.full(7, 0.25)) == (0.25, 0.25, 0.25)
    seen = {}
    real = np.random.default_rng

    class Spy:
        def __init__(self, g):
            self.g = g

        def integers(self, *a, **k):
            seen["shape"] = k.get("size", a[2] if len(a) > 2 else None)
            return self.g.integers(*a, **k)

        def __getattr__(self, name):
            return getattr(self.g, name)

    def spy(seed=None):
        seen["seed"] = seed
        return Spy(real(seed))

    monkeypatch.setattr(np.random, "default_rng", spy)
    f1.paired_bootstrap(d)
    assert seen["seed"] == 0 and seen["shape"] == (10_000, d.size)
    # pairing: resampling the per-episode differences is not the same as differencing independent resamples
    a, b = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0, 4.0])
    assert f1.paired_bootstrap(a - b) == (0.0, 0.0, 0.0)  # identical series: the paired CI is degenerate


def _gaps_for(f1, ub, pol, n=40):
    rows = []
    for s in range(n):
        for p in f1.POLICY_NAMES:
            rows.append({"N": 8, "eta": 0.05, "seed": s, "policy": p, "ws": pol})
        rows.append({"N": 8, "eta": 0.05, "seed": s, "policy": f1.UB, "ws": ub})
    return f1.compute_gaps(pd.DataFrame(rows)).iloc[0]


def test_room_flag_boundaries(f1):
    assert bool(_gaps_for(f1, 0.55, 0.50).room_for_learning)  # 5.0 pp exactly (up to float), CI low > 0
    assert not bool(_gaps_for(f1, 0.549, 0.50).room_for_learning)  # 4.9 pp
    assert bool(_gaps_for(f1, 0.60, 0.50).room_for_learning)
    assert not bool(_gaps_for(f1, 0.50, 0.50).room_for_learning)  # zero gap, CI low == 0
    # mean gap >= 5 pp but CI low <= 0 (noisy gap): no flag
    rows = []
    for s in range(20):
        g = 0.40 if s % 2 else -0.30  # mean 0.05, huge spread
        for p in f1.POLICY_NAMES:
            rows.append({"N": 8, "eta": 0.05, "seed": s, "policy": p, "ws": 0.5})
        rows.append({"N": 8, "eta": 0.05, "seed": s, "policy": f1.UB, "ws": 0.5 + g})
    r = f1.compute_gaps(pd.DataFrame(rows)).iloc[0]
    assert r.opt_gap_pp >= 5.0 and r.opt_ci_lo_pp <= 0 and not bool(r.room_for_learning)


def test_non_optimal_dual_bound_is_floored_and_flagged(f1, monkeypatch):
    import uavmec.eval.upper_bound as ub

    monkeypatch.setattr(ub, "ubh_prio_episode_flag", lambda *a, **k: (50.7, False))
    res = f1.run_job((8, 0.05, 1000, 5.0))
    ubrow = next(r for r in res["rows"] if r["policy"] == f1.UB)
    assert ubrow["ub_optimal"] is False
    assert len(res["flags"]) == 1
    fl = res["flags"][0]
    assert (fl["N"], fl["eta"], fl["seed"], fl["bound"]) == (8, 0.05, 1000, f1.UB) and fl["value"] == 50.0
    assert 0.0 < ubrow["ws"] <= 1.0
