"""scripts/c1_nsweep.py (docs/lin2025_spec.md Section 16.1-16.4)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("c1", ROOT / "scripts" / "c1_nsweep.py")
c1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c1)


def test_refusals(tmp_path):
    base = ["--n-list", "8", "--workers", "1"]
    assert c1.main(["--out", str(tmp_path / "a"), "--seeds-start", "1999", "--n-seeds", "1", *base]) == 2
    assert c1.main(["--out", str(tmp_path / "b"), "--seeds-start", "4999", "--n-seeds", "2", *base]) == 2
    assert c1.main(["--out", str(tmp_path / "c"), "--seeds-start", "5000", "--n-seeds", "1", *base]) == 2
    assert c1.main(["--out", str(tmp_path / "d"), "--seeds-start", "100", "--n-seeds", "1", *base]) == 2
    assert c1.main(["--out", str(tmp_path), "--seeds-start", "2000", "--n-seeds", "1", *base]) == 2  # exists
    assert c1.main(["--out", str(tmp_path / "e"), "--regimes", "R-Z", "--n-seeds", "1", *base]) == 2
    assert c1.main(["--out", str(tmp_path / "f"), "--n-list", "1", "--n-seeds", "1", "--workers", "1"]) == 2
    assert not (tmp_path / "a").exists()


def test_policy_sets_and_labels():
    ps = c1.policy_sets("R-C")
    assert ps["centralised"] == ["OpportunisticPaced(m=1.5,k=2)", "BudgetPaced(m=2,k=2)", "MyopicGreedy"]
    assert ps["decentralised"] == ["DecGreedy", "DecOpportunisticPaced(m=1.5,k=2)"]
    assert c1.policy_sets("R-A")["centralised"] == ["GreedyLocalOrOffload", "NearestUAVFullPower"]
    assert c1.policy_sets("R-B")["centralised"] == ["InformedEDFGreedy", "GreedyLocalOrOffload",
                                                    "NearestUAVFullPower"]
    assert c1.policy_sets("R-B")["decentralised"] == ["DecGreedy"]
    for reg in c1.REGIMES:
        for name in [*ps["centralised"], *c1.policy_sets(reg)["decentralised"], "LocalComputing"]:
            assert c1.make_policy(name).name == name
    assert c1.f_c(8) == 3037877644.5754967 and c1.f_c(32) == 3037877644.5754967 * 4


def _synthetic(rng, gap_pp, info_pp, n=30, regime="R-A", nn=8, bound="UB0"):
    rows = []
    for s in range(n):
        ub = 0.90 + rng.normal(0, 0.01)
        cen = ub - gap_pp / 100 + rng.normal(0, 0.003)
        dec = cen - info_pp / 100 + rng.normal(0, 0.003)
        loc = dec - 0.1
        for pol, sr in [(bound, ub), ("GreedyLocalOrOffload", cen), ("NearestUAVFullPower", cen - 0.2),
                        ("DecGreedy", dec), ("LocalComputing", loc)]:
            nt = 80
            ns = round(sr * nt)
            rows.append({"regime": regime, "N": nn, "seed": 2000 + s, "policy": pol, "n_tasks": nt, "n_success": ns,
                         "success_rate": ns / nt, "fail_decode": (nt - ns) // 2, "fail_rate": 0,
                         "fail_deadline": (nt - ns) - (nt - ns) // 2, "fail_energy": 0, "fail_compute": 0})
    return rows


def test_gap_computation_synthetic():
    rng = np.random.default_rng(0)
    rows = _synthetic(rng, 10.0, 6.0) + _synthetic(rng, 2.0, 1.0, nn=16)
    g = c1.compute_gaps(pd.DataFrame(rows)).set_index("N")
    a, b = g.loc[8], g.loc[16]
    assert a["best_centralised"] == "GreedyLocalOrOffload" and a["best_decentralised"] == "DecGreedy"
    assert abs(a["opt_gap_pp"] - 10.0) < 1.0 and abs(a["info_gap_pp"] - 6.0) < 1.0
    assert a["opt_ci_lo_pp"] <= a["opt_gap_pp"] <= a["opt_ci_hi_pp"] and a["opt_ci_lo_pp"] > 0
    assert bool(a["room_for_learning"]) is True and bool(b["room_for_learning"]) is False
    assert 0.4 < a["decode_fail_share_best_centralised"] < 0.6
    assert (g["bound"] == "UB0").all()
    # LocalComputing is a control, never "best centralised"
    assert a["best_centralised_sr"] > a["best_decentralised_sr"]


def test_bootstrap_is_deterministic_and_paired():
    d = np.random.default_rng(1).normal(0.05, 0.02, 50)
    assert c1.paired_bootstrap(d) == c1.paired_bootstrap(d)
    m, lo, hi = c1.paired_bootstrap(d)
    assert lo < m < hi and abs(m - d.mean()) < 1e-12


def _run(tmp_path, name, extra=()):
    out = tmp_path / name
    rc = c1.main(["--out", str(out), "--n-list", "8", "--n-seeds", "1", "--workers", "1", *extra])
    return rc, out


def test_tiny_real_run(tmp_path):
    rc, out = _run(tmp_path, "run")
    assert rc == 0
    for f in ("per_episode.csv", "summary.csv", "gaps.csv", "solver_flags.csv", "manifest.json"):
        assert (out / f).exists(), f
    per = pd.read_csv(out / "per_episode.csv")
    assert set(per["regime"]) == {"R-A", "R-B", "R-C"}
    for reg, bound in [("R-A", "UB0"), ("R-B", "UB0"), ("R-C", "UBH")]:
        p = per[per["regime"] == reg]
        ps = c1.policy_sets(reg)
        want = {bound, "LocalComputing", *ps["centralised"], *ps["decentralised"]}
        assert set(p["policy"]) == want, reg
        ub = p[p["policy"] == bound]["n_success"].iloc[0]
        assert (p["n_success"] <= ub).all()
    # R-A bound with f_c = inf is at least as large as the R-B bound on the same tasks? only check integrality
    gaps = pd.read_csv(out / "gaps.csv")
    assert len(gaps) == 3 and {"opt_gap_pp", "info_gap_pp", "room_for_learning",
                               "decode_fail_share_best_centralised"} <= set(gaps.columns)
    man = json.loads((out / "manifest.json").read_text())
    assert man["llm_client"] == "none" and man["seeds"] == [2000, 2000] and man["workers"] == 1
    assert man["f_c_by_n"]["8"] == 3037877644.5754967 and abs(man["budget_j"] - 0.05 * 0.195574077146875) < 1e-15
    for key in ("git_commit", "git_dirty", "timestamp", "runtime_s", "configs"):
        assert key in man
    assert all(len(v["sha256"]) == 64 for v in man["configs"].values())
    assert len(pd.read_csv(out / "solver_flags.csv")) == 0


def test_stop_rule_ub0_writes_json_and_stops(tmp_path, monkeypatch):
    import uavmec.eval.upper_bound as ub

    monkeypatch.setattr(ub, "ub0_slot_flag", lambda *a, **k: (0, True))
    rc, out = _run(tmp_path, "stop", ["--regimes", "R-A"])
    assert rc == 3
    info = json.loads((out / "stop_rule_violation.json").read_text())
    assert info["regime"] == "R-A" and info["bound"] == 0 and info["success"] > 0 and "slot" in info


def test_stop_rule_ubh_per_episode(tmp_path, monkeypatch):
    import uavmec.eval.upper_bound as ub

    monkeypatch.setattr(ub, "ubh_episode_flag", lambda *a, **k: (0, True))
    rc, out = _run(tmp_path, "stoph", ["--regimes", "R-C"])
    assert rc == 3
    assert json.loads((out / "stop_rule_violation.json").read_text())["regime"] == "R-C"


def test_solver_flags_recorded(tmp_path, monkeypatch):
    import uavmec.eval.upper_bound as ub

    monkeypatch.setattr(ub, "ub0_slot_flag", lambda *a, **k: (8, False))
    rc, out = _run(tmp_path, "flags", ["--regimes", "R-A"])
    assert rc == 0
    fl = pd.read_csv(out / "solver_flags.csv")
    assert len(fl) == 10 and set(fl["regime"]) == {"R-A"} and {"N", "seed", "slot", "bound", "value"} <= set(fl)
