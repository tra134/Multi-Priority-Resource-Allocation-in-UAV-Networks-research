"""Tests of the F3 report driver on synthetic data (no test-seed file is read)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import f3_report as fr

MODES = ("nominal", "emergency_surge", "cpu_drop", "load_concentration")
SEEDS = list(range(8000, 8100))


def _rows(arm, ckpts, rng, ws=0.4, se=0.2, with_se=True):
    out = []
    for c in ckpts:
        for m in MODES:
            for s in SEEDS:
                r = {"arm": arm, "mode": m, "checkpoint": c, "seed": s, "ws": ws + 0.01 * rng.standard_normal(),
                     "success_E": (se + 0.01 * rng.standard_normal()) if with_se else np.nan,
                     "window_success_E": np.nan if m == "nominal" else se, "window_n_E": 0 if m == "nominal" else 3,
                     "violations": 0, "reserved_violations": 0}
                out.append(r)
    return out


def _write(tmp_path, a2_viol=0, not_measured=True):
    rng = np.random.default_rng(1)
    ck = ["c0", "c1", "c2"]
    rows = (_rows("A0", ck, rng) + _rows("A1", ck, rng, se=0.25) + _rows("UB-H-prio", ["none"], rng, with_se=False)
            + [r for r in _rows("S5", ck, rng) if r["mode"] == "nominal"])
    p1, p2 = tmp_path / "p1", tmp_path / "p2"
    p1.mkdir()
    p2.mkdir()
    pd.DataFrame(rows).to_csv(p1 / "per_episode.csv", index=False)
    (p1 / "manifest.json").write_text(json.dumps({"completed": True}))
    pd.DataFrame([{"arm": "A2", "violations": a2_viol, "reserved_violations": 0}]).to_csv(p2 / "per_episode.csv",
                                                                                           index=False)
    (p2 / "manifest.json").write_text(json.dumps({"completed": True, "not_measured": not_measured,
                                                  "infra_fraction": 0.79, "calls_made": 10, "call_cap": 2500,
                                                  "calls_refused": 0, "http_status_hist": {"429": 8}}))
    return p1, p2


def test_stat_empty_or_all_nan_is_none():
    assert fr._stat([]) is None
    assert fr._stat([np.nan, np.nan]) is None
    assert fr._stat([1.0, np.nan, 3.0])["n"] == 2


def test_report_end_to_end(tmp_path):
    p1, p2 = _write(tmp_path)
    res = fr.main(p1, p2, tmp_path / "out")
    assert (tmp_path / "out" / "report.json").exists()
    assert res["H_M2"]["status"] == "untested"
    assert res["H_M4"]["status"] == "not computed"
    assert res["H_M1"]["primary"]["mean"] == pytest.approx(0.05)
    assert res["G_E4"] == {"phase1_A1_S5": "safe", "all_A1_A2_S5": "safe"}
    ub = [d for d in res["describe"] if d["arm"] == "UB-H-prio"]
    assert all(d["success_E"] is None for d in ub) and all(d["ws"] is not None for d in ub)
    s5 = [d for d in res["describe"] if d["arm"] == "S5"]
    assert len(s5) == 1 and "ws" not in s5[0] and "success_E" not in s5[0]


def test_a2_violation_makes_all_unsafe(tmp_path):
    p1, p2 = _write(tmp_path, a2_viol=1)
    res = fr.main(p1, p2, tmp_path / "out")
    assert res["G_E4"] == {"phase1_A1_S5": "safe", "all_A1_A2_S5": "unsafe"}


def test_refuses_existing_out(tmp_path):
    p1, p2 = _write(tmp_path)
    (tmp_path / "out").mkdir()
    with pytest.raises(SystemExit):
        fr.main(p1, p2, tmp_path / "out")


def test_refuses_wrong_seeds(tmp_path):
    p1, p2 = _write(tmp_path)
    df = pd.read_csv(p1 / "per_episode.csv")
    df[df["seed"] != 8099].to_csv(p1 / "per_episode.csv", index=False)
    with pytest.raises(SystemExit):
        fr.main(p1, p2, tmp_path / "out")
