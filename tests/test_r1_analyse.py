"""Tests of scripts/r1_analyse.py on synthetic frames only (spec 20.3, 20.5, A-71)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
COUNTERS_ = ["violations", "cap_violations", "reserved_violations", "gamma_violations"]
M3_ = "M2+M3'"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


r1 = _load("r1_analyse")
f3 = _load("f3_analyse")

N = 30
CKPTS = ["c0", "c1", "c2"]
MODES = ["nominal", "O1", "O2", "O3"]
LEARNED = {"MAPPO", "PD-ES-MAPPO", "M2+M3'", "M2+M3'+M4'-Rule", "X1"}
def V(**kw):
    return kw


ARMS = ["UB-H-prio", "M2", "MAPPO", "PD-ES-MAPPO", "M2+M3'", "M2+M3'+M4'-Rule", "X1"]
COLS = ["arm", "mode", "checkpoint", "seed", "ws", "success_E", "window_success_E",
        "window_n_E", "violations", "cap_violations", "reserved_violations",
        "gamma_violations", "n_triggers"]


def make(spec=None, n_empty=0, seed=1, n=N):
    """spec[arm] = V(ws=, success_E=, window=) base values; small seed noise shared."""
    rng = np.random.default_rng(seed)
    base = {a: V(ws=0.5, success_E=0.8, window=0.6) for a in ARMS}
    for a, v in (spec or {}).items():
        base[a].update(v)
    noise = {(m, s): rng.normal(0, 0.01, 3) for m in MODES for s in range(n)}
    rows = []
    for a in ARMS:
        for m in MODES:
            for s in range(n):
                for c in (CKPTS if a in LEARNED else ["-"]):
                    nz = noise[(m, s)]
                    n_win = 0 if m == "nominal" else (0 if s < n_empty else 5)
                    wnd = np.nan if n_win == 0 else base[a]["window"] + nz[2]
                    rows.append([a, m, c, 9000 + s, base[a]["ws"] + nz[0],
                                 base[a]["success_E"] + nz[1], wnd, n_win, 0, 0, 0, 0, 1])
    return pd.DataFrame(rows, columns=COLS)


GOOD = {
    "M2+M3'": V(ws=0.53, success_E=0.8, window=0.6),
    "M2+M3'+M4'-Rule": V(ws=0.53, success_E=0.8, window=0.66),
}


def test_h_r1_pass_and_numbers():
    res = r1.h_r1(make(GOOD))
    assert res["status"] == "pass"
    assert res["ws_nominal"]["mean"] == pytest.approx(0.03)
    assert res["ws_nominal"]["ci_lo"] > 0
    assert res["success_E_nominal"]["mean"] == pytest.approx(0.0, abs=1e-12)


def test_h_r1_threshold_edge_tolerance():
    per = make({"M2+M3'": V(ws=0.5 + 0.025 - 5e-10)})
    assert r1.h_r1(per)["status"] == "pass"  # within 1e-9
    per = make({"M2+M3'": V(ws=0.5 + 0.025 - 1e-6)})
    assert r1.h_r1(per)["status"] == "fail"


def test_h_r1_ci_lower_fail():
    per = make({"M2+M3'": V(ws=0.53)})
    # make the paired differences noisy so that the CI includes 0 while the mean is >= 0.025
    mask = (per["arm"] == "M2+M3'") & (per["mode"] == "nominal")
    rng = np.random.default_rng(5)
    per.loc[mask, "ws"] += np.repeat(rng.normal(0, 0.5, N), 3)
    res = r1.h_r1(per)
    assert res["ws_nominal"]["ci_lo"] <= 0 or res["ws_nominal"]["mean"] < 0.025 - 1e-9
    assert res["status"] == "fail"


def test_h_r1_emergency_guardrail_fail_and_edge():
    res = r1.h_r1(make({"M2+M3'": V(ws=0.53, success_E=0.8 - 0.0101)}))
    assert res["status"] == "fail"
    assert res["success_E_nominal"]["passes"] is False
    res = r1.h_r1(make({"M2+M3'": V(ws=0.53, success_E=0.8 - 0.010 + 5e-10)}))
    assert res["status"] == "pass"
    assert "ci_lo" in res["success_E_nominal"]  # CI reported


def test_h_r2_pass():
    res = r1.h_r2(make(GOOD))
    assert res["status"] == "pass"
    assert res["primary"]["mean"] == pytest.approx(0.06)
    assert res["g_e4_safe"] is True
    assert res["guardrail"]["passes"] is True


def test_h_r2_threshold_and_ci_fail():
    assert r1.h_r2(make({"M2+M3'+M4'-Rule": V(ws=0.53, window=0.6 + 0.039)}))["status"] == "fail"
    assert r1.h_r2(make({"M2+M3'+M4'-Rule": V(ws=0.53, window=0.6 + 0.04 - 5e-10)}))["status"] == "pass"


def test_h_r2_ws_guardrail_fail_nominal_and_ood():
    res = r1.h_r2(make({"M2+M3'": V(ws=0.53), "M2+M3'+M4'-Rule": V(ws=0.53 - 0.0101, window=0.66)}))
    assert res["guardrail"]["passes"] is False and res["status"] == "fail"
    res = r1.h_r2(make({"M2+M3'": V(ws=0.53), "M2+M3'+M4'-Rule": V(ws=0.53 - 0.010 + 5e-10, window=0.66)}))
    assert res["guardrail"]["passes"] is True and res["status"] == "pass"


@pytest.mark.parametrize("arm", ["M2+M3'", "M2+M3'+M4'-Rule"])
@pytest.mark.parametrize("col", ["violations", "cap_violations", "reserved_violations", "gamma_violations"])
def test_g_e4_unsafe(arm, col):
    per = make(GOOD)
    i = per.index[(per["arm"] == arm) & (per["mode"] == "O2")][7]
    per.loc[i, col] = 1
    assert r1.g_e4_safe(per) is False
    res = r1.h_r2(per)
    assert res["g_e4_safe"] is False and res["status"] == "fail"
    assert r1.g_e4_per_arm(per)[arm][col] == 1


def test_g_e4_other_arm_does_not_count_but_is_reported():
    per = make(GOOD)
    per.loc[per.index[per["arm"] == "X1"][0], "cap_violations"] = 2
    assert r1.g_e4_safe(per) is True
    assert r1.g_e4_per_arm(per)["X1"]["cap_violations"] == 2


def test_g_e4_nan_raises():
    per = make(GOOD)
    per.loc[per.index[per["arm"] == "M2+M3'"][0], "violations"] = np.nan
    with pytest.raises(ValueError):
        r1.g_e4_safe(per)


def test_empty_window_dropped_consistently():
    per = make(GOOD, n_empty=4)
    res = r1.h_r2(per)
    assert res["primary"]["n"] == 3 * (N - 4)
    assert res["primary"]["n_dropped"] == 12
    assert res["guardrail"]["ood_n"] == 3 * (N - 4)  # same dropped set
    d = r1.decomposition(per)
    assert d["full_minus_M2M3"]["n"] == 3 * (N - 4)


def test_checkpoint_averaging():
    per = make(GOOD)
    mask = (per["arm"] == "M2+M3'") & (per["mode"] == "nominal")
    per.loc[mask & (per["checkpoint"] == "c0"), "ws"] += 0.3
    per.loc[mask & (per["checkpoint"] == "c1"), "ws"] -= 0.3
    # c2 unchanged: mean over checkpoints is unchanged
    assert r1.h_r1(per)["ws_nominal"]["mean"] == pytest.approx(0.03)


def test_matches_f3_paired_and_ci():
    per = make(GOOD, n_empty=2)
    expected = f3.paired(per, "M2+M3'+M4'-Rule", "M2", "window_success_E", ["O1", "O2", "O3"])
    res = r1.h_r2(per)
    assert res["primary"]["mean"] == float(np.mean(expected["diff"]))
    lo, hi = f3.ci(expected["diff"])
    assert res["primary"]["ci_lo"] == lo and res["primary"]["ci_hi"] == hi
    assert res["primary"]["n_pairs"] == expected["n_pairs"]
    assert res["primary"]["n_dropped"] == expected["n_dropped"]


def test_bootstrap_deterministic():
    per = make(GOOD)
    assert r1.analyse(per) == r1.analyse(per)


def test_decomposition_and_x1():
    per = make({**GOOD, "X1": V(window=0.63)})
    d = r1.decomposition(per)
    assert d["full_minus_M2M3"]["mean"] == pytest.approx(0.06)
    assert d["M2M3_minus_M2"]["mean"] == pytest.approx(0.0, abs=1e-12)
    assert d["X1_minus_M2"]["mean"] == pytest.approx(0.03)
    for k in d.values():
        assert k["ci_lo"] <= k["mean"] <= k["ci_hi"]


def test_h_r3_blocks():
    per = make({**GOOD, "PD-ES-MAPPO": V(ws=0.52, success_E=0.7, window=0.5),
                "MAPPO": V(ws=0.51, success_E=0.6, window=0.4)})
    h = r1.h_r3(per)
    assert h["PD-ES-MAPPO"]["nominal"]["ws"]["mean"] == pytest.approx(0.01)
    assert h["PD-ES-MAPPO"]["nominal"]["success_E"]["mean"] == pytest.approx(0.1)
    assert h["MAPPO"]["ood"]["window_success_E"]["mean"] == pytest.approx(0.2)
    assert set(h["MAPPO"]["ood"]) == {"ws", "window_success_E", "success_E"}


def test_reference_table():
    ref = r1.reference_table(make(GOOD))
    ub = ref["UB-H-prio"]["nominal"]
    assert "success_E" not in ub and "window_success_E" not in ub
    assert ref["M2"]["O1"]["window_success_E"] == pytest.approx(0.6, abs=0.02)
    assert "window_success_E" not in ref["M2"]["nominal"] or ref["M2"]["nominal"]["window_success_E"] is None
    assert set(ref) == set(ARMS)


def test_input_validation():
    per = make(GOOD).drop(columns=["n_triggers"])
    with pytest.raises(ValueError):
        r1.analyse(per)


def test_g_e4_per_arm_nan_out_of_scope():
    per = make(GOOD)
    per.loc[per.index[per["arm"] == "UB-H-prio"], COUNTERS_] = np.nan
    per.loc[per.index[per["arm"] == "X1"][0], "cap_violations"] = np.nan
    out = r1.g_e4_per_arm(per)
    assert out["UB-H-prio"]["violations"] is None
    assert out["X1"]["cap_violations"] is None and out["X1"]["violations"] == 0
    assert out[M3_]["violations"] == 0
    assert r1.g_e4_safe(per) is True
    json.dumps(out)
    per.loc[per.index[per["arm"] == "M2+M3'"][0], "violations"] = np.nan
    with pytest.raises(ValueError):
        r1.g_e4_per_arm(per)
    with pytest.raises(ValueError):
        r1.g_e4_safe(per)


def test_seed_check_ok_and_failures():
    assert r1.seed_check(make(GOOD, n=100))["ok"] is True
    assert r1.seed_check(make(GOOD))["ok"] is False  # 30 seeds
    per = make(GOOD, n=100)
    sc = r1.seed_check(per[~((per["arm"] == "X1") & (per["mode"] == "O2"))])
    assert sc["ok"] is False and ["X1", "O2"] in [list(m) for m in sc["missing"]]
    per = make(GOOD, n=100)
    per = per[~((per["arm"] == M3_) & (per["checkpoint"] == "c1") & (per["seed"] == 9050))]
    sc = r1.seed_check(per)
    assert sc["ok"] is False and sc["bad"]
    per = make(GOOD, n=100)
    per.loc[per["seed"] == 9099, "seed"] = 9100
    assert r1.seed_check(per)["ok"] is False
    assert "seed_check" in r1.analyse(make(GOOD))


def test_cli_partial(tmp_path):
    csv = tmp_path / "p.csv"
    make(GOOD).to_csv(csv, index=False)
    base = [sys.executable, str(ROOT / "scripts" / "r1_analyse.py"), "--per-episode", str(csv)]
    out = tmp_path / "refused"
    assert subprocess.run([*base, "--out", str(out)], check=False, capture_output=True).returncode != 0
    assert not out.exists()
    out = tmp_path / "partial"
    assert subprocess.run([*base, "--out", str(out), "--allow-partial"], check=False,
                          capture_output=True).returncode == 0
    rep = json.loads((out / "report.json").read_text())
    assert rep["partial"] is True
    assert rep["h_r1"]["status"] == "not valid (partial)"
    assert rep["h_r2"]["status"] == "not valid (partial)"


def test_cli(tmp_path):
    csv = tmp_path / "per_episode.csv"
    make(GOOD, n=100).to_csv(csv, index=False)
    out = tmp_path / "out"
    cmd = [sys.executable, str(ROOT / "scripts" / "r1_analyse.py"), "--per-episode", str(csv), "--out", str(out)]
    assert subprocess.run(cmd, check=False, capture_output=True).returncode == 0
    rep = json.loads((out / "report.json").read_text())
    assert rep["h_r1"]["status"] == "pass" and rep["h_r2"]["status"] == "pass"
    assert rep["partial"] is False
    assert subprocess.run(cmd, check=False, capture_output=True).returncode != 0  # never overwrite
