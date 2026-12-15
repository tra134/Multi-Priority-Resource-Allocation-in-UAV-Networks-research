"""scripts/r1_ext_val.py: selection of V (S-G3) and ablation of M3' (S-G4) on validation seeds 2000-2099 (spec 20.10).
Written before the code. Real runs use 2 seeds into tmp_path and no success value is asserted against a number."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
STORED = ROOT / "results/r1_supp_compare_2026-12-15/per_episode.csv"
HAVE = STORED.is_file() and all((ROOT / f"results/r1_m3_train_2026-12-14/seed{i}/final.pt").is_file() for i in range(3))
needs = pytest.mark.skipif(not HAVE, reason="gitignored results missing")
THR = 0.4445702080601491


@pytest.fixture(scope="module")
def ev():
    spec = importlib.util.spec_from_file_location("r1_ext_val", ROOT / "scripts" / "r1_ext_val.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ guards
@pytest.mark.parametrize("bad", [[9000], [5000], [1000], [2100], [1999], [], [2001, 2000], [2000, 2000], [2099, 9000]])
def test_only_validation_seeds(ev, bad, tmp_path):
    with pytest.raises(ValueError):
        ev.check_seeds(bad)
    for f in (ev.lyapunov, ev.ablation):
        with pytest.raises(ValueError):
            f(tmp_path / "o", bad)
    assert not (tmp_path / "o").exists()


def test_never_overwrites(ev, tmp_path):
    for f in (ev.lyapunov, ev.ablation):
        with pytest.raises(FileExistsError):
            f(tmp_path, [2000])


# ------------------------------------------------------------------------------------------------ selection of V
def _grid(rows):
    """rows: list of (V, ws, success_E) in listed order."""
    return [{"V": v, "ws": w, "success_E": s} for v, w, s in rows]


def test_constants(ev):
    assert list(ev.V_GRID) == [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
    assert ev.WS_THRESHOLD == 0.4445702080601491 and ev.SELECT_TOL == 1e-12
    assert (ev.VAL, tuple(ev.MODES)) == ((2000, 2099), ("nominal", "O1", "O2", "O3"))


def test_select_highest_emergency_among_qualifying(ev):
    g = _grid([(0.001, 0.50, 0.20), (0.003, 0.45, 0.40), (0.01, 0.40, 0.90), (0.03, 0.46, 0.30)])
    s = ev.select_v(g)
    assert s["V"] == 0.003 and s["fallback"] is False and s["qualifying"] == [0.001, 0.003, 0.03]


def test_select_tie_goes_to_first_listed(ev):
    g = _grid([(0.001, 0.50, 0.30), (0.003, 0.60, 0.30), (0.01, 0.55, 0.30)])
    assert ev.select_v(g)["V"] == 0.001


def test_select_threshold_tolerance(ev):
    inside = ev.select_v(_grid([(0.001, THR - 5e-13, 0.9), (0.003, 0.5, 0.1)]))
    assert inside["V"] == 0.001
    outside = ev.select_v(_grid([(0.001, THR - 2e-12, 0.9), (0.003, 0.5, 0.1)]))
    assert outside["V"] == 0.003 and outside["qualifying"] == [0.003]


def test_select_fallback_highest_ws_ties_first(ev):
    g = _grid([(0.001, 0.40, 0.9), (0.003, 0.43, 0.1), (0.01, 0.43, 0.8)])
    s = ev.select_v(g)
    assert s["V"] == 0.003 and s["fallback"] is True and s["qualifying"] == []


def test_select_from_per_episode_means(ev):
    rows = []
    for v, (w, e) in {0.001: (0.5, 0.2), 0.003: (0.46, 0.4)}.items():
        for seed in (2000, 2001):
            rows.append({"arm": ev.lyap_arm(v), "mode": "nominal", "checkpoint": "-", "seed": seed,
                         "ws": w + (0.01 if seed == 2000 else -0.01), "success_E": e})
    g = ev.grid_means(pd.DataFrame(rows), [0.001, 0.003])
    assert [x["V"] for x in g] == [0.001, 0.003] and g[0]["ws"] == pytest.approx(0.5)
    assert ev.select_v(g)["V"] == 0.003


# ------------------------------------------------------------------------------------------------ flag
def _st(mean, lo):
    return {"mean": mean, "ci_lo": lo, "ci_hi": lo + 1, "n": 100}


@pytest.mark.parametrize("mean, lo, want", [
    (0.01, 0.001, "contributes"), (0.01 - 5e-10, 0.001, "contributes"), (0.01 - 2e-9, 0.001, "no contribution shown"),
    (0.02, 0.0, "no contribution shown"), (0.02, -0.001, "no contribution shown"), (-0.05, 0.1, "no contribution shown")])
def test_flag_logic(ev, mean, lo, want):
    assert ev.contribution_flag(_st(mean, lo)) == want


# ------------------------------------------------------------------------------------------------ checkpoints
def _fake(tmp, variant, ep=50000, seeds=(0, 1, 2), skip=None):
    for i in seeds:
        d = tmp / f"{variant}_seed{i}"
        d.mkdir(parents=True, exist_ok=True)
        if (variant, i) != skip:
            torch.save({"learner": {}, "episode": ep}, d / "final.pt")
        (d / "manifest.json").write_text("{}")


def test_trained_checkpoints_must_exist_and_be_complete(ev, tmp_path):
    _fake(tmp_path, "unbounded", skip=("unbounded", 1))
    with pytest.raises(FileNotFoundError):
        ev.check_trained("unbounded", tmp_path)
    _fake(tmp_path / "b", "unbounded", ep=49500)
    with pytest.raises(ValueError, match="50000|50 000"):
        ev.check_trained("unbounded", tmp_path / "b")
    _fake(tmp_path / "c", "unbounded")
    runs = ev.check_trained("unbounded", tmp_path / "c")
    assert [Path(r).name for r in runs] == ["unbounded_seed0", "unbounded_seed1", "unbounded_seed2"]


def test_ablation_refuses_before_creating_output(ev, tmp_path):
    _fake(tmp_path / "t", "unbounded", ep=100)
    with pytest.raises(ValueError):
        ev.ablation(tmp_path / "o", [2000], modes=("nominal",), arms=("M2", "M2+M3'", "unbounded"), train_dir=tmp_path / "t")
    with pytest.raises(FileNotFoundError):
        ev.ablation(tmp_path / "o", [2000], modes=("nominal",), arms=("M2", "M2+M3'", "unbounded_no_shield"), train_dir=tmp_path / "t")
    assert not (tmp_path / "o").exists()


# ------------------------------------------------------------------------------------------------ arms and jobs
def test_arm_list(ev):
    assert list(ev.ABLATION_ARMS) == ["M2", "M2+M3'", "unbounded", "unbounded_no_shield",
                                      "fix_m", "fix_k", "fix_b", "only_m", "only_k", "only_b"]
    assert ev.MASKS == {"fix_m": (False, True, True), "fix_k": (True, False, True), "fix_b": (True, True, False),
                        "only_m": (True, False, False), "only_k": (False, True, False), "only_b": (False, False, True)}


def test_plan_jobs(ev, tmp_path):
    jobs = ev.plan_jobs(ev.ABLATION_ARMS, ev.MODES, tmp_path)
    assert len(jobs) == 4 + 12 + 24 + 72
    assert jobs[0] == ("M2", "nominal", "-") and jobs[4][0] == "M2+M3'"
    assert {j[1] for j in jobs} == set(ev.MODES)
    assert ("unbounded", "O2", f"{tmp_path}/unbounded_seed2".replace(str(ROOT) + "/", "")) in jobs or any(
        j[0] == "unbounded" and j[2].endswith("unbounded_seed2") for j in jobs)
    assert all(j[2].startswith("results/r1_m3_train_2026-12-14/seed") for j in jobs if j[0] in ev.MASKS)


# ------------------------------------------------------------------------------------------------ report
def _synthetic(ev, m3_gain=0.04):
    rng = np.random.default_rng(0)
    seeds = list(range(2000, 2030))
    base = {m: rng.uniform(0.3, 0.5, len(seeds)) for m in ev.MODES}
    eff = {"M2": 0.0, "M2+M3'": m3_gain, "unbounded": 0.03, "unbounded_no_shield": 0.01, "fix_m": 0.039, "fix_k": 0.005,
           "fix_b": m3_gain, "only_m": 0.0, "only_k": 0.02, "only_b": 0.0}
    rows = []
    for arm, e in eff.items():
        for mode in ev.MODES:
            for ck in ("-",) if arm == "M2" else ("c0", "c1"):
                for i, s in enumerate(seeds):
                    w = base[mode][i] + e + (0.0 if ck != "c1" else 0.002)
                    rows.append({"arm": arm, "mode": mode, "checkpoint": ck, "seed": s, "ws": w, "success_E": w / 2,
                                 "window_success_E": (w if mode != "nominal" else np.nan),
                                 "window_n_E": 0 if mode == "nominal" else 3})
    return pd.DataFrame(rows)


def test_report_on_synthetic_rows(ev):
    per = _synthetic(ev)
    rep = ev.ablation_report(per, ev.MODES)
    assert rep["n_variants"] == 8 and rep["n_flag_comparisons"] == 8 and rep["n_comparisons"] == 8 * 2 * 5
    v = rep["variants"]
    assert v["fix_k"]["m3_minus_variant"]["ws_nominal"]["mean"] == pytest.approx(0.035, abs=1e-9)
    assert v["fix_k"]["flag"] == "contributes"
    assert v["fix_m"]["flag"] == "no contribution shown"  # 0.001 < 1 pp
    assert v["fix_b"]["flag"] == "no contribution shown"
    assert v["only_k"]["variant_minus_m2"]["ws_nominal"]["mean"] == pytest.approx(0.021, abs=1e-9)  # + half of the 0.002 of c1
    assert v["only_b"]["m3_minus_variant"]["success_E_ood"]["mean"] == pytest.approx(0.02, abs=1e-9)
    assert set(v["unbounded"]["m3_minus_variant"]) == {"ws_nominal", "success_E_nominal", "ws_ood", "success_E_ood",
                                                       "window_success_E_ood"}
    assert v["unbounded"]["m3_minus_variant"]["window_success_E_ood"]["mean"] == pytest.approx(0.01, abs=1e-9)
    assert rep["flag_rule"]["threshold_pp"] == 1.0 and rep["flag_rule"]["tolerance"] == 1e-9


def test_report_counters(ev):
    c = pd.DataFrame([{"arm": "unbounded", "mode": "nominal", "checkpoint": "a", "n_actions": 10, "n_shield_changed": 2,
                       "n_above_cap": 0},
                      {"arm": "unbounded", "mode": "O1", "checkpoint": "a", "n_actions": 5, "n_shield_changed": 1,
                       "n_above_cap": 0}])
    assert ev.sum_counters(c)["unbounded"] == {"n_actions": 15, "n_shield_changed": 3, "n_above_cap": 0}


# ------------------------------------------------------------------------------------------------ reproduction
def _stored(ev):
    rows = [{"arm": "M2", "mode": "nominal", "checkpoint": "-", "seed": s, "ws": 0.5 + s * 1e-3, "success_E": 0.25,
             "window_success_E": np.nan, "window_n_E": 0, "violations": 0, "cap_violations": np.nan,
             "reserved_violations": 0, "gamma_violations": np.nan, "n_triggers": 0} for s in (2000, 2001, 2002)]
    return pd.DataFrame(rows)


def test_reproduction_check(ev):
    st = _stored(ev)
    ev.check_reproduction(st.iloc[:2].copy(), st)  # subset of seeds, NaN equal NaN
    bad = st.iloc[:2].copy()
    bad.loc[bad.index[1], "ws"] += 1e-12
    with pytest.raises(ev.ReproductionError):
        ev.check_reproduction(bad, st)
    gone = st.iloc[:2].copy()
    gone["seed"] = [2000, 2050]
    with pytest.raises(ev.ReproductionError):
        ev.check_reproduction(gone, st)


# ------------------------------------------------------------------------------------------------ real runs, 2 seeds
@needs
def test_lyapunov_two_seeds(ev, tmp_path):
    out = tmp_path / "ly"
    ev.lyapunov(out, [2000, 2001])
    man = json.loads((out / "manifest.json").read_text())
    assert man["completed"] is True and man["llm_client"] == "none" and man["seeds"] == [2000, 2001]
    assert {"git_commit", "git_dirty", "git_status_porcelain", "timestamp", "inputs_sha256"} <= set(man)
    sel = json.loads((out / "selection.json").read_text())
    assert sel["V"] in ev.V_GRID and len(sel["grid"]) == 6 and sel["threshold"] == THR
    per = pd.read_csv(out / "per_episode.csv")
    assert set(per["arm"]) == {"M2", "DecOppPaced", *[ev.lyap_arm(v) for v in ev.V_GRID]}
    assert set(per["mode"]) == {"nominal"} and len(per) == 8 * 2
    assert len(list((out / "jobs").glob("*.csv"))) == 8


@needs
def test_lyapunov_stops_on_reproduction_mismatch(ev, tmp_path):
    st = pd.read_csv(STORED)
    st.loc[(st["arm"] == "M2") & (st["mode"] == "nominal") & (st["seed"] == 2000), "ws"] += 1e-9
    alt = tmp_path / "stored.csv"
    st.to_csv(alt, index=False)
    with pytest.raises(ev.ReproductionError):
        ev.lyapunov(tmp_path / "ly", [2000, 2001], stored=alt)
    man = json.loads((tmp_path / "ly" / "manifest.json").read_text())
    assert man["completed"] is False
    assert not (tmp_path / "ly" / "per_episode.csv").exists()


@needs
def test_manifest_first_and_incomplete_on_crash(ev, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(ev, "_variant_rows", boom)
    with pytest.raises(RuntimeError):
        ev.ablation(tmp_path / "ab", [2000], modes=("nominal",), arms=("M2", "M2+M3'", "fix_m"))
    man = json.loads((tmp_path / "ab" / "manifest.json").read_text())
    assert man["completed"] is False and man["arms"] == ["M2", "M2+M3'", "fix_m"] and man["llm_client"] == "none"


@needs
def test_ablation_two_seeds(ev, tmp_path):
    out = tmp_path / "ab"
    arms = ("M2", "M2+M3'", "fix_m", "only_k")
    rep = ev.ablation(out, [2000, 2001], modes=("nominal",), arms=arms)
    man = json.loads((out / "manifest.json").read_text())
    assert man["completed"] is True and man["arms"] == list(arms)
    per = pd.read_csv(out / "per_episode.csv")
    assert set(per["arm"]) == set(arms) and len(per) == 2 * (1 + 3 + 3 + 3)
    cnt = pd.read_csv(out / "counters.csv")
    assert set(cnt["arm"]) == {"fix_m", "only_k"} and len(cnt) == 6
    assert set(rep["variants"]) == {"fix_m", "only_k"}
    assert "m3_minus_variant" in rep["variants"]["fix_m"]


def test_no_slow_loop_guard(ev):
    ok = [{"seed": 2000, "n_triggers": 0, "n_calls": 0, "n_directive_slots": 0}]
    ev.check_no_slow_loop(ok, "fix_m")
    for key in ("n_triggers", "n_calls", "n_directive_slots"):
        with pytest.raises(RuntimeError, match="slow loop"):
            ev.check_no_slow_loop([{**ok[0], key: 1}], "fix_m")


# ------------------------------------------------------------------------------------------------ parallel workers
@needs
def test_workers_equal_serial(ev, tmp_path):
    arms = ("M2", "M2+M3'", "fix_m", "only_k")
    a, b = tmp_path / "s", tmp_path / "p"
    ev.ablation(a, [2000, 2001], modes=("nominal",), arms=arms, workers=1)
    ev.ablation(b, [2000, 2001], modes=("nominal",), arms=arms, workers=3)
    for f in ("per_episode.csv", "counters.csv", "report.json"):
        assert (a / f).read_bytes() == (b / f).read_bytes(), f
    assert sorted(p.name for p in (a / "jobs").iterdir()) == sorted(p.name for p in (b / "jobs").iterdir())
    ma, mb = (json.loads((d / "manifest.json").read_text()) for d in (a, b))
    assert (ma["workers"], mb["workers"]) == (1, 3) and mb["completed"] is True


@needs
def test_workers_failing_job_leaves_incomplete(ev, tmp_path):
    with pytest.raises(RuntimeError, match="injected"):
        ev.ablation(tmp_path / "ab", [2000], modes=("nominal",), arms=("M2", "M2+M3'", "fix_m", "only_k"), workers=2,
                    _fail_arm="only_k")
    man = json.loads((tmp_path / "ab" / "manifest.json").read_text())
    assert man["completed"] is False and man["workers"] == 2
    assert not (tmp_path / "ab" / "per_episode.csv").exists()


def test_workers_validation(ev, tmp_path):
    with pytest.raises(ValueError):
        ev.ablation(tmp_path / "o", [2000], workers=0)
    with pytest.raises(ValueError):
        ev._run_job("fix_m", "nominal", "x", [5000])
    assert not (tmp_path / "o").exists()
