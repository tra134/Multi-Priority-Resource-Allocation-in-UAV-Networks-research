"""scripts/r1_select_rule.py: M4'-Rule selection (spec 20.6 (d), A-78, A-80, A-82). Written before the code.

No real evaluation: the evaluator is replaced by a fake; only seed refusals and file layout are checked, plus the
selection rule on synthetic numbers. Never uses 5000-8099 or 9000-9099 except to test the refusal.
"""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def sr():
    spec = importlib.util.spec_from_file_location("r1_select_rule", ROOT / "scripts" / "r1_select_rule.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _grid(ws, se):
    return pd.DataFrame({"config": range(len(ws)), "ws": ws, "success_E": se})


def test_qualified_picks_highest_emergency_success(sr):
    g = _grid([0.80, 0.795, 0.70, 0.801], [0.50, 0.60, 0.99, 0.55])
    assert sr.select_config(g, ws_ref=0.80) == 1  # config 2 fails the WS floor, 1 has best success among qualified


def test_none_qualified_picks_highest_ws(sr):
    g = _grid([0.70, 0.75, 0.72], [0.9, 0.1, 0.5])
    assert sr.select_config(g, ws_ref=0.80) == 1


def test_tie_goes_to_lowest_config_index(sr):
    g = _grid([0.80, 0.80, 0.80], [0.6, 0.6, 0.6])
    assert sr.select_config(g, ws_ref=0.80) == 0
    g2 = _grid([0.70, 0.75, 0.75], [0.1, 0.1, 0.1])  # none qualified, WS tie
    assert sr.select_config(g2, ws_ref=0.80) == 1


def test_tolerance_edge_is_inclusive(sr):
    g = _grid([0.79, 0.789], [0.1, 0.9])
    assert sr.select_config(g, ws_ref=0.80) == 0  # exactly 1.0 pp below qualifies, 1.1 pp below does not


def test_pooling_means_over_checkpoints(sr):
    rows = [{"config": c, "checkpoint": k, "ws": w, "success_E": s}
            for c, k, w, s in [(0, "seed0", 0.8, 0.2), (0, "seed1", 0.6, 0.4), (1, "seed0", 0.5, 0.9), (1, "seed1", 0.5, 0.9)]]
    m = sr.pool_configs(pd.DataFrame(rows))
    assert list(m.config) == [0, 1] and m.ws[0] == pytest.approx(0.7) and m.success_E[0] == pytest.approx(0.3)


def test_seed_guard(sr):
    sr.check_seeds([2000, 2001])
    for bad in ([1999], [2100], [5000], [9000], [2001, 2000], [2000, 2000], []):
        with pytest.raises(ValueError):
            sr.check_seeds(bad)


RUNS = [f"results/r1_m3_train_2026-12-14/seed{i}" for i in range(3)]


def _doc(sr, path, runs=RUNS):
    """A thresholds.json built with the r1_thresholds writer path (entry_for + m4.make_thresholds_doc) on tiny series."""
    import numpy as np

    from uavmec.control import m4

    spec = importlib.util.spec_from_file_location("r1_thresholds", ROOT / "scripts" / "r1_thresholds.py")
    rt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rt)
    rng = np.random.default_rng(0)
    n = 300
    ser = {"u": rng.random(n), "v": rng.random(n), "k": rng.integers(0, 5, n).astype(float),
           "full": np.arange(n) >= 10, "no_emergency": rng.random(n) < 0.1}
    entries = {r: rt.entry_for(ser, 2, True)[0] for r in runs}
    entries["X1"] = rt.entry_for({**ser, "u": np.full(n, np.nan)}, 2, False)[0]
    path.write_text(json.dumps(m4.make_thresholds_doc(entries, {"runs": list(runs)}), allow_nan=False))
    return path


def test_accepts_thresholds_written_by_r1_thresholds(sr, tmp_path):
    from uavmec.control import m4

    p = _doc(sr, tmp_path / "t.json")
    for r in RUNS:
        assert isinstance(m4.trigger_from_thresholds(p, r), m4.HybridTrigger)
    sr.run_selection(tmp_path / "o", [2000], p, evaluator=_fake, root=tmp_path, check_files=False)


def test_missing_checkpoint_entry_rejected(sr, tmp_path):
    p = _doc(sr, tmp_path / "t.json", runs=RUNS[:2])
    with pytest.raises(ValueError):
        sr.run_selection(tmp_path / "o", [2000], p, evaluator=_fake, root=tmp_path, check_files=False)


def _fake(arm, cfg, ck, seeds, trig):
    # config 4 best success, config 7 qualifies on WS only; arm5 is the reference
    ws = {"arm5": 0.80}.get(arm, 0.805 if cfg == 7 else 0.795)
    se = 0.9 if cfg == 4 else 0.5
    return [{"seed": s, "ws": ws, "success_E": se, "n_triggers": 2, "n_fallbacks": 0, "violations": 0,
             "cap_violations": 0, "reserved_violations": 0, "gamma_violations": 0} for s in seeds]


def _thr(tmp_path):
    return _doc(None, tmp_path / "t.json")


def test_run_writes_outputs_and_selects(sr, tmp_path):
    out = tmp_path / "o"
    man = sr.run_selection(out, [2000, 2001], _thr(tmp_path), evaluator=_fake, root=tmp_path, check_files=False)
    g = pd.read_csv(out / "grid.csv")
    assert len(g) == 3 * (12 + 1) and {"config", "checkpoint", "ws", "success_E", "n_triggers", "violations"} <= set(g.columns)
    sel = json.loads((out / "selection.json").read_text())
    assert sel["selected_config_index"] == 4 and sel["tie_rule"] == "lowest config index"
    assert sel["ws_ref"] == pytest.approx(0.80) and sel["qualified"] == list(range(12))
    assert man["llm_client"] == "none" and man["seeds"] == [2000, 2001]
    m = json.loads((out / "manifest.json").read_text())
    assert {"git_commit", "git_dirty", "timestamp", "thresholds_sha256", "checkpoints_sha256", "config"} <= set(m)


def test_refuses_bad_seeds_and_existing_dir(sr, tmp_path):
    with pytest.raises(ValueError):
        sr.run_selection(tmp_path / "a", [5000], _thr(tmp_path), evaluator=_fake, root=tmp_path, check_files=False)
    d = tmp_path / "b"
    d.mkdir()
    (d / "x").write_text("1")
    with pytest.raises(FileExistsError):
        sr.run_selection(d, [2000], _thr(tmp_path), evaluator=_fake, root=tmp_path, check_files=False)


REAL = ROOT / "results/r1_m3_train_2026-12-14/seed0/final.pt"


@pytest.mark.skipif(not REAL.is_file(), reason="M3' checkpoint absent")
def test_default_evaluator_one_seed_dry_run(sr, tmp_path):
    """Real env and checkpoint, seed 2000 only, arm 5 and arm 6 config 0: runs end to end, counters are sane."""
    from uavmec.control import m4

    p = _doc(sr, tmp_path / "t.json")
    ck = RUNS[0]
    rows5 = sr.default_evaluator("arm5", -1, ck, [2000], None)
    rows6 = sr.default_evaluator("arm6", 0, ck, [2000], m4.trigger_from_thresholds(p, ck))
    assert len(rows5) == len(rows6) == 1 and rows5[0]["seed"] == 2000
    assert rows5[0]["n_triggers"] == 0 and rows5[0]["violations"] == 0 and rows6[0]["violations"] == 0
    assert 0.0 <= rows6[0]["ws"] <= 1.0


def test_pool_skips_nan_episodes_per_episode(sr):
    nan = float("nan")
    rows = [{"config": 0, "checkpoint": "a", "seed": i, "ws": 0.8, "success_E": 0.2} for i in (0, 1)]
    rows += [{"config": 0, "checkpoint": "b", "seed": 0, "ws": 0.8, "success_E": nan},
             {"config": 0, "checkpoint": "b", "seed": 1, "ws": 0.8, "success_E": 0.5}]
    m = sr.pool_configs(pd.DataFrame(rows))
    assert m.success_E[0] == pytest.approx(0.3)  # per-episode mean (0.2, 0.2, 0.5), not mean of checkpoint means (0.35)


def _fake_nan(arm, cfg, ck, seeds, trig):
    rows = _fake(arm, cfg, ck, seeds, trig)
    rows[0]["success_E"] = float("nan")
    return rows


def test_run_nan_episodes_and_extra_outputs(sr, tmp_path):
    out = tmp_path / "o"
    sr.run_selection(out, [2000, 2001], _thr(tmp_path), evaluator=_fake_nan, root=tmp_path, check_files=False)
    pe = pd.read_csv(out / "per_episode.csv")
    assert len(pe) == 3 * 13 * 2 and {"arm", "config", "checkpoint", "seed", "ws", "success_E", "violations"} <= set(pe.columns)
    g = pd.read_csv(out / "grid.csv")
    assert g.success_E.notna().all() and g[(g.arm == "arm6") & (g.config == 4)].success_E.iloc[0] == pytest.approx(0.9)
    sel = json.loads((out / "selection.json").read_text())
    assert sel["selected_config_index"] == 4 and sel["g_e4_safe"] is True
    m = json.loads((out / "manifest.json").read_text())
    assert {"script_sha256", "git_status_porcelain", "versions", "rule_grid"} <= set(m)
    assert set(m["script_sha256"]) == {"r1_select_rule.py", "residual_m2.py"}
    assert {"python", "torch", "numpy"} <= set(m["versions"]) and len(m["rule_grid"]) == 12


def _fake_viol(arm, cfg, ck, seeds, trig):
    rows = _fake(arm, cfg, ck, seeds, trig)
    if arm == "arm6" and cfg == 3 and ck.endswith("seed1"):
        rows[0]["reserved_violations"] = 1
    return rows


def test_g_e4_safe_false_but_selection_unchanged(sr, tmp_path):
    out = tmp_path / "o"
    sr.run_selection(out, [2000], _thr(tmp_path), evaluator=_fake_viol, root=tmp_path, check_files=False)
    sel = json.loads((out / "selection.json").read_text())
    assert sel["g_e4_safe"] is False and sel["selected_config_index"] == 4
