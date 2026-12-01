"""scripts/e2_tune.py (spec 18.8): seed refusal, selection rule, and a tiny end-to-end pass with mock LLM."""

import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_grids_sizes_and_class_first_absent():
    t = _load("e2t", "e2_tune.py")
    assert len(t.HEUR_GRID) == len(t.PD_GRID) == len(t.RULE_GRID) == 12 and t.EPS_E == 0.50
    for g in (t.HEUR_GRID, t.PD_GRID, t.RULE_GRID):
        assert all("class_first" not in c for c in g)


def test_selection_rule():
    t = _load("e2t", "e2_tune.py")
    df = pd.DataFrame({"ws": [0.6, 0.55, 0.58, 0.58], "miss_E": [0.7, 0.45, 0.5, 0.3]})
    assert t.select(df) == 2  # best WS among miss <= 0.5, first listed on a tie
    df2 = pd.DataFrame({"ws": [0.6, 0.5, 0.55], "miss_E": [0.7, 0.6, 0.6]})
    assert t.select(df2) == 2  # none qualifies: lowest miss, ties -> higher WS


def test_refuses_test_and_ood_seed_ranges(tmp_path):
    t = _load("e2t", "e2_tune.py")
    for start in (5000, 6000, 7000, 1000):
        assert t.main(["heuristic", "--out", str(tmp_path / f"h{start}"), "--seeds-start", str(start),
                       "--n-seeds", "2"]) == 2
    assert t.main(["llm-smoke", "--out", str(tmp_path / "s"), "--seeds-start", "2000", "--n-seeds", "1",
                   "--mock"]) == 2


def test_end_to_end_tiny(tmp_path):
    train = _load("tr", "train.py")
    run = tmp_path / "fl"
    assert train.main(["--algo", "fast_loop", "--seed", "0", "--episodes", "2", "--set", "eval_episodes=1",
                       "--env-config", str(ROOT / "configs" / "lin2025_v3_3.yaml"), "--out", str(run)]) == 0
    t = _load("e2t", "e2_tune.py")
    kw = ["--n-seeds", "2", "--workers", "1"]
    assert t.main(["baseline", "--out", str(tmp_path / "b"), "--runs", str(run), *kw]) == 0
    thr = json.loads((tmp_path / "b" / "thresholds.json").read_text())
    assert set(thr[str(run)]) >= {"tau_u", "tau_m"}
    assert t.main(["rule", "--out", str(tmp_path / "r"), "--runs", str(run), "--thresholds",
                   str(tmp_path / "b" / "thresholds.json"), *kw]) == 0
    g = pd.read_csv(tmp_path / "r" / "grid.csv")
    assert len(g) == 12 and (g.violations == 0).all()
    assert t.main(["llm-smoke", "--out", str(tmp_path / "s"), "--runs", str(run), "--n-seeds", "2", "--mock",
                   "--max-calls", "15"]) == 0
    sm = json.loads((tmp_path / "s" / "smoke.json").read_text())
    man = json.loads((tmp_path / "s" / "manifest.json").read_text())
    assert sm["n_calls"] == 15 and sm["violations"] == 0 and man["llm_client"] == "mock"
