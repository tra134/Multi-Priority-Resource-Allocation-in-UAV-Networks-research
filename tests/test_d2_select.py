"""scripts/d2_select.py (spec 17.6): heuristic grid (b) and PD-ES configuration selection (a)."""

import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("d2s", ROOT / "scripts" / "d2_select.py")
d2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d2)


def test_grids_match_registration():
    assert d2.M_GRID == [1.1, 1.25, 1.5, 2.0, 3.0] and d2.K_GRID == [1.0, 1.5, 2.0, 3.0, 4.0]


def test_refuses_non_validation_seeds(tmp_path):
    for start in ("1000", "5000", "6000"):
        assert d2.main(["heuristic", "--out", str(tmp_path / start), "--seeds-start", start, "--n-seeds", "2"]) == 2


def test_heuristic_tie_rule():
    df = pd.DataFrame([{"m": 2.0, "k": 1.0, "success": 0.5}, {"m": 1.5, "k": 3.0, "success": 0.5},
                       {"m": 1.5, "k": 2.0, "success": 0.5}, {"m": 3.0, "k": 1.0, "success": 0.4}])
    assert d2.select_heuristic(df) == (1.5, 2.0)


def test_learner_tie_rule():
    df = pd.DataFrame([{"run": "a", "eta_lambda": 0.03, "beta_deplete": 0.0, "success": 0.6},
                       {"run": "b", "eta_lambda": 0.01, "beta_deplete": 1.0, "success": 0.6},
                       {"run": "c", "eta_lambda": 0.01, "beta_deplete": 0.5, "success": 0.6},
                       {"run": "d", "eta_lambda": 0.003, "beta_deplete": 0.0, "success": 0.59}])
    assert d2.select_learner(df)["run"] == "c"


def test_heuristic_tiny_run(tmp_path):
    out = tmp_path / "h"
    assert d2.main(["heuristic", "--out", str(out), "--seeds-start", "2000", "--n-seeds", "2", "--m", "1.5",
                    "--k", "2"]) == 0
    g = pd.read_csv(out / "grid.csv")
    assert len(g) == 1 and 0.0 <= g.success.iloc[0] <= 1.0
    sel = json.loads((out / "selected.json").read_text())
    assert sel["m"] == 1.5 and sel["k"] == 2.0
    assert (out / "manifest.json").exists()
