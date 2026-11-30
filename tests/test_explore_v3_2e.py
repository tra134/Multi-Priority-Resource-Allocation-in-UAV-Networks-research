"""Exploration script for env-v3.2e eta (docs/extension_design.md Section 11.5)."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("explore", ROOT / "scripts" / "explore_v3_2e_eta.py")
ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex)


def test_refuses_non_calibration_seeds(tmp_path):
    assert ex.main(["--out", str(tmp_path / "a"), "--seeds-start", "2000", "--n-seeds", "1"]) == 2
    assert ex.main(["--out", str(tmp_path / "b"), "--seeds-start", "5000", "--n-seeds", "1"]) == 2


def test_refuses_existing_folder(tmp_path):
    assert ex.main(["--out", str(tmp_path), "--n-seeds", "1"]) == 2


def _summary(rows):
    out = []
    for rho, eta, ub, best in rows:
        out.append({"rho": rho, "eta": eta, "policy": "UBH", "success_rate": ub})
        for p in ex.GAP_SET:
            out.append({"rho": rho, "eta": eta, "policy": p, "success_rate": best if p == "BudgetPaced" else 0.0})
    return pd.DataFrame(out)


def test_selection_rule():
    rows = [("1.6", e, 0.8, 0.8 - g) for e, g in zip(ex.ETAS, [0.1, 0.08, 0.07, 0.069, 0.09, 0.1, 0.2, 0.0, 0.0])]
    rows += [("1.2", e, 0.8, 0.7) for e in ex.ETAS[:2]]
    sel = ex.select(_summary(rows))
    assert sel["admissible"]["1.6"] == [0.05, 0.1, 0.15, 0.3, 0.4, 0.6]
    assert sel["chosen_rho"] == "1.6"
    assert sel["chosen_etas"] == [0.05, 0.15, 0.3, 0.6]
    low = [("1.6", e, 0.55, 0.3) for e in ex.ETAS] + [("1.2", e, 0.9, 0.89) for e in ex.ETAS]
    sel = ex.select(_summary(low))
    assert sel["chosen_etas"] == [] and sel["chosen_rho"] is None


def test_tiny_run(tmp_path):
    out = tmp_path / "run"
    assert ex.main(["--out", str(out), "--n-seeds", "1", "--workers", "1"]) == 0
    per = pd.read_csv(out / "per_episode.csv")
    assert set(per["policy"]) == {"UBH", *ex.POLICY_ORDER}
    assert len(per) == len(ex.RHOS) * len(ex.ETAS) * (1 + len(ex.POLICY_ORDER))
    assert (out / "selection.json").exists() and (out / "manifest.json").exists()
