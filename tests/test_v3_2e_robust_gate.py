"""scripts/v3_2e_robust_gate.py (docs/extension_design.md Section 12)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("rg", ROOT / "scripts" / "v3_2e_robust_gate.py")
rg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rg)


def test_refusals(tmp_path):
    assert rg.main(["--mode", "robust", "--out", str(tmp_path / "a"), "--seeds-start", "2000", "--n-seeds", "1"]) == 2
    assert rg.main(["--mode", "gate", "--out", str(tmp_path / "b"), "--seeds-start", "1000", "--n-seeds", "1",
                    "--eta-primary", "0.05", "--fixed-best", "MyopicGreedy"]) == 2
    assert rg.main(["--mode", "gate", "--out", str(tmp_path / "c"), "--seeds-start", "5000", "--n-seeds", "1",
                    "--eta-primary", "0.05", "--fixed-best", "MyopicGreedy"]) == 2
    assert rg.main(["--mode", "gate", "--out", str(tmp_path / "d"), "--seeds-start", "2000", "--n-seeds", "1"]) == 2
    assert rg.main(["--mode", "robust", "--out", str(tmp_path), "--seeds-start", "1000", "--n-seeds", "1"]) == 2


def test_variants_and_policy_names():
    v = rg.variant_names()
    assert len(v) == 24 and len(set(v)) == 24
    for name in [*v, *rg.OTHERS]:
        assert rg.make_policy(name).name == name


def _summ(rows):
    return pd.DataFrame([{"eta": e, "policy": p, "success_rate": s, "active_slot_ratio": a} for e, p, s, a in rows])


def test_select_rules():
    v = rg.variant_names()
    rows = []
    for eta, ub, act in [(0.03, 0.70, 0.4), (0.05, 0.70, 0.9), (0.07, 0.70, 0.9)]:
        rows.append((eta, "UBH", ub, np.nan))
        for p in v:
            rows.append((eta, p, 0.50, act))
        rows.append((eta, v[5], 0.55, act))  # the fixed best
        rows.append((eta, "MyopicGreedy", 0.60 if eta == 0.07 else 0.1, act))
    df = _summ(rows).drop_duplicates(["eta", "policy"], keep="last")
    sel = rg.select(df)
    assert sel["fixed_best"] == v[5]
    assert sel["per_eta"]["0.03"]["admissible"] is False  # active 0.4 < 0.5
    assert sel["per_eta"]["0.05"]["admissible"] is True  # gap 15 pp
    assert sel["per_eta"]["0.07"]["admissible"] is True and abs(sel["per_eta"]["0.07"]["gap_pp"] - 10) < 1e-9
    assert sel["primary_eta"] == "0.05" and sel["descriptive_etas"] == ["0.07"]


def test_gate_rule():
    seeds = range(2000, 2050)
    per = pd.DataFrame(
        [{"eta": 0.05, "seed": s, "policy": "UBH", "success_rate": 0.70} for s in seeds]
        + [{"eta": 0.05, "seed": s, "policy": "BudgetPaced(m=1.5,k=2)", "success_rate": 0.60} for s in seeds]
        + [{"eta": 0.05, "seed": s, "policy": p, "success_rate": 0.5} for s in seeds for p in rg.GATE_SET_OTHERS])
    g = rg.gate(per, 0.05, "BudgetPaced(m=1.5,k=2)")
    assert g["best_policy"] == "BudgetPaced(m=1.5,k=2)" and abs(g["gap_pp"] - 10) < 1e-9 and g["pass"]


def test_tiny_robust_run(tmp_path):
    out = tmp_path / "r"
    assert rg.main(["--mode", "robust", "--out", str(out), "--seeds-start", "1000", "--n-seeds", "1",
                    "--etas", "0.05", "--workers", "1"]) == 0
    per = pd.read_csv(out / "per_episode.csv")
    assert set(per["policy"]) == {"UBH", *rg.variant_names(), *rg.OTHERS}
    assert per.loc[per.policy != "UBH", "active_slot_ratio"].between(0, 1).all()
    assert (out / "selection.json").exists()
