"""scripts/e1_gate.py (spec 18.7): seed policy, outputs, stop rule fields. Smoke size only."""

import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("e1_gate_t", ROOT / "scripts" / "e1_gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_refuses_non_calibration_seeds_and_existing_out(tmp_path):
    g = _load()
    for start in (2000, 5000, 6000, 7000, 990):
        assert g.main(["--out", str(tmp_path / f"o{start}"), "--seeds-start", str(start), "--n-seeds", "2"]) == 2
    (tmp_path / "exists").mkdir()
    assert g.main(["--out", str(tmp_path / "exists"), "--n-seeds", "1"]) == 2


def test_smoke_outputs(tmp_path):
    g = _load()
    out = tmp_path / "gate"
    assert g.main(["--out", str(out), "--n-seeds", "2", "--modes", "nominal", "cpu_drop", "--workers", "1"]) == 0
    per = pd.read_csv(out / "per_episode.csv")
    assert set(per["mode"]) == {"nominal", "cpu_drop"} and set(per["seed"]) == {1000, 1001}
    assert set(g.POLICY_NAMES) | {"RandomDirected", "UB-H-prio"} == set(per["policy"])
    ub = per[per.policy == "UB-H-prio"].set_index(["mode", "seed"]).ws
    for _, r in per[per.policy != "UB-H-prio"].iterrows():
        assert r.ws <= ub[(r["mode"], r.seed)] + 1e-9
    gate = json.loads((out / "gate.json").read_text())
    for k in ("pass", "eps_E", "modes", "stop_rule_triggered"):
        assert k in gate
    assert gate["stop_rule_triggered"] is False
    assert "gap" in gate["modes"]["nominal"] and "ci" in gate["modes"]["nominal"]
    man = json.loads((out / "manifest.json").read_text())
    assert man["seeds"] == [1000, 1001] and man["llm_client"] == "none" and "git_commit" in man
