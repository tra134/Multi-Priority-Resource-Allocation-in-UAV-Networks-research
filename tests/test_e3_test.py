"""scripts/e3_test.py (spec 18.9): refusal rules and a smoke pass on calibration seeds with a mock LLM.

Never opens 7000-7099: the refusal test uses --n-seeds 5, which is refused before any git or seed check."""

import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CFG33 = str(ROOT / "configs" / "lin2025_v3_3.yaml")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_final_test_refuses_partial_runs(tmp_path):
    e3 = _load("e3", "e3_test.py")
    (tmp_path / "f.json").write_text("{}")
    assert e3.main(["--frozen", str(tmp_path / "f.json"), "--out", str(tmp_path / "o"), "--final-test",
                    "--n-seeds", "5"]) == 2
    assert not (tmp_path / "o").exists()


def test_smoke_end_to_end(tmp_path):
    train = _load("tr", "train.py")
    runs = {}
    for algo in ("fast_loop", "mappo"):
        out = tmp_path / algo
        assert train.main(["--algo", algo, "--seed", "0", "--episodes", "2", "--set", "eval_episodes=1",
                           "--env-config", CFG33, "--out", str(out)]) == 0
        runs[algo] = [str(out)]
    fr = {"runs": runs, "n_slots": 10,
          "thresholds": {runs["fast_loop"][0]: {"tau_u": 0.0, "tau_m": 1.0}},
          "selected": {"heuristic": {"m": 2.0, "k": 3.0, "s": 2.0}, "pd": {"eta_E": 0.1, "lam0": 0.0},
                       "rule": {"a_I": 1.5, "a_N": 0.25, "r": 0},
                       "llm": {"prompt": "P2", "ttl": 3, "reference": {"a_I": 1.5}}},
          "central": {"m": 1.5, "k": 2.0, "s": 2.0}}
    (tmp_path / "frozen.json").write_text(json.dumps(fr))
    e3 = _load("e3", "e3_test.py")
    out = tmp_path / "e3"
    assert e3.main(["--frozen", str(tmp_path / "frozen.json"), "--out", str(out), "--smoke", "--n-seeds", "2",
                    "--modes", "nominal", "cpu_drop"]) == 0
    per = pd.read_csv(out / "per_episode.csv")
    for v in ("v1_mappo", "v2_fast", "v3_pd", "v4_llm_periodic", "v5_rule", "v6_llm", "v6_s5", "UB-H-prio"):
        assert v in set(per.method), v
    assert set(per[per.method == "v6_s5"]["mode"]) == {"nominal"}
    hyp = json.loads((out / "hypotheses.json").read_text())
    assert hyp["G-E4_met"] and not hyp["any_method_above_ub"] and "H-E1" in hyp and "H-E2" in hyp
    s = pd.read_csv(out / "summary.csv")
    assert {"ws_lo", "ws_hi", "success_E_lo", "window_success_E"} <= set(s.columns)
    assert json.loads((out / "manifest.json").read_text())["llm_client"] == "mock"
