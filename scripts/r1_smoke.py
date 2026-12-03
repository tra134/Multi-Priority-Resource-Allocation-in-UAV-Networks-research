"""Local smoke run of direction (g) (spec 20.6 (b)); calibration seeds 1000-1099 only, no training result is used.

Checks: (1) the zero-residual ResidualM2 and the fresh M3' learner equal DecOpportunisticPacedPrio(2, 3, 2) action for
action on nominal and the three OOD modes; (2) train.py --resume reproduces an uninterrupted run exactly (actors and
critic); (3) the M4' pipeline with the Rule branch and the LocalLLM branch on a mock client (latency, timeout 2, invalid
answers): G-E4 counters are zero and the always-failing instant mock equals the Rule branch; (4) timing of a short
training run, for the Colab estimate. Writes <out>/smoke.json. Refuses any seed outside 1000-1099.

  python scripts/r1_smoke.py --out results/r1_smoke_2026-12-03
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import yaml

from uavmec.agents import residual_m2 as r
from uavmec.agents.factory import make_learner
from uavmec.baselines.policies import DecOpportunisticPacedPrio
from uavmec.config import load_config
from uavmec.control.m4 import HybridTrigger
from uavmec.env.lin_env import LinMECEnv

CFG = ROOT / "configs" / "lin2025_v3_3.yaml"
TRAIN_CFG = ROOT / "configs" / "train_residual.yaml"
MODES = (None, "emergency_surge", "cpu_drop", "load_concentration")


def guard(seeds):
    if any(not 1000 <= s <= 1099 for s in seeds):
        raise SystemExit("smoke run: calibration seeds 1000-1099 only")


def env_for(mode):
    return LinMECEnv(load_config(CFG, ood_scenario=mode), sic=True, mode="POS")


def identity(n_seeds: int) -> dict:
    seeds = list(range(1000, 1000 + n_seeds))
    guard(seeds)
    tcfg = yaml.safe_load(TRAIN_CFG.read_text())
    m2, res = DecOpportunisticPacedPrio(2.0, 3.0, 2.0), r.ResidualM2(2.0, 3.0, 2.0)
    n_act = mism_res = mism_learner = 0
    for mode in MODES:
        for s in seeds:
            env = env_for(mode)
            lr = make_learner("res_gru", env, tcfg, False, 0)
            obs, info = env.reset(seed=s)
            state, rng = info["state"], np.random.default_rng(0)
            while True:
                want = m2.act(env, obs, rng)
                mism_res += int(res.act(env, obs, rng) != want)
                mism_learner += int(lr.act(obs, state, False) != want)
                n_act += len(want)
                obs, _r, _t, trunc, info = env.step(want)
                state = info["state"]
                if trunc:
                    break
    return {"episodes": len(seeds) * len(MODES), "actions": n_act, "residual_m2_mismatched_slots": mism_res,
            "fresh_learner_mismatched_slots": mism_learner}


def resume_check() -> dict:
    py, base = sys.executable, ["scripts/train.py", "--algo", "res_gru", "--seed", "1", "--env-config", str(CFG),
                                "--train-config", str(TRAIN_CFG), "--set", "eval_every=32", "--set",
                                "eval_episodes=2", "--set", "ckpt_every=32"]
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "a", Path(tmp) / "b"
        t0 = time.time()
        subprocess.run([py, *base, "--episodes", "96", "--out", str(a)], cwd=ROOT, check=True)
        wall = time.time() - t0
        subprocess.run([py, *base, "--episodes", "64", "--out", str(b)], cwd=ROOT, check=True)
        subprocess.run([py, *base, "--episodes", "96", "--out", str(b), "--resume"], cwd=ROOT, check=True)
        la = torch.load(a / "final.pt", weights_only=False)["learner"]
        lb = torch.load(b / "final.pt", weights_only=False)["learner"]
        same = all(torch.equal(la[g][k], lb[g][k]) for g in ("actors", "critic") for k in la[g]) and la["lam"] == lb["lam"]
    return {"resume_equals_uninterrupted": bool(same), "wall_s_96_episodes_incl_startup_and_3_evals": round(wall, 1)}


def m4_pipeline(n_seeds: int) -> dict:
    seeds = list(range(1000, 1000 + n_seeds))
    guard(seeds)
    fb = r.RuleArbiterV2(2.0, 1, 3)
    trig = lambda: HybridTrigger(1e9, 0.02, 3.0, inert=("u",))
    out = {}
    for mode in MODES:
        res = {}
        for name, arb in (("rule", fb), ("llm_mock_0.5s", r.LocalLLMArbiter(r.MockLocalLLMClient(0.5), fb)),
                          ("llm_mock_3s", r.LocalLLMArbiter(r.MockLocalLLMClient(3.0), fb)),
                          ("llm_mock_invalid", r.LocalLLMArbiter(r.MockLocalLLMClient(0.0, invalid_rate=1.0), fb))):
            env = env_for(mode)
            rows, _ = r.run_m4v2_episodes(env, r.M2Acting(env), seeds, trig(), arb, fb)
            res[name] = {"violations": int(sum(x["violations"] for x in rows)),
                         "triggers": int(sum(x["n_triggers"] for x in rows)),
                         "fallbacks": int(sum(x["n_fallbacks"] for x in rows)),
                         "ws": float(np.mean([x["ws"] for x in rows])),
                         "success_E": float(np.mean([x["success_E"] for x in rows]))}
        res["invalid_equals_rule"] = (res["llm_mock_invalid"]["ws"] == res["rule"]["ws"]
                                      and res["llm_mock_invalid"]["success_E"] == res["rule"]["success_E"])
        out[str(mode)] = res
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-seeds", type=int, default=20)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists: use a new folder")
    out.mkdir(parents=True)
    rep = {"identity": identity(args.n_seeds), "resume": resume_check(), "m4_pipeline": m4_pipeline(10)}
    (out / "smoke.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    ok = (rep["identity"]["residual_m2_mismatched_slots"] == 0 and rep["identity"]["fresh_learner_mismatched_slots"] == 0
          and rep["resume"]["resume_equals_uninterrupted"]
          and all(v[k]["violations"] == 0 for v in rep["m4_pipeline"].values() for k in v if k != "invalid_equals_rule")
          and all(v["invalid_equals_rule"] for v in rep["m4_pipeline"].values()))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
