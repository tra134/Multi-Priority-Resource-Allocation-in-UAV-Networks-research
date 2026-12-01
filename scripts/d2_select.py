"""D2 selection on validation seeds (spec 17.6). Two modes:

heuristic: evaluate DecOpportunisticPaced(m, k) over the registered grid (or one --m/--k) on validation 2000-2099
  (greedy, env-v3.2e, N = 8, POS, SIC); select the highest mean success, ties to the smaller m then the smaller k.
learner: evaluate trained PD-ES runs (final.pt) greedily on the same seeds; select the highest mean success, ties to
  the smaller eta_lambda then the smaller beta_deplete (read from each run's manifest).
Seeds must lie in validation 2000-4999. Writes a NEW folder --out: grid.csv / runs.csv, selected.json, manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CONFIG = ROOT / "configs" / "lin2025_v3_2e_eta005_rho16.yaml"
M_GRID = [1.1, 1.25, 1.5, 2.0, 3.0]
K_GRID = [1.0, 1.5, 2.0, 3.0, 4.0]
VAL = (2000, 4999)


def select_heuristic(df) -> tuple[float, float]:
    best = df.success.max()
    top = df[df.success == best].sort_values(["m", "k"])
    return float(top.m.iloc[0]), float(top.k.iloc[0])


def select_learner(df) -> dict:
    best = df.success.max()
    top = df[df.success == best].sort_values(["eta_lambda", "beta_deplete"])
    return top.iloc[0].to_dict()


def _episodes_heuristic(m: float, k: float, seeds) -> list[float]:
    from uavmec.baselines.policies import DecOpportunisticPaced
    from uavmec.config import load_config
    from uavmec.env.lin_env import LinMECEnv
    from uavmec.eval.runner import run_episode

    env = LinMECEnv(load_config(CONFIG), sic=True, mode="POS")
    pol = DecOpportunisticPaced(m, k)
    return [float(run_episode(env, pol, s)["success_rate"]) for s in seeds]


def _episodes_learner(run: Path, seeds) -> list[float]:
    import torch

    from uavmec.agents.factory import make_learner
    from uavmec.config import LinConfig
    from uavmec.env.lin_env import LinMECEnv
    from uavmec.eval.metrics import summarize_outcomes

    man = json.loads((run / "manifest.json").read_text())
    ec = {k: tuple(v) if isinstance(v, list) else v for k, v in man["env_config"].items()}
    ca = man["cli_args"]
    env = LinMECEnv(LinConfig(**ec), sic=bool(ca["sic"]), mode=ca["mode"])
    lrn = make_learner(ca["algo"], env, man["train_config"], ca["mode"] == "FOS", int(ca["seed"]))
    lrn.load_state_dict(torch.load(run / "final.pt", weights_only=False)["learner"])
    out = []
    for s in seeds:
        obs, info = env.reset(seed=s)
        state, slots = info["state"], []
        while True:
            obs, _r, _t, trunc, info = env.step(lrn.act(obs, state, explore=False))
            state = info["state"]
            slots.append(info["outcomes"])
            if trunc:
                break
        out.append(float(summarize_outcomes(slots)["success_rate"]))
    return out


def _git() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
    return {"git_commit": run("rev-parse", "HEAD"),
            "git_dirty_tracked": bool(run("status", "--porcelain", "--untracked-files=no", "--", "src", "scripts",
                                          "configs"))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["heuristic", "learner"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds-start", type=int, default=2000)
    ap.add_argument("--n-seeds", type=int, default=100)
    ap.add_argument("--m", type=float, nargs="*", default=None, help="heuristic: subset of m (default: grid)")
    ap.add_argument("--k", type=float, nargs="*", default=None, help="heuristic: subset of k (default: grid)")
    ap.add_argument("--runs", nargs="*", default=[], help="learner: run folders with final.pt")
    a = ap.parse_args(argv)
    seeds = list(range(a.seeds_start, a.seeds_start + a.n_seeds))
    if a.n_seeds < 1 or seeds[0] < VAL[0] or seeds[-1] > VAL[1]:
        print(f"refusing: validation seeds {VAL} only (spec 17.6)", file=sys.stderr)
        return 2
    out = Path(a.out)
    if out.exists():
        print(f"refusing: {out} exists", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    import pandas as pd

    if a.mode == "heuristic":
        rows = []
        for m in (a.m or M_GRID):
            for k in (a.k or K_GRID):
                eps = _episodes_heuristic(m, k, seeds)
                rows.append({"m": m, "k": k, "success": sum(eps) / len(eps)})
        df = pd.DataFrame(rows)
        df.to_csv(out / "grid.csv", index=False)
        m_s, k_s = select_heuristic(df)
        sel = {"m": m_s, "k": k_s, "success": float(df.success.max()),
               "rule": "highest mean success; ties to smaller m then smaller k (spec 17.6 (b))"}
    else:
        rows = []
        for r in a.runs:
            run = Path(r)
            man = json.loads((run / "manifest.json").read_text())
            sec = man["train_config"]["pdes"]
            eps = _episodes_learner(run, seeds)
            rows.append({"run": str(run), "eta_lambda": float(sec["eta_lambda"]),
                         "beta_deplete": float(sec["beta_deplete"]), "success": sum(eps) / len(eps),
                         "final_sha256": hashlib.sha256((run / "final.pt").read_bytes()).hexdigest()})
        df = pd.DataFrame(rows)
        df.to_csv(out / "runs.csv", index=False)
        sel = {**select_learner(df), "rule": "highest mean success; ties to smaller eta_lambda then smaller "
                                             "beta_deplete (spec 17.6 (a))"}
    (out / "selected.json").write_text(json.dumps(sel, indent=2, default=float))
    (out / "manifest.json").write_text(json.dumps({
        "mode": a.mode, "seeds": [seeds[0], seeds[-1]], "config": str(CONFIG.relative_to(ROOT)),
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(), **_git(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "timestamp": datetime.now(timezone.utc).isoformat(), "llm_client": "none"}, indent=2))
    print(json.dumps(sel, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
