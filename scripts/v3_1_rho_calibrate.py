"""env-v3.1 step 1 (docs/lin2025_spec.md Section 15.5, A-48): closed-form UAV CPU rates, no policy involved.

For calibration seeds (default 1000-1099, N = 8, 10 slots per episode) read the env's own task stream and compute
the per-slot demand  sum_n 1[C_n c_cyc / F_n > D_n] * c_cyc * C_n / D_n  (cycles/s). Dbar = mean over slots,
f_c(rho) = Dbar / (K rho) for rho in {0.8, 1.2, 1.6, 2.0}. Tasks do not depend on actions (LocalComputing actions
are used only to advance the slots). Writes a NEW folder --out (must not exist): f_values.json,
demand_quantiles.json, manifest.json. Seeds >= 5000 are refused. No LLM.

Example (scratch): python scripts/v3_1_rho_calibrate.py --out /tmp/calib_smoke --n-seeds 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TEST_SEED_MIN = 5000
RHO_LEVELS = (0.8, 1.2, 1.6, 2.0)
CONFIG = "configs/lin2025_v3_1.yaml"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="new output folder (must not exist)")
    p.add_argument("--seeds-start", type=int, default=1000)
    p.add_argument("--n-seeds", type=int, default=100)
    return p


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def slot_demand(env) -> float:
    """Demand (cycles/s) of the locally infeasible tasks of the current slot: sum c_cyc C_n / D_n."""
    cfg = env.cfg
    c, d = env.task_sizes, env.task_deadlines
    infeasible = c * cfg.c_cyc / cfg.f_sensor_hz > d
    return float((cfg.c_cyc * c[infeasible] / d[infeasible]).sum())


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    seeds = list(range(args.seeds_start, args.seeds_start + args.n_seeds))
    if args.n_seeds < 1 or any(s >= TEST_SEED_MIN for s in seeds):
        print("refusing: seeds must be calibration/validation seeds (< 5000)", file=sys.stderr)
        return 2
    out = Path(args.out)
    if out.exists():
        print(f"refusing: {out} already exists (use a new folder)", file=sys.stderr)
        return 2

    import numpy as np

    from uavmec.baselines.policies import LocalComputing
    from uavmec.config import load_config
    from uavmec.env.lin_env import LinMECEnv

    t0 = time.time()
    cfg = load_config(ROOT / CONFIG, n_sensors=8, uav_compute_hz=1e18)  # value only needed to construct
    env, pol = LinMECEnv(cfg), LocalComputing()
    demand = []
    for s in seeds:
        obs, _ = env.reset(seed=s)
        for _ in range(cfg.n_slots):
            demand.append(slot_demand(env))
            obs, *_ = env.step(pol.act(env, obs, None))
    dem = np.array(demand)
    dbar = float(dem.mean())
    out.mkdir(parents=True)
    (out / "f_values.json").write_text(json.dumps({
        "Dbar": dbar, "n_uavs": cfg.n_uavs, "c_cyc": cfg.c_cyc, "rho_levels": list(RHO_LEVELS),
        "f_c": {str(r): dbar / (cfg.n_uavs * r) for r in RHO_LEVELS},
        "seeds": [seeds[0], seeds[-1]], "n_slots_total": int(dem.size),
    }, indent=2))
    q = np.quantile(dem, [0.1, 0.5, 0.9])
    (out / "demand_quantiles.json").write_text(json.dumps(
        {"mean": dbar, "p10": float(q[0]), "p50": float(q[1]), "p90": float(q[2])}, indent=2))
    try:
        commit = _git("rev-parse", "HEAD").strip()
        dirty = bool(_git("status", "--porcelain", "--untracked-files=no").strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", True
    (out / "manifest.json").write_text(json.dumps({
        "config": CONFIG, "config_sha256": hashlib.sha256((ROOT / CONFIG).read_bytes()).hexdigest(),
        "git_commit": commit, "git_dirty": dirty, "seeds": [seeds[0], seeds[-1]], "n_seeds": len(seeds),
        "timestamp": datetime.now(timezone.utc).isoformat(), "runtime_s": time.time() - t0,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cli_args": vars(args), "llm_client": "none",
    }, indent=2, default=str))
    print(f"Dbar = {dbar:.6g} cycles/s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
