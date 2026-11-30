"""Exploratory eta calibration for env-v3.2e (E-4 energy budget; docs/extension_design.md Section 11.5).

Calibration seeds only (1000-1999; anything else is refused). For each rho in --rhos (configs
lin2025_v3_1_rho<tag>.yaml) and each eta in --etas: budget = eta * E_ref with E_ref = H kappa F^2 c_cyc Cbar,
Cbar = mean task size over the explored episodes. Per episode: UB-H (one MILP per cycle) and the policies
LocalComputing, NearestUAVFullPower, GreedyLocalOrOffload, InformedEDFGreedy, MyopicGreedy, BudgetPaced (POS, SIC).
Stop rule: a policy with more successes than UB-H in an episode stops the run (stop_rule_violation.json).
Selection rule (design 11.5, fixed before the run): eta admissible at a rho iff gap = UB-H - max(MyopicGreedy,
BudgetPaced, InformedEDFGreedy, GreedyLocalOrOffload) >= 7 pp and UB-H >= 0.60; registered set = admissible values
at the rho with more of them (tie: 1.6), at most 4 (min, max, two evenly spaced in between).
Writes a NEW folder --out: per_episode.csv, summary.csv, selection.json, manifest.json. Exploratory; no LLM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SEED_MIN, SEED_MAX = 1000, 1999  # calibration seeds only
ETAS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0]
RHOS = ["1.2", "1.6"]
POLICY_ORDER = ["LocalComputing", "NearestUAVFullPower", "GreedyLocalOrOffload", "InformedEDFGreedy",
                "MyopicGreedy", "BudgetPaced"]
GAP_SET = ["MyopicGreedy", "BudgetPaced", "InformedEDFGreedy", "GreedyLocalOrOffload"]
GAP_PP, UB_MIN, MAX_SET = 7.0, 0.60, 4
KEEP_FREE_MB, PER_WORKER_MB, MAX_WORKERS = 1024, 300, 12


def cfg_path(rho: str) -> Path:
    return ROOT / "configs" / f"lin2025_v3_1_rho{rho.replace('.', '')}.yaml"


def auto_workers() -> int:
    avail = 0
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) // 1024
    return max(1, min(MAX_WORKERS, (avail - KEEP_FREE_MB) // PER_WORKER_MB, (os.cpu_count() or 2) - 2))


def _init_worker() -> None:
    os.nice(10)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"


def record_slots(rho: str, seed: int):
    """Task streams of one episode (independent of actions): list of (sizes, deadlines, gains) per slot."""
    from uavmec.baselines.policies import LocalComputing
    from uavmec.config import load_config
    from uavmec.env.lin_env import LinMECEnv

    env = LinMECEnv(load_config(cfg_path(rho)), sic=True, mode="POS")
    obs, _ = env.reset(seed=seed)
    slots, pol, rng = [], LocalComputing(), None
    while True:
        slots.append((env.task_sizes.copy(), env.task_deadlines.copy(), env.channel_gain.copy()))
        obs, _r, _t, trunc, _i = env.step(pol.act(env, obs, rng))
        if trunc:
            return slots


def run_job(job) -> list[dict]:
    import numpy as np

    from uavmec.baselines.policies import POLICIES
    from uavmec.config import load_config
    from uavmec.env.lin_env import LinMECEnv
    from uavmec.eval.metrics import summarize_outcomes
    from uavmec.eval.upper_bound import ubh_episode

    rho, seed, e_ref, out = job
    base = load_config(cfg_path(rho))
    slots = record_slots(rho, seed)
    n_tasks = base.n_sensors * base.n_slots
    rows = []
    for eta in ETAS:
        budget = eta * e_ref
        cfg = load_config(cfg_path(rho), sensor_energy_budget_j=budget)
        ub = ubh_episode(cfg, slots, budget_j=budget)
        rows.append({"rho": rho, "eta": eta, "seed": seed, "policy": "UBH", "n_tasks": n_tasks, "n_success": ub,
                     "success_rate": ub / n_tasks})
        env = LinMECEnv(cfg, sic=True, mode="POS")
        for name in POLICY_ORDER:
            pol = POLICIES[name]()
            obs, _ = env.reset(seed=seed)
            rng = np.random.default_rng(seed)
            outs = []
            while True:
                obs, _r, _t, trunc, info = env.step(pol.act(env, obs, rng))
                outs.append(info["outcomes"])
                if trunc:
                    break
            row = summarize_outcomes(outs)
            if row["n_success"] > ub:
                (Path(out) / "stop_rule_violation.json").write_text(json.dumps(
                    {"rho": rho, "eta": eta, "seed": seed, "policy": name, "n_success": row["n_success"],
                     "ubh": ub}, indent=2))
                raise RuntimeError(f"stop rule: {name} {row['n_success']} > UB-H {ub} (rho {rho}, eta {eta}, "
                                   f"seed {seed})")
            row.update(rho=rho, eta=eta, seed=seed, policy=name)
            rows.append(row)
    return rows


def select(summary) -> dict:
    per_rho = {}
    for rho, grp in summary.groupby("rho", sort=False):
        adm = []
        for eta, g in grp.groupby("eta"):
            sr = g.set_index("policy")["success_rate"]
            gap = 100 * (sr["UBH"] - max(sr[p] for p in GAP_SET))
            if gap >= GAP_PP and sr["UBH"] >= UB_MIN:
                adm.append(float(eta))
        per_rho[str(rho)] = sorted(adm)
    best_rho = max(per_rho, key=lambda r: (len(per_rho[r]), r == "1.6"))
    adm = per_rho[best_rho]
    if len(adm) > MAX_SET:
        idx = sorted({round(i * (len(adm) - 1) / (MAX_SET - 1)) for i in range(MAX_SET)})
        chosen = [adm[i] for i in idx]
    else:
        chosen = adm
    return {"admissible": per_rho, "chosen_rho": best_rho if chosen else None, "chosen_etas": chosen,
            "rule": f"gap >= {GAP_PP} pp vs max({', '.join(GAP_SET)}) and UB-H >= {UB_MIN}; at most {MAX_SET}"}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds-start", type=int, default=1000)
    ap.add_argument("--n-seeds", type=int, default=100)
    ap.add_argument("--workers", type=int, default=0, help="0 = auto (keeps >= 1 GB RAM free)")
    a = ap.parse_args(argv)
    seeds = list(range(a.seeds_start, a.seeds_start + a.n_seeds))
    if min(seeds) < SEED_MIN or max(seeds) > SEED_MAX:
        print("refusing: exploration uses calibration seeds 1000-1999 only", file=sys.stderr)
        return 2
    out = Path(a.out)
    if out.exists():
        print(f"refusing: {out} exists", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    import numpy as np
    import pandas as pd

    from uavmec.config import load_config

    t0 = time.time()
    base = load_config(cfg_path("1.6"))
    sizes = np.concatenate([np.concatenate([s[0] for s in record_slots("1.6", sd)]) for sd in seeds])
    c_bar = float(sizes.mean())
    e_ref = base.n_slots * base.kappa * base.f_sensor_hz ** 2 * base.c_cyc * c_bar
    jobs = [(rho, sd, e_ref, str(out)) for rho in RHOS for sd in seeds]
    workers = a.workers or auto_workers()
    if workers == 1:
        res = [run_job(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
            res = pool.map(run_job, jobs)
    per = pd.DataFrame([r for rows in res for r in rows])
    per.to_csv(out / "per_episode.csv", index=False)
    cols = [c for c in ("success_rate", "mean_latency_ms", "mean_energy_mw", "fail_energy", "fail_compute",
                        "fail_deadline", "fail_decode", "n_local", "n_offload") if c in per]
    summ = per.groupby(["rho", "eta", "policy"], sort=False)[cols].mean().reset_index()
    summ.to_csv(out / "summary.csv", index=False)
    sel = select(summ)
    sel.update(c_bar_bits=c_bar, e_ref_j=e_ref)
    (out / "selection.json").write_text(json.dumps(sel, indent=2))
    manifest = {
        "label": "exploratory calibration (design 11.5), calibration seeds only",
        "configs": {r: str(cfg_path(r).relative_to(ROOT)) for r in RHOS},
        "config_sha256": {r: hashlib.sha256(cfg_path(r).read_bytes()).hexdigest() for r in RHOS},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain", "--", "src",
                                                                         "scripts", "configs")),
        "seeds": [seeds[0], seeds[-1]], "etas": ETAS, "rhos": RHOS, "policies": POLICY_ORDER,
        "e_ref_j": e_ref, "c_bar_bits": c_bar, "workers": workers, "runtime_s": time.time() - t0,
        "timestamp": datetime.now(timezone.utc).isoformat(), "llm_client": "none",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(sel, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
