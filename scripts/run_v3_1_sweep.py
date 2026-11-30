"""env-v3.1 step 2 (docs/lin2025_spec.md Sections 15.5 and 15.6): non-learning rho sweep and exit gate.

For every rho level of --f-values (f_values.json from v3_1_rho_calibrate.py) and every validation seed: UB-0 per
slot (exact MILP from the env state before acting) and six policies (LocalComputing, RandomPolicy,
NearestUAVFullPower, GreedyLocalOrOffload, LoadAwareGreedy, InformedEDFGreedy; POS, SIC) on
configs/lin2025_v3_1.yaml with uav_compute_hz = f_c(rho). Task streams are identical across policies (they use
only the env's reset RNG). STOP RULE: if any policy's success count in a slot exceeds UB-0, the run stops and
writes stop_rule_violation.json. Gate (15.6): per level gap = mean SR(UB-0) - mean SR(best policy), paired
percentile bootstrap CI (10000 resamples, RNG seed 0); level passes iff gap >= 5.0 pp and CI lower bound > 0;
overall pass iff >= 2 levels pass. Writes a NEW folder --out: per_episode.csv, summary.csv, gate.json,
rho_realised.csv, manifest.json. Seeds >= 5000 are refused. No LLM. Workers: chosen from MemAvailable so that
>= 1 GB stays free (about 300 MB per worker, cap 12); each worker is niced (10) with 1 BLAS thread.

Example (scratch): python scripts/run_v3_1_sweep.py --out /tmp/sw --f-values <calib>/f_values.json --n-seeds 3
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import json
import multiprocessing as mp
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TEST_SEED_MIN = 5000
CONFIG = "configs/lin2025_v3_1.yaml"
POLICY_ORDER = ["LocalComputing", "RandomPolicy", "NearestUAVFullPower", "GreedyLocalOrOffload",
                "LoadAwareGreedy", "InformedEDFGreedy"]
GAP_PP, N_BOOT, BOOT_SEED = 5.0, 10000, 0
MB_PER_WORKER, KEEP_FREE_MB, MAX_WORKERS = 300, 1024, 12


class StopRuleViolation(RuntimeError):
    """A policy's slot success count exceeded UB-0 (spec 15.7 item 6)."""


def check_stop_rule(out: Path, *, rho, seed, slot, policy, success, ub0) -> None:
    if success > ub0:
        info = {"rho": rho, "seed": seed, "slot": slot, "policy": policy, "success": int(success), "ub0": int(ub0)}
        Path(out, "stop_rule_violation.json").write_text(json.dumps(info, indent=2))
        raise StopRuleViolation(f"stop rule: {info}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="new output folder (must not exist)")
    p.add_argument("--f-values", required=True, help="f_values.json from v3_1_rho_calibrate.py")
    p.add_argument("--seeds-start", type=int, default=2000)
    p.add_argument("--n-seeds", type=int, default=100)
    p.add_argument("--workers", type=int, default=0, help="0 = auto from available memory")
    return p


def auto_workers() -> int:
    """Workers so that at least KEEP_FREE_MB of RAM stays free (MemAvailable from /proc/meminfo)."""
    avail_mb = 0.0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                avail_mb = int(line.split()[1]) / 1024.0
    except OSError:
        pass
    n = int((avail_mb - KEEP_FREE_MB) // MB_PER_WORKER)
    return max(1, min(MAX_WORKERS, n, os.cpu_count() or 1))


def _init_worker() -> None:
    os.nice(10)


def run_job(job) -> dict:
    """One (rho, seed): UB-0 per slot, then the six policies. Returns rows and realised rho per slot."""
    import numpy as np

    from uavmec.baselines.policies import POLICIES
    from uavmec.config import load_config
    from uavmec.env.lin_env import LinMECEnv
    from uavmec.eval.metrics import summarize_outcomes
    from uavmec.eval.upper_bound import ub0_slot

    rho, f_c, seed, out = job
    cfg = load_config(ROOT / CONFIG, uav_compute_hz=f_c)
    env = LinMECEnv(cfg, sic=True, mode="POS")
    rows, ub_list, rho_slots = [], None, []
    for name in POLICY_ORDER:
        pol = POLICIES[name]()
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(seed)  # as runner.run_episode
        slots, busy, ub_here = [], [], []
        while True:
            c, d = env.task_sizes, env.task_deadlines
            if ub_list is None:
                ub_here.append(ub0_slot(env))  # A-46: bound from the state before acting
                bad = c * cfg.c_cyc / cfg.f_sensor_hz > d
                demand = float((cfg.c_cyc * c[bad] / d[bad]).sum())
                rho_slots.append(demand / (cfg.n_uavs * f_c))
            actions = pol.act(env, obs, rng)
            obs, _r, _term, trunc, info = env.step(actions)
            slots.append(info["outcomes"])
            busy.append(env.uav_busy_s.copy())
            ub = (ub_list if ub_list is not None else ub_here)[len(slots) - 1]
            check_stop_rule(out, rho=rho, seed=seed, slot=len(slots) - 1, policy=name,
                            success=sum(o.success for o in info["outcomes"]), ub0=ub)
            if trunc:
                break
        if ub_list is None:
            ub_list = ub_here
        row = summarize_outcomes(slots)
        b = np.array(busy)  # (slots, K)
        row.update(rho=rho, seed=int(seed), policy=name, n_slots=len(slots),
                   cpu_busy_s_per_slot=float(b.sum(axis=1).mean()),
                   **{f"busy_uav{k}_s": float(b[:, k].mean()) for k in range(cfg.n_uavs)})
        rows.append(row)
    n_tasks = cfg.n_sensors * cfg.n_slots
    rows.append({"rho": rho, "seed": int(seed), "policy": "UB0", "n_tasks": n_tasks, "n_success": int(sum(ub_list)),
                 "success_rate": sum(ub_list) / n_tasks, "n_slots": cfg.n_slots})
    return {"rows": rows, "rho_slots": rho_slots, "rho": rho, "seed": int(seed)}


def paired_bootstrap(diff, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    """Mean and 95% percentile bootstrap CI of paired differences, fixed RNG."""
    import numpy as np

    d = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)


def build_gate(per_ep) -> dict:
    levels = {}
    for rho, grp in per_ep.groupby("rho", sort=False):
        means = grp[grp["policy"] != "UB0"].groupby("policy")["success_rate"].mean()
        best = str(means.idxmax())
        ub = grp[grp["policy"] == "UB0"].set_index("seed")["success_rate"].sort_index()
        bs = grp[grp["policy"] == best].set_index("seed")["success_rate"].loc[ub.index]
        mean, lo, hi = paired_bootstrap((ub - bs).to_numpy())
        levels[str(rho)] = {
            "best_policy": best, "best_sr": float(means.max()), "ub0_sr": float(ub.mean()),
            "gap_pp": 100 * mean, "ci_lo": 100 * lo, "ci_hi": 100 * hi,
            "pass": bool(100 * mean >= GAP_PP and lo > 0),
        }
    n_pass = sum(v["pass"] for v in levels.values())
    return {"levels": levels, "n_levels_pass": n_pass, "pass_overall": bool(n_pass >= 2),
            "rule": f"level passes iff gap >= {GAP_PP} pp and CI lower bound > 0; overall iff >= 2 levels pass"}


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    seeds = list(range(args.seeds_start, args.seeds_start + args.n_seeds))
    if args.n_seeds < 1 or any(s >= TEST_SEED_MIN for s in seeds):
        print("refusing: seeds must be validation seeds (< 5000); test seeds are never used here", file=sys.stderr)
        return 2
    out = Path(args.out)
    if out.exists():
        print(f"refusing: {out} already exists (use a new folder)", file=sys.stderr)
        return 2
    fv_path = Path(args.f_values)
    fvals = json.loads(fv_path.read_text())["f_c"]

    import numpy as np
    import pandas as pd

    t0 = time.time()
    workers = args.workers if args.workers > 0 else auto_workers()
    out.mkdir(parents=True)
    jobs = [(rho, float(f), s, str(out)) for rho, f in fvals.items() for s in seeds]
    print(f"{len(jobs)} jobs, {workers} workers", flush=True)
    try:
        if workers == 1:
            results = [run_job(j) for j in jobs]
        else:
            # spawn, not fork: forking after HiGHS (scipy milp) has started its thread pool leaves the children
            # spinning at 100% CPU (seen in the full test suite). Children import this file by name via PYTHONPATH.
            paths = [str(ROOT / "scripts"), str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]
            os.environ["PYTHONPATH"] = os.pathsep.join(p for p in paths if p)
            with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
                results = list(pool.imap(run_job, jobs, chunksize=1))
    except StopRuleViolation as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 3

    per_ep = pd.DataFrame([r for res in results for r in res["rows"]])
    per_ep.to_csv(out / "per_episode.csv", index=False)
    metric_cols = [c for c in per_ep.columns if c not in ("rho", "seed", "policy")]
    per_ep.groupby(["rho", "policy"], sort=False)[metric_cols].mean().reset_index().to_csv(
        out / "summary.csv", index=False)
    (out / "gate.json").write_text(json.dumps(build_gate(per_ep), indent=2))
    real = []
    for rho in fvals:
        v = np.concatenate([r["rho_slots"] for r in results if r["rho"] == rho])
        real.append({"rho": rho, "mean": float(v.mean()), "p10": float(np.quantile(v, 0.1)),
                     "p90": float(np.quantile(v, 0.9)), "n_slots": int(v.size)})
    pd.DataFrame(real).to_csv(out / "rho_realised.csv", index=False)
    try:
        commit = _git("rev-parse", "HEAD").strip()
        dirty = bool(_git("status", "--porcelain", "--untracked-files=no").strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", True
    (out / "manifest.json").write_text(json.dumps({
        "config": CONFIG, "config_sha256": hashlib.sha256((ROOT / CONFIG).read_bytes()).hexdigest(),
        "f_values": str(fv_path), "f_values_sha256": hashlib.sha256(fv_path.read_bytes()).hexdigest(),
        "f_c": fvals, "git_commit": commit, "git_dirty": dirty, "seeds": [seeds[0], seeds[-1]],
        "n_seeds": len(seeds), "policies": POLICY_ORDER + ["UB0"], "mode": "POS", "sic": True, "workers": workers,
        "n_boot": N_BOOT, "bootstrap_rng_seed": BOOT_SEED, "timestamp": datetime.now(timezone.utc).isoformat(),
        "runtime_s": time.time() - t0, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cli_args": vars(args), "llm_client": "none",
    }, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
