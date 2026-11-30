"""Direction (c), step C1: N-sweep audit of the non-learning heuristics against the bounds
(docs/lin2025_spec.md Sections 16.1-16.4).

Regimes (K = 2, M = 4, POS, SIC, A-44 link budget in all):
  R-A  lin-env-v1.2 (configs/lin2025_v1_2.yaml), bound UB-0 per slot with f_c = inf (no UAV compute time in v1.x);
  R-B  env-v3.1 at rho = 1.6 (configs/lin2025_v3_1_rho16.yaml), uav_compute_hz = f_c(N) = F_C8 * N / 8, bound UB-0 per slot;
  R-C  env-v3.2e eta = 0.05 (R-B plus sensor_energy_budget_j = 0.05 E_ref), bound UB-H per episode.
For every (regime, N, validation seed) job the per-slot state (tasks, deadlines, gains) is recorded before acting, the
bound is computed from it once, and all policies of spec 16.3 plus LocalComputing run on the same task stream.
Solver limit 120 s per MILP (--time-limit); a non-optimal MILP returns floor(dual bound) and is written to
solver_flags.csv. STOP RULE: a policy above the bound (per slot for UB-0, per episode for UB-H) writes
stop_rule_violation.json and the run stops with exit code 3.
Gaps per (regime, N) (spec 16.4), paired percentile bootstrap 95% CI (10000 resamples, RNG seed 0):
optimisation gap = bound - best centralised; information gap = best centralised - best decentralised (bests by mean
success; LocalComputing is a control and is never a "best"); room_for_learning iff optimisation gap >= 5 pp and its
CI lower bound > 0; the decode-failure share of the best centralised heuristic is reported next to it.
Validation seeds only: seeds < 2000 or >= 5000 are refused. Writes a NEW folder --out: per_episode.csv, summary.csv,
gaps.csv, solver_flags.csv, manifest.json. No LLM. Workers from MemAvailable keeping >= 1 GB free (300 MB each,
cap 12), niced, 1 BLAS thread, spawn pool.

Example (scratch): python scripts/c1_nsweep.py --out /tmp/c1 --n-list 8 --n-seeds 2 --workers 1
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import json
import multiprocessing as mp
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

VAL_SEED_MIN, VAL_SEED_MAX = 2000, 5000  # validation seeds are 2000..4999
CONFIGS = {"R-A": "configs/lin2025_v1_2.yaml", "R-B": "configs/lin2025_v3_1_rho16.yaml",
           "R-C": "configs/lin2025_v3_1_rho16.yaml"}
REGIMES = list(CONFIGS)
F_C8 = 3037877644.5754967  # A-48 at N = 8, rho = 1.6 (spec 16.1)
E_REF_J, ETA = 0.195574077146875, 0.05  # F-17 reference energy; eta of spec 16.1
BUDGET_J = ETA * E_REF_J
GAP_PP, N_BOOT, BOOT_SEED = 5.0, 10_000, 0
MB_PER_WORKER, KEEP_FREE_MB, MAX_WORKERS = 300, 1024, 12
OPP, BP = "OpportunisticPaced(m=1.5,k=2)", "BudgetPaced(m=2,k=2)"
DEC_OPP = "DecOpportunisticPaced(m=1.5,k=2)"
_PARAM = re.compile(r"(OpportunisticPaced|BudgetPaced|DecOpportunisticPaced)\(m=([\d.]+),k=([\d.]+)\)")


class StopRuleViolation(RuntimeError):
    """A policy exceeded the bound (spec 16.2)."""


def f_c(n: int) -> float:
    """A-48 scaled with N (spec 16.1): the demand is a sum of i.i.d. per-sensor terms, so rho stays 1.6."""
    return F_C8 * n / 8.0


def policy_sets(regime: str) -> dict[str, list[str]]:
    """Spec 16.3. LocalComputing is the control and is run in every regime."""
    cen = {"R-A": ["GreedyLocalOrOffload", "NearestUAVFullPower"],
           "R-B": ["InformedEDFGreedy", "GreedyLocalOrOffload", "NearestUAVFullPower"],
           "R-C": [OPP, BP, "MyopicGreedy"]}[regime]
    dec = ["DecGreedy", DEC_OPP] if regime == "R-C" else ["DecGreedy"]
    return {"centralised": cen, "decentralised": dec, "control": ["LocalComputing"]}


def make_policy(name: str):
    from uavmec.baselines import policies as P

    mt = _PARAM.fullmatch(name)
    if mt:
        cls = getattr(P, mt.group(1))
        pol = cls(float(mt.group(2)), float(mt.group(3)))
        pol.name = name  # canonical label (also BudgetPaced(m=2,k=2))
        return pol
    return P.POLICIES[name]()


def make_config(regime: str, n: int):
    from uavmec.config import load_config

    if regime == "R-A":
        return load_config(ROOT / CONFIGS[regime], n_sensors=n)
    kw = {"n_sensors": n, "uav_compute_hz": f_c(n)}
    if regime == "R-C":
        kw["sensor_energy_budget_j"] = BUDGET_J
    return load_config(ROOT / CONFIGS[regime], **kw)


def auto_workers() -> int:
    """Workers so that at least KEEP_FREE_MB of RAM stays free (MemAvailable)."""
    avail_mb = 0.0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                avail_mb = int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return max(1, min(MAX_WORKERS, int((avail_mb - KEEP_FREE_MB) // MB_PER_WORKER), os.cpu_count() or 1))


def _init_worker() -> None:
    os.nice(10)


def _violation(out, **info) -> None:
    Path(out, "stop_rule_violation.json").write_text(json.dumps(info, indent=2))
    raise StopRuleViolation(f"stop rule: {info}")


def run_job(job) -> dict:
    """One (regime, N, seed): record the state, bound once, all policies on the same task stream."""
    import numpy as np

    import uavmec.eval.upper_bound as ub_mod
    from uavmec.env.lin_env import LinMECEnv
    from uavmec.eval.metrics import summarize_outcomes

    regime, n, seed, out, time_limit = job
    t_job = time.time()
    cfg = make_config(regime, n)
    env = LinMECEnv(cfg, sic=True, mode="POS")
    ps = policy_sets(regime)
    names = [*ps["centralised"], *ps["decentralised"], *ps["control"]]
    per_slot = regime != "R-C"
    bound_name = "UB0" if per_slot else "UBH"
    rows, flags = [], []
    ub_list, ub_ep, slots_rec, t_bound = None, None, None, 0.0
    for name in names:
        pol = make_policy(name)
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(seed)  # as runner.run_episode
        outs, ub_here, rec = [], [], []
        while True:
            if ub_list is None and ub_ep is None:  # first pass: state before acting
                rec.append((env.task_sizes.copy(), env.task_deadlines.copy(), env.channel_gain.copy()))
                if per_slot:
                    t0 = time.time()
                    v, ok = ub_mod.ub0_slot_flag(env, f_c=float("inf"), time_limit=time_limit)
                    t_bound += time.time() - t0
                    ub_here.append(v)
                    if not ok:
                        flags.append({"regime": regime, "N": n, "seed": int(seed), "slot": len(rec) - 1,
                                      "bound": bound_name, "value": int(v)})
            obs, _r, _t, trunc, info = env.step(pol.act(env, obs, rng))
            outs.append(info["outcomes"])
            if per_slot:
                s = sum(o.success for o in info["outcomes"])
                b = (ub_list if ub_list is not None else ub_here)[len(outs) - 1]
                if s > b:
                    _violation(out, regime=regime, N=n, seed=int(seed), slot=len(outs) - 1, policy=name,
                               success=int(s), bound=int(b))
            if trunc:
                break
        if ub_list is None and ub_ep is None:
            slots_rec = rec
            if per_slot:
                ub_list = ub_here
            else:
                t0 = time.time()
                ub_ep, ok = ub_mod.ubh_episode_flag(cfg, slots_rec, budget_j=BUDGET_J, time_limit=time_limit)
                t_bound = time.time() - t0
                if not ok:
                    flags.append({"regime": regime, "N": n, "seed": int(seed), "slot": -1, "bound": bound_name,
                                  "value": int(ub_ep)})
        row = summarize_outcomes(outs)
        if not per_slot and row["n_success"] > ub_ep:
            _violation(out, regime=regime, N=n, seed=int(seed), slot=None, policy=name,
                       success=int(row["n_success"]), bound=int(ub_ep))
        row.update(regime=regime, N=n, seed=int(seed), policy=name)
        rows.append(row)
    total = int(sum(ub_list)) if per_slot else int(ub_ep)
    nt = cfg.n_sensors * cfg.n_slots
    rows.append({"regime": regime, "N": n, "seed": int(seed), "policy": bound_name, "n_tasks": nt,
                 "n_success": total, "success_rate": total / nt, "bound_time_s": t_bound,
                 "job_runtime_s": time.time() - t_job})
    return {"rows": rows, "flags": flags}


def paired_bootstrap(diff, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    """Mean and 95% percentile bootstrap CI of paired differences, fixed RNG."""
    import numpy as np

    d = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)


def compute_gaps(per_ep):
    """Optimisation and information gap per (regime, N) (spec 16.4). per_ep: the per_episode.csv rows."""
    import pandas as pd

    out = []
    for (regime, n), grp in per_ep.groupby(["regime", "N"], sort=False):
        ps = policy_sets(regime)
        bound = "UBH" if regime == "R-C" else "UB0"
        sr = grp.pivot(index="seed", columns="policy", values="success_rate").sort_index()
        means = sr.mean()
        cen = [p for p in ps["centralised"] if p in sr]
        dec = [p for p in ps["decentralised"] if p in sr]
        b_cen, b_dec = str(means[cen].idxmax()), str(means[dec].idxmax())
        o_m, o_lo, o_hi = paired_bootstrap((sr[bound] - sr[b_cen]).to_numpy())
        i_m, i_lo, i_hi = paired_bootstrap((sr[b_cen] - sr[b_dec]).to_numpy())
        bc = grp[grp["policy"] == b_cen]
        n_fail = float((bc["n_tasks"] - bc["n_success"]).sum())
        out.append({
            "regime": regime, "N": int(n), "bound": bound, "n_episodes": len(sr), "bound_sr": float(means[bound]),
            "best_centralised": b_cen, "best_centralised_sr": float(means[b_cen]),
            "best_decentralised": b_dec, "best_decentralised_sr": float(means[b_dec]),
            "opt_gap_pp": 100 * o_m, "opt_ci_lo_pp": 100 * o_lo, "opt_ci_hi_pp": 100 * o_hi,
            "info_gap_pp": 100 * i_m, "info_ci_lo_pp": 100 * i_lo, "info_ci_hi_pp": 100 * i_hi,
            "room_for_learning": bool(100 * o_m >= GAP_PP and o_lo > 0),
            "decode_fail_share_best_centralised": float(bc["fail_decode"].sum()) / n_fail if n_fail else float("nan"),
        })
    return pd.DataFrame(out)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="new output folder (must not exist)")
    p.add_argument("--regimes", nargs="+", default=REGIMES)
    p.add_argument("--n-list", nargs="+", type=int, default=[8, 16, 24, 32])
    p.add_argument("--seeds-start", type=int, default=2000)
    p.add_argument("--n-seeds", type=int, default=100)
    p.add_argument("--workers", type=int, default=0, help="0 = auto from available memory")
    p.add_argument("--time-limit", type=float, default=120.0, help="seconds per MILP (spec 16.2)")
    return p


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    seeds = list(range(args.seeds_start, args.seeds_start + args.n_seeds))
    if args.n_seeds < 1 or min(seeds) < VAL_SEED_MIN or max(seeds) >= VAL_SEED_MAX:
        print("refusing: validation seeds only (2000-4999); training/calibration/test seeds are never used here",
              file=sys.stderr)
        return 2
    if any(r not in CONFIGS for r in args.regimes) or any(n < 2 for n in args.n_list):
        print(f"refusing: regimes must be in {REGIMES} and N >= 2", file=sys.stderr)
        return 2
    out = Path(args.out)
    if out.exists():
        print(f"refusing: {out} already exists (use a new folder)", file=sys.stderr)
        return 2

    import pandas as pd

    t0 = time.time()
    workers = args.workers if args.workers > 0 else auto_workers()
    out.mkdir(parents=True)
    # heaviest first (UB-H and N grow the MILP), so the pool does not end on one long job
    jobs = [(r, n, s, str(out), args.time_limit) for n in sorted(args.n_list, reverse=True)
            for r in sorted(args.regimes, reverse=True) for s in seeds]
    print(f"{len(jobs)} jobs, {workers} workers", flush=True)
    try:
        if workers == 1:
            results = [run_job(j) for j in jobs]
        else:
            # spawn, not fork: forking after HiGHS started its thread pool leaves children spinning at 100% CPU
            paths = [str(ROOT / "scripts"), str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]
            os.environ["PYTHONPATH"] = os.pathsep.join(p for p in paths if p)
            with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
                results = list(pool.imap(run_job, jobs, chunksize=1))
    except StopRuleViolation as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 3

    per = pd.DataFrame([r for res in results for r in res["rows"]])
    per.to_csv(out / "per_episode.csv", index=False)
    metric_cols = [c for c in per.columns if c not in ("regime", "N", "seed", "policy")]
    per.groupby(["regime", "N", "policy"], sort=False)[metric_cols].mean().reset_index().to_csv(
        out / "summary.csv", index=False)
    compute_gaps(per).to_csv(out / "gaps.csv", index=False)
    flag_cols = ["regime", "N", "seed", "slot", "bound", "value"]
    pd.DataFrame([f for res in results for f in res["flags"]], columns=flag_cols).to_csv(
        out / "solver_flags.csv", index=False)
    used = sorted({CONFIGS[r] for r in args.regimes})
    (out / "manifest.json").write_text(json.dumps({
        "configs": {c: {"sha256": hashlib.sha256((ROOT / c).read_bytes()).hexdigest()} for c in used},
        "regimes": args.regimes, "n_list": args.n_list, "f_c_by_n": {str(n): f_c(n) for n in args.n_list},
        "budget_j": BUDGET_J, "eta": ETA, "e_ref_j": E_REF_J, "time_limit_s": args.time_limit,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--", "src", "scripts", "configs")),
        "seeds": [seeds[0], seeds[-1]], "n_seeds": len(seeds), "policies": {r: policy_sets(r) for r in args.regimes},
        "mode": "POS", "sic": True, "workers": workers, "n_boot": N_BOOT, "bootstrap_rng_seed": BOOT_SEED,
        "timestamp": datetime.now(timezone.utc).isoformat(), "runtime_s": time.time() - t0,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "cli_args": vars(args),
        "llm_client": "none",
    }, indent=2, default=str))
    print(compute_gaps(per).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
