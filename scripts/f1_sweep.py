"""Direction (f), stage F1: non-learning sensitivity sweep (docs/lin2025_spec.md Section 19.2, finding F-27).

env-v3.3 (configs/lin2025_v3_3.yaml) with per-cell overrides only: n_sensors = N, uav_compute_hz = F_C8 * N / 8,
sensor_energy_budget_j = eta * E_REF. Grid N in {8, 16, 24} x eta in {0.03, 0.05, 0.07}, nominal mode only.
Policies (constants frozen from e3-frozen, no tuning): UB-H-prio; centralised OpportunisticPaced(1.5, 2),
OpportunisticPacedPrio(1.5, 2, 2, edf); decentralised DecOpportunisticPaced(2, 2), DecOpportunisticPacedPrio(2, 3, 2);
control LocalComputing. All policies run on the same recorded task stream; UB-H-prio is computed once from it.
Seeds: --seed-set cal (1000-1099) or val (2000-2099); 5000-8099 are refused (spec 19.1).
Gaps per cell (in pp of WS): optimisation = UB-H-prio - best centralised; information = best centralised - best
decentralised (bests by mean WS, LocalComputing never a best); paired percentile bootstrap 95% CI, 10000 resamples,
RNG seed 0; room flag iff optimisation gap >= 5.0 pp and CI low > 0.
Stop rule: any policy WS-weighted successes above UB-H-prio in an episode: write what exists, exit 3.
MILP: time limit 120 s; if not optimal the helper returns the dual bound, which this script floors (class weights are
integers, so the weighted optimum is an integer) and flags in solver_flags.csv.
Writes a NEW folder --out: per_episode.csv, summary.csv, gaps.csv, solver_flags.csv, manifest.json. No LLM.

Example (scratch): python scripts/f1_sweep.py --out /tmp/f1 --seed-set cal --n-seeds 2 --cells 8:0.05 --workers 1
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CONFIG = ROOT / "configs" / "lin2025_v3_3.yaml"
SEED_SETS = {"cal": 1000, "val": 2000}
MAX_SEEDS = 100
CLOSED = (5000, 8099)  # spec 19.1: closed (5000-7099) and fresh test (8000-8099, final-test flag only; none here)
F_C8 = 3037877644.5754967  # A-48 at N = 8 (spec 16.1)
E_REF_J = 0.195574077146875  # F-17
N_LIST, ETA_LIST = (8, 16, 24), (0.03, 0.05, 0.07)
GAP_PP, N_BOOT, BOOT_SEED, TIME_LIMIT_S = 5.0, 10_000, 0, 120.0
UB = "UB-H-prio"
OPP, OPP_PRIO = "OpportunisticPaced(m=1.5,k=2)", "OpportunisticPacedPrio(m=1.5,k=2,s=2,edf)"
DEC, DEC_PRIO = "DecOpportunisticPaced(m=2,k=2)", "DecOpportunisticPacedPrio(m=2,k=3,s=2)"
CENTRALISED, DECENTRALISED, CONTROL = [OPP, OPP_PRIO], [DEC, DEC_PRIO], ["LocalComputing"]
POLICY_NAMES = (*CENTRALISED, *DECENTRALISED, *CONTROL)
PER_COLS = ["N", "eta", "seed", "policy", "ws", "success_E", "success_I", "success_N", "n_E", "n_I", "n_N", "energy_j",
            "ub_optimal", "bound_time_s", "job_runtime_s"]


def make_policies():
    from uavmec.baselines import policies as P

    pols = [P.OpportunisticPaced(1.5, 2.0), P.OpportunisticPacedPrio(1.5, 2.0, 2.0, "edf"),
            P.DecOpportunisticPaced(2.0, 2.0), P.DecOpportunisticPacedPrio(2.0, 3.0, 2.0), P.LocalComputing()]
    assert tuple(p.name for p in pols) == POLICY_NAMES, [p.name for p in pols]
    return pols


def cell_overrides(n: int, eta: float) -> dict:
    return {"n_sensors": int(n), "uav_compute_hz": F_C8 * n / 8.0, "sensor_energy_budget_j": eta * E_REF_J}


def make_config(n: int, eta: float):
    from uavmec.config import load_config

    return load_config(CONFIG, **cell_overrides(n, eta))


def check_seeds(seeds) -> str | None:
    """None if allowed, else the refusal reason (spec 19.1)."""
    if not seeds:
        return "no seeds"
    bad = [s for s in seeds if CLOSED[0] <= s <= CLOSED[1]]
    if bad:
        return f"seeds {bad[:3]}... are in the closed/fresh-test range 5000-8099 (spec 19.1)"
    if not (all(1000 <= s <= 1099 for s in seeds) or all(2000 <= s <= 2099 for s in seeds)):
        return "only calibration 1000-1099 or validation 2000-2099 seeds are allowed here"
    return None


def parse_cells(items):
    cells = []
    for it in items:
        n, eta = it.split(":")
        cells.append((int(n), float(eta)))
    for n, eta in cells:
        if n not in N_LIST or eta not in ETA_LIST:
            raise ValueError(f"cell {n}:{eta} is not in the grid {N_LIST} x {ETA_LIST}")
    return cells


def _episode(env, pol, seed):
    """One episode; returns the task stream recorded before acting (as e1_gate) and per-slot outcomes."""
    import numpy as np

    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    slots, outs = [], []
    while True:
        slots.append((env.task_sizes.copy(), env.task_deadlines.copy(), env.channel_gain.copy(),
                      env.task_classes.copy(), np.asarray(env.uav_compute_hz_now, float).copy()))
        obs, _r, _t, trunc, info = env.step(pol.act(env, obs, rng))
        outs.append(info["outcomes"])
        if trunc:
            return slots, outs


def _digest(slots) -> str:
    import numpy as np

    h = hashlib.sha256()
    for s in slots:
        for a in s:
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def run_job(job) -> dict:
    """One (N, eta, seed): every policy on the same task stream plus UB-H-prio."""
    import numpy as np

    from uavmec.env.lin_env import LinMECEnv
    from uavmec.eval.metrics import summarize_prio
    from uavmec.eval.upper_bound import ubh_prio_episode_flag

    n, eta, seed, time_limit = job
    t_job = time.time()
    cfg = make_config(n, eta)
    env = LinMECEnv(cfg, sic=True, mode="POS")
    w = np.asarray(cfg.class_weights, float)
    rows, ref = [], None
    for pol in make_policies():
        slots, outs = _episode(env, pol, seed)
        dg = _digest(slots)
        if ref is None:
            ref = (slots, dg)
        elif dg != ref[1]:
            raise RuntimeError(f"task stream differs between policies (N={n}, eta={eta}, seed={seed})")
        s = summarize_prio(outs, w)
        flat = [o for slot in outs for o in slot]
        rows.append({"N": n, "eta": eta, "seed": int(seed), "policy": pol.name, "ws": s["weighted_success"],
                     "success_E": s["success_E"], "success_I": s["success_I"], "success_N": s["success_N"],
                     "n_E": s["n_E"], "n_I": s["n_I"], "n_N": s["n_N"],
                     "energy_j": float(sum(o.energy_j for o in flat)), "ub_optimal": ""})
    slots = ref[0]
    total_w = float(sum(w[s[3]].sum() for s in slots))
    t0 = time.time()
    ub, opt = ubh_prio_episode_flag(cfg, slots, budget_j=cfg.sensor_energy_budget_j, time_limit=time_limit)
    t_ub = time.time() - t0
    flags = []
    if not opt:
        ub = float(math.floor(ub + 1e-9))  # integer class weights: floor of the dual bound (spec 16.2)
        flags.append({"N": n, "eta": eta, "seed": int(seed), "bound": UB, "value": ub, "time_s": t_ub})
    rows.append({"N": n, "eta": eta, "seed": int(seed), "policy": UB, "ws": ub / total_w, "ub_optimal": bool(opt),
                 "bound_time_s": t_ub, "job_runtime_s": time.time() - t_job})
    return {"rows": rows, "flags": flags}


def paired_bootstrap(diff, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    import numpy as np

    d = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)


def compute_gaps(per):
    import pandas as pd

    out = []
    for (n, eta), grp in per.groupby(["N", "eta"], sort=False):
        ws = grp.pivot(index="seed", columns="policy", values="ws").sort_index()
        means = ws.mean()
        b_cen = str(means[CENTRALISED].idxmax())
        b_dec = str(means[DECENTRALISED].idxmax())
        o_m, o_lo, o_hi = paired_bootstrap((ws[UB] - ws[b_cen]).to_numpy())
        i_m, i_lo, i_hi = paired_bootstrap((ws[b_cen] - ws[b_dec]).to_numpy())
        out.append({
            "N": int(n), "eta": float(eta), "n_episodes": len(ws), "ub_ws": float(means[UB]),
            "best_centralised": b_cen, "best_centralised_ws": float(means[b_cen]),
            "best_decentralised": b_dec, "best_decentralised_ws": float(means[b_dec]),
            "opt_gap_pp": 100 * o_m, "opt_ci_lo_pp": 100 * o_lo, "opt_ci_hi_pp": 100 * o_hi,
            "info_gap_pp": 100 * i_m, "info_ci_lo_pp": 100 * i_lo, "info_ci_hi_pp": 100 * i_hi,
            "room_for_learning": bool(100 * o_m >= GAP_PP and o_lo > 0),
        })
    return pd.DataFrame(out)


def stop_rule(per):
    """Rows where a policy is above UB-H-prio in the same episode (weighted successes; WS share total is common)."""
    ub = per[per.policy == UB].set_index(["N", "eta", "seed"]).ws
    pol = per[per.policy != UB]
    ref = ub.reindex(pd_index(pol)).to_numpy()
    return pol[(pol.ws.to_numpy() - ref) > 1e-9]


def pd_index(df):
    import pandas as pd

    return pd.MultiIndex.from_frame(df[["N", "eta", "seed"]])


def _init_worker() -> None:
    os.nice(10)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="new output folder (must not exist)")
    p.add_argument("--seed-set", choices=sorted(SEED_SETS), required=True)
    p.add_argument("--n-seeds", type=int, default=MAX_SEEDS)
    p.add_argument("--cells", nargs="*", default=None, help="subset as N:eta, e.g. 8:0.05 (default: all 9)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--time-limit", type=float, default=TIME_LIMIT_S)
    return p


def main(argv=None) -> int:
    import pandas as pd

    a = build_parser().parse_args(argv)
    start = SEED_SETS[a.seed_set]
    seeds = list(range(start, start + a.n_seeds)) if 1 <= a.n_seeds <= MAX_SEEDS else []
    why = check_seeds(seeds)
    if why:
        print(f"refusing: {why}", file=sys.stderr)
        return 2
    try:
        cells = parse_cells(a.cells) if a.cells else [(n, e) for n in N_LIST for e in ETA_LIST]
    except ValueError as e:
        print(f"refusing: {e}", file=sys.stderr)
        return 2
    cells = list(dict.fromkeys(cells))  # R3: drop duplicate cells, keep order
    out = Path(a.out)
    if out.exists():
        print(f"refusing: {out} already exists (use a new folder)", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    t0 = datetime.now(timezone.utc)
    # heaviest first (bigger N = bigger MILP)
    jobs = [(n, e, s, a.time_limit) for n, e in sorted(cells, key=lambda c: (-c[0], c[1])) for s in seeds]
    print(f"{len(jobs)} jobs, {a.workers} workers", flush=True)
    t_start = time.time()
    flags, rows_all, viol = [], [], pd.DataFrame()
    with open(out / "per_episode.csv", "w", newline="") as fh:  # R2: rows are appended as each job returns
        fh.write(",".join(PER_COLS) + "\n")
        pool = None
        if a.workers > 1:
            paths = [str(ROOT / "scripts"), str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]
            os.environ["PYTHONPATH"] = os.pathsep.join(p for p in paths if p)
            pool = mp.get_context("spawn").Pool(a.workers, initializer=_init_worker)
            stream = pool.imap(run_job, jobs, chunksize=1)
        else:
            stream = (run_job(j) for j in jobs)
        try:
            for res in stream:
                job_df = pd.DataFrame(res["rows"], columns=PER_COLS)
                job_df.to_csv(fh, header=False, index=False)
                fh.flush()
                rows_all.extend(res["rows"])
                flags.extend(res["flags"])
                v = stop_rule(job_df)
                if len(v):  # stop rule applied as each job returns
                    viol = v
                    break
        finally:
            if pool is not None:
                pool.terminate()
                pool.join()
    per = pd.DataFrame(rows_all, columns=PER_COLS)
    cols = [c for c in per.columns if c not in ("N", "eta", "seed", "policy", "ub_optimal")]
    per.groupby(["N", "eta", "policy"], sort=False)[cols].mean().reset_index().to_csv(out / "summary.csv", index=False)
    gaps = compute_gaps(per)
    gaps.to_csv(out / "gaps.csv", index=False)
    pd.DataFrame(flags, columns=["N", "eta", "seed", "bound", "value", "time_s"]).to_csv(
        out / "solver_flags.csv", index=False)
    if len(viol):
        viol.to_csv(out / "stop_rule_violation.csv", index=False)
    (out / "manifest.json").write_text(json.dumps({
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty_tracked": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "config": str(CONFIG.relative_to(ROOT)), "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "grid": [{"N": n, "eta": e, **cell_overrides(n, e)} for n, e in cells],
        "seed_set": a.seed_set, "seeds": [seeds[0], seeds[-1]], "n_seeds": len(seeds), "workers": a.workers,
        "policies": {"bound": UB, "centralised": CENTRALISED, "decentralised": DECENTRALISED, "control": CONTROL},
        "time_limit_s": a.time_limit, "n_boot": N_BOOT, "bootstrap_rng_seed": BOOT_SEED, "gap_pp": GAP_PP,
        "stop_rule_triggered": bool(len(viol)), "mode": "nominal", "llm_client": "none",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "cli_args": vars(a),
        "start_utc": t0.isoformat(), "end_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_s": time.time() - t_start,
    }, indent=2, default=str))
    print(gaps.to_string())
    if len(viol):
        print(f"STOP: {len(viol)} policy-episode rows above UB-H-prio (stop_rule_violation.csv)", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
