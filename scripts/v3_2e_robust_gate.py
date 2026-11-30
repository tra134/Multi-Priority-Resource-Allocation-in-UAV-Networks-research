"""env-v3.2e robustness check and validation gate (docs/extension_design.md Section 12; spec Section 16).

--mode robust: calibration seeds 1000-1999 only; rho 1.6; eta in --etas (default 0.03 0.05 0.07); the 24 variants
BudgetPaced(m, k) / OpportunisticPaced(m, k) (m in 1.1, 1.5, 2, 3; k in 1, 2, 4) plus MyopicGreedy,
InformedEDFGreedy, GreedyLocalOrOffload, NearestUAVFullPower, LocalComputing; UB-H per episode; active_slot_ratio
(design 12.2). Writes selection.json by the rules of design 12.4.
--mode gate: validation seeds 2000-4999 only; --eta-primary, optional --etas-descriptive, --fixed-best (a variant
name); gate of design 12.5 at the primary eta (paired percentile bootstrap, 10000 resamples, RNG seed 0).
Stop rule (both modes): a policy with more successes than UB-H in an episode stops the run.
Writes a NEW folder --out: per_episode.csv, summary.csv, selection.json or gate.json, manifest.json. No LLM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CONFIG = ROOT / "configs" / "lin2025_v3_1_rho16.yaml"
E_REF_J = 0.195574077146875  # F-17 (results/v3_2e_explore_eta_2026-11-30/selection.json)
MARGINS, PACINGS = [1.1, 1.5, 2.0, 3.0], [1.0, 2.0, 4.0]
OTHERS = ["MyopicGreedy", "InformedEDFGreedy", "GreedyLocalOrOffload", "NearestUAVFullPower", "LocalComputing"]
GATE_SET_OTHERS = ["MyopicGreedy", "InformedEDFGreedy", "GreedyLocalOrOffload", "BudgetPaced(m=2,k=2)"]
GAP_SEL_PP, UB_MIN, ACTIVE_MIN, GAP_GATE_PP = 7.0, 0.60, 0.50, 5.0
N_BOOT, BOOT_SEED = 10_000, 0
KEEP_FREE_MB, PER_WORKER_MB, MAX_WORKERS = 1024, 300, 12


def variant_names() -> list[str]:
    return [f"{cls}(m={m:g},k={k:g})" for cls in ("BudgetPaced", "OpportunisticPaced") for m in MARGINS
            for k in PACINGS]


def make_policy(name: str):
    from uavmec.baselines.policies import POLICIES, BudgetPaced, OpportunisticPaced

    mt = re.fullmatch(r"(BudgetPaced|OpportunisticPaced)\(m=([\d.]+),k=([\d.]+)\)", name)
    if mt:
        cls = BudgetPaced if mt.group(1) == "BudgetPaced" else OpportunisticPaced
        pol = cls(float(mt.group(2)), float(mt.group(3)))
        pol.name = name  # canonical label, also for BudgetPaced(m=2,k=2)
        return pol
    return POLICIES[name]()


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


def run_job(job) -> list[dict]:
    import numpy as np

    from uavmec.config import load_config
    from uavmec.env.lin_env import LinMECEnv
    from uavmec.eval.metrics import summarize_outcomes
    from uavmec.eval.upper_bound import cheapest_success_energy, ubh_episode

    eta, seed, policies, out = job
    budget = eta * E_REF_J
    cfg = load_config(CONFIG, sensor_energy_budget_j=budget)
    env = LinMECEnv(cfg, sic=True, mode="POS")
    rows, slots = [], None
    for name in policies:
        pol = make_policy(name)
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        rec, outs, act_ok, act_n = [], [], 0, 0
        while True:
            rec.append((env.task_sizes.copy(), env.task_deadlines.copy(), env.channel_gain.copy()))
            need = cheapest_success_energy(cfg, env.task_sizes, env.task_deadlines, env.channel_gain)
            mask = ~np.isnan(need)
            act_n += int(mask.sum())
            act_ok += int((env.battery[mask] >= need[mask]).sum())
            obs, _r, _t, trunc, info = env.step(pol.act(env, obs, rng))
            outs.append(info["outcomes"])
            if trunc:
                break
        if slots is None:
            slots = rec
            ub = ubh_episode(cfg, slots, budget_j=budget)
            n_tasks = cfg.n_sensors * cfg.n_slots
            rows.append({"eta": eta, "seed": seed, "policy": "UBH", "n_tasks": n_tasks, "n_success": ub,
                         "success_rate": ub / n_tasks})
        row = summarize_outcomes(outs)
        if row["n_success"] > ub:
            (Path(out) / "stop_rule_violation.json").write_text(json.dumps(
                {"eta": eta, "seed": seed, "policy": name, "n_success": row["n_success"], "ubh": ub}, indent=2))
            raise RuntimeError(f"stop rule: {name} {row['n_success']} > UB-H {ub} (eta {eta}, seed {seed})")
        row.update(eta=eta, seed=seed, policy=name, active_slot_ratio=act_ok / act_n if act_n else float("nan"))
        rows.append(row)
    return rows


def paired_bootstrap(diff):
    import numpy as np

    d = np.asarray(diff, float)
    rng = np.random.default_rng(BOOT_SEED)
    means = d[rng.integers(0, d.size, size=(N_BOOT, d.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def _order_key(name: str):
    mt = re.fullmatch(r"(BudgetPaced|OpportunisticPaced)\(m=([\d.]+),k=([\d.]+)\)", name)
    return (float(mt.group(2)), float(mt.group(3)), mt.group(1) != "BudgetPaced") if mt else (9e9, 9e9, True)


def select(summary) -> dict:
    """Design 12.4."""
    heur = summary[summary["policy"] != "UBH"]
    variants = heur[heur["policy"].isin(variant_names())]
    tot = variants.groupby("policy")["success_rate"].sum()
    top = tot.max()
    fixed = min([p for p in tot.index if abs(tot[p] - top) < 1e-12], key=_order_key)
    per_eta = {}
    for eta, g in summary.groupby("eta"):
        sr = g.set_index("policy")["success_rate"]
        act = g.set_index("policy")["active_slot_ratio"]
        best = sr.drop("UBH").idxmax()
        gap = 100 * (sr["UBH"] - sr[best])
        per_eta[str(eta)] = {"ubh": float(sr["UBH"]), "best_policy": best, "best_sr": float(sr[best]),
                             "gap_pp": float(gap), "fixed_best_sr": float(sr[fixed]),
                             "fixed_best_active_slot_ratio": float(act[fixed]),
                             "admissible": bool(gap >= GAP_SEL_PP and sr["UBH"] >= UB_MIN
                                                and act[fixed] >= ACTIVE_MIN)}
    adm = {e: v for e, v in per_eta.items() if v["admissible"]}
    primary = max(adm, key=lambda e: adm[e]["gap_pp"]) if adm else None
    return {"fixed_best": fixed, "per_eta": per_eta, "primary_eta": primary,
            "descriptive_etas": sorted(e for e in adm if e != primary),
            "rule": "design 12.4: gap >= 7 pp vs per-eta best heuristic, UB-H >= 0.60, fixed best active >= 0.50"}


def gate(per, eta_primary: float, fixed: str) -> dict:
    """Design 12.5."""
    g = per[per["eta"] == eta_primary]
    pool = [fixed, *[p for p in GATE_SET_OTHERS if p != fixed]]
    means = g[g["policy"].isin(pool)].groupby("policy")["success_rate"].mean()
    best = str(means.idxmax())
    ub = g[g["policy"] == "UBH"].set_index("seed")["success_rate"].sort_index()
    bs = g[g["policy"] == best].set_index("seed")["success_rate"].loc[ub.index]
    mean, lo, hi = paired_bootstrap((ub - bs).to_numpy())
    return {"eta": eta_primary, "best_policy": best, "best_sr": float(means.max()), "ubh_sr": float(ub.mean()),
            "gap_pp": 100 * mean, "ci_lo_pp": 100 * lo, "ci_hi_pp": 100 * hi,
            "pass": bool(100 * mean >= GAP_GATE_PP and lo > 0),
            "rule": f"gap >= {GAP_GATE_PP} pp and paired 95% CI lower bound > 0 (design 12.5)"}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["robust", "gate"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds-start", type=int, required=True)
    ap.add_argument("--n-seeds", type=int, default=100)
    ap.add_argument("--etas", nargs="+", type=float, default=[0.03, 0.05, 0.07])
    ap.add_argument("--eta-primary", type=float)
    ap.add_argument("--etas-descriptive", nargs="*", type=float, default=[])
    ap.add_argument("--fixed-best")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args(argv)
    seeds = list(range(a.seeds_start, a.seeds_start + a.n_seeds))
    lo_ok, hi_ok = (1000, 1999) if a.mode == "robust" else (2000, 4999)
    if min(seeds) < lo_ok or max(seeds) > hi_ok:
        print(f"refusing: mode {a.mode} uses seeds {lo_ok}-{hi_ok} only", file=sys.stderr)
        return 2
    if a.mode == "gate" and (a.eta_primary is None or not a.fixed_best):
        print("refusing: gate mode needs --eta-primary and --fixed-best", file=sys.stderr)
        return 2
    out = Path(a.out)
    if out.exists():
        print(f"refusing: {out} exists", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    import pandas as pd

    t0 = time.time()
    if a.mode == "robust":
        etas, policies = a.etas, [*variant_names(), *OTHERS]
    else:
        etas = [a.eta_primary, *a.etas_descriptive]
        policies = list(dict.fromkeys([a.fixed_best, *GATE_SET_OTHERS, "NearestUAVFullPower", "LocalComputing"]))
    jobs = [(eta, sd, policies, str(out)) for eta in etas for sd in seeds]
    workers = a.workers or auto_workers()
    if workers == 1:
        res = [run_job(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
            res = pool.map(run_job, jobs)
    per = pd.DataFrame([r for rows in res for r in rows])
    per.to_csv(out / "per_episode.csv", index=False)
    cols = [c for c in ("success_rate", "active_slot_ratio", "mean_latency_ms", "mean_energy_mw", "fail_energy",
                        "fail_compute", "fail_deadline", "fail_decode", "n_local", "n_offload") if c in per]
    summ = per.groupby(["eta", "policy"], sort=False)[cols].mean().reset_index()
    summ.to_csv(out / "summary.csv", index=False)
    if a.mode == "robust":
        result = select(summ)
        (out / "selection.json").write_text(json.dumps(result, indent=2))
    else:
        result = gate(per, a.eta_primary, a.fixed_best)
        (out / "gate.json").write_text(json.dumps(result, indent=2))
    manifest = {
        "mode": a.mode, "config": str(CONFIG.relative_to(ROOT)),
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--", "src", "scripts", "configs")),
        "seeds": [seeds[0], seeds[-1]], "etas": etas, "e_ref_j": E_REF_J, "policies": policies,
        "workers": workers, "runtime_s": time.time() - t0, "n_boot": N_BOOT, "bootstrap_rng_seed": BOOT_SEED,
        "timestamp": datetime.now(timezone.utc).isoformat(), "llm_client": "none",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
