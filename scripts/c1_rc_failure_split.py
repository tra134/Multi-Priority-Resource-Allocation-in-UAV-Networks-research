"""R-C failure split (docs/lin2025_spec.md Section 16.7). Descriptive; validation seeds only.

Re-runs OpportunisticPaced(1.5, 2), BudgetPaced(2, 2), MyopicGreedy and DecOpportunisticPaced(1.5, 2) in regime R-C
for N in --n-list on the task streams of --c1 (results/c1_nsweep_2026-11-30), classifies every failed task
(uavmec.eval.failure_split) and computes r = interference / gap_tasks for the best centralised heuristic.
Stop rule: a policy's success count differing from the --c1 artifact for the same (N, seed) stops the run.
Writes a NEW folder --out: per_episode.csv, summary.csv, manifest.json. No LLM.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_spec = importlib.util.spec_from_file_location("c1_nsweep", ROOT / "scripts" / "c1_nsweep.py")
c1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c1)

POLICIES = [c1.OPP, c1.BP, "MyopicGreedy", c1.DEC_OPP]
CENTRALISED = [c1.OPP, c1.BP, "MyopicGreedy"]
R_THRESHOLD = 0.5


def _init_worker() -> None:
    """Own initializer (P-037: c1_nsweep is loaded by path, so its functions cannot be pickled for spawn)."""
    import os

    os.nice(10)


def run_job(job) -> list[dict]:
    import numpy as np

    from uavmec.env.lin_env import LinMECEnv
    from uavmec.eval.failure_split import CLASSES, classify_failure

    n, seed, expected = job
    cfg = c1.make_config("R-C", n)
    env = LinMECEnv(cfg, sic=True, mode="POS")
    rows = []
    for name in POLICIES:
        pol = c1.make_policy(name)
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        counts = dict.fromkeys(CLASSES, 0)
        n_success = 0
        while True:
            gains = env.channel_gain.copy()
            acts = pol.act(env, obs, rng)
            obs, _r, _t, trunc, info = env.step(acts)
            for i, (o, a) in enumerate(zip(info["outcomes"], acts, strict=True)):
                cls = classify_failure(cfg, o, a, float(gains[i, a.target - 1]) if a.target > 0 else 0.0)
                if cls is None:
                    n_success += 1
                else:
                    counts[cls] += 1
            if trunc:
                break
        if n_success != expected[name]:
            raise RuntimeError(f"stop rule: {name} N={n} seed={seed}: {n_success} successes, C1 artifact has "
                               f"{expected[name]}")
        rows.append({"N": n, "seed": seed, "policy": name, "n_success": n_success, **counts})
    return rows


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def summarise(per, c1_per):
    import pandas as pd

    summ = per.groupby(["N", "policy"], sort=False).mean(numeric_only=True).drop(columns="seed").reset_index()
    rc = c1_per[c1_per["regime"] == "R-C"]
    rows = []
    for n, g in rc.groupby("N"):
        means = g[g["policy"].isin(CENTRALISED)].groupby("policy")["n_success"].mean()
        best = str(means.idxmax())
        gap_tasks = float(g[g["policy"] == "UBH"]["n_success"].mean() - means.max())
        inter = float(summ[(summ["N"] == n) & (summ["policy"] == best)]["interference"].iloc[0])
        r = inter / gap_tasks if gap_tasks > 0 else float("nan")
        rows.append({"N": int(n), "best_centralised": best, "gap_tasks_per_episode": gap_tasks,
                     "interference_per_episode": inter, "r": r,
                     "reading": "mostly interference (bound looseness leading explanation)" if r >= R_THRESHOLD
                     else "mostly not interference"})
    return summ, pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--c1", default=str(ROOT / "results" / "c1_nsweep_2026-11-30"))
    ap.add_argument("--n-list", nargs="+", type=int, default=[8, 16, 24, 32])
    ap.add_argument("--seeds-start", type=int, default=2000)
    ap.add_argument("--n-seeds", type=int, default=100)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args(argv)
    seeds = list(range(a.seeds_start, a.seeds_start + a.n_seeds))
    if min(seeds) < 2000 or max(seeds) >= 5000:
        print("refusing: validation seeds 2000-4999 only", file=sys.stderr)
        return 2
    out = Path(a.out)
    if out.exists():
        print(f"refusing: {out} exists", file=sys.stderr)
        return 2
    import pandas as pd

    c1_per = pd.read_csv(Path(a.c1) / "per_episode.csv")
    out.mkdir(parents=True)
    t0 = time.time()
    rc = c1_per[c1_per["regime"] == "R-C"]
    jobs = []
    for n in a.n_list:
        for sd in seeds:
            g = rc[(rc["N"] == n) & (rc["seed"] == sd)].set_index("policy")["n_success"]
            jobs.append((n, sd, {p: int(g[p]) for p in POLICIES}))
    workers = a.workers or c1.auto_workers()
    if workers == 1:
        res = [run_job(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
            res = pool.map(run_job, jobs)
    per = pd.DataFrame([r for rows in res for r in rows])
    per.to_csv(out / "per_episode.csv", index=False)
    summ, ratio = summarise(per, rc[rc["N"].isin(a.n_list) & rc["seed"].isin(seeds)])
    summ.to_csv(out / "summary.csv", index=False)
    ratio.to_csv(out / "ratio.csv", index=False)
    manifest = {
        "spec": "docs/lin2025_spec.md Section 16.7", "c1_artifact": a.c1,
        "c1_per_episode_sha256": hashlib.sha256((Path(a.c1) / "per_episode.csv").read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--", "src", "scripts", "configs")),
        "seeds": [seeds[0], seeds[-1]], "n_list": a.n_list, "policies": POLICIES, "workers": workers,
        "runtime_s": time.time() - t0, "timestamp": datetime.now(timezone.utc).isoformat(), "llm_client": "none",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(ratio.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
