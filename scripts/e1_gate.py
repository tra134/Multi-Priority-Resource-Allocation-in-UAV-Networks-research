"""E1 non-learning check of env-v3.3 (docs/lin2025_spec.md 18.4, 18.7; design 14.9).

Calibration seeds 1000-1099 only. Modes: nominal and the OOD scenarios O1-O3 (spec 18.7 amendment: descriptive,
non-learning only). Per (mode, seed): every fixed policy of spec 18.7 and UB-H-prio on the same task stream.
Stop rule: a policy above UB-H-prio in an episode stops the run (exit 3). Gate: nominal gap >= 5 pp, CI low > 0.
Writes a NEW folder --out: per_episode.csv, summary.csv, gate.json, manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CONFIG = ROOT / "configs" / "lin2025_v3_3.yaml"
CAL = (1000, 1099)
MODES = ("nominal", "emergency_surge", "cpu_drop", "load_concentration")
POLICY_NAMES = (
    "LocalComputing", "MyopicGreedy", "InformedEDFGreedy", "OpportunisticPaced(m=1.5,k=2)",
    "DecOpportunisticPaced(m=1.5,k=2)", "DecOpportunisticPaced(m=2,k=2)",
    *[f"DecOpportunisticPacedPrio(m=2,k=2,s={s:g})" for s in (1.5, 2.0, 3.0)],
    *[f"OpportunisticPacedPrio(m=1.5,k=2,s={s:g},{o})" for s in (1.0, 1.5, 2.0, 3.0) for o in ("edf", "class")
      if (s, o) != (1.0, "edf")],
)
CENTRAL = ("MyopicGreedy", "InformedEDFGreedy", "OpportunisticPaced", "OpportunisticPacedPrio")


def _policies():
    from uavmec.baselines import policies as P

    pols = [P.LocalComputing(), P.MyopicGreedy(), P.InformedEDFGreedy(), P.OpportunisticPaced(1.5, 2.0),
            P.DecOpportunisticPaced(1.5, 2.0), P.DecOpportunisticPaced(2.0, 2.0)]
    pols += [P.DecOpportunisticPacedPrio(2.0, 2.0, s) for s in (1.5, 2.0, 3.0)]
    pols += [P.OpportunisticPacedPrio(1.5, 2.0, s, o) for s in (1.0, 1.5, 2.0, 3.0) for o in ("edf", "class")
             if (s, o) != (1.0, "edf")]
    assert tuple(p.name for p in pols) == POLICY_NAMES
    return pols


class _RandomDirected:
    """Stop-rule probe: RandomPolicy through PrioShield with a random alpha and a random valid directive."""

    name = "RandomDirected"

    def __init__(self, cfg):
        from uavmec.baselines.policies import RandomPolicy
        from uavmec.control.arbiter import Directive, PrioShield

        self.base, self.shield, self.D = RandomPolicy(), PrioShield(cfg), Directive

    def act(self, env, obs, rng):
        m = env.cfg.n_subcarriers
        res = frozenset(int(x) for x in rng.choice(m, size=int(rng.integers(0, m)), replace=False))
        d = self.D(tuple(float(x) for x in rng.uniform(0, 2.5, 3)), res, bool(rng.integers(2)), 1, "rule")
        env.set_directive(d)
        return [self.shield.project(env, i, a, float(rng.uniform(0, 2.5)), d)
                for i, a in enumerate(self.base.act(env, obs, rng))]


def _episode(env, pol, seed):
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    win = info.get("ood")
    slots, outs = [], []
    while True:
        slots.append((env.task_sizes.copy(), env.task_deadlines.copy(), env.channel_gain.copy(),
                      env.task_classes.copy(), np.asarray(env.uav_compute_hz_now, float).copy()))
        obs, _r, _t, trunc, info = env.step(pol.act(env, obs, rng))
        outs.append(info["outcomes"])
        if trunc:
            return slots, outs, win


def _digest(slots) -> str:
    h = hashlib.sha256()
    for s in slots:
        for a in s:
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def run_one(job):
    mode, seed = job
    from uavmec.config import load_config
    from uavmec.env.lin_env import LinMECEnv
    from uavmec.eval.metrics import summarize_prio
    from uavmec.eval.upper_bound import ubh_prio_episode_flag

    cfg = load_config(CONFIG, ood_scenario=None if mode == "nominal" else mode)
    env = LinMECEnv(cfg, sic=True, mode="POS")
    w = np.asarray(cfg.class_weights, float)
    rows, ref = [], None
    for pol in [*_policies(), _RandomDirected(cfg)]:
        slots, outs, win = _episode(env, pol, seed)
        dg = _digest(slots)
        if ref is None:
            ref = (slots, dg)
        elif dg != ref[1]:
            raise RuntimeError(f"task stream differs between policies ({mode}, {seed})")
        s = summarize_prio(outs, w)
        row = {"mode": mode, "seed": seed, "policy": pol.name, "ws": s["weighted_success"],
               "success_E": s["success_E"], "success_I": s["success_I"], "success_N": s["success_N"],
               "miss_E": s["miss_E"], "n_E": s["n_E"], "ub_optimal": np.nan}
        if win is not None:
            we = [o for t in range(win["start"], win["start"] + win["length"]) for o in outs[t] if o.task_class == 0]
            row["window_success_E"] = sum(o.success for o in we) / len(we) if we else np.nan
            row["window_n_E"] = len(we)
        rows.append(row)
    slots = ref[0]
    total_w = float(sum(w[s[3]].sum() for s in slots))
    ub, opt = ubh_prio_episode_flag(cfg, slots, budget_j=cfg.sensor_energy_budget_j)
    rows.append({"mode": mode, "seed": seed, "policy": "UB-H-prio", "ws": ub / total_w, "ub_optimal": bool(opt)})
    return rows


def _init_worker():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass


def _git() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
    return {"git_commit": run("rev-parse", "HEAD"),
            "git_dirty_tracked": bool(run("status", "--porcelain", "--untracked-files=no"))}


def analyse(per, modes):
    from uavmec.eval.metrics import bootstrap_ci

    out, stop = {}, False
    for mode in modes:
        d = per[per["mode"] == mode]
        ub = d[d.policy == "UB-H-prio"].set_index("seed").ws
        pol = d[~d.policy.isin(["UB-H-prio"])]
        excess = pol.ws.values - ub.loc[pol.seed].values
        stop = stop or bool((excess > 1e-9).any())
        means = pol[pol.policy != "RandomDirected"].groupby("policy").ws.mean().sort_values(ascending=False)
        best = means.index[0]
        dec = [p for p in means.index if not p.startswith(CENTRAL) and p != "LocalComputing"]
        diff = ub.values - d[d.policy == best].set_index("seed").ws.loc[ub.index].values
        lo, hi = bootstrap_ci(diff, n_boot=10_000, seed=0)
        rec = {"ub_ws": float(ub.mean()), "best_policy": best, "best_ws": float(means.iloc[0]),
               "gap": float(diff.mean()), "ci": [float(lo), float(hi)],
               "best_decentralised": dec[0], "best_decentralised_ws": float(means[dec[0]]),
               "information_gap": float(means.iloc[0] - means[dec[0]]),
               "ub_all_optimal": bool(d[d.policy == "UB-H-prio"].ub_optimal.astype(bool).all())}
        if mode == "nominal":
            cen = next(p for p in means.index if p.startswith(CENTRAL))
            miss = float(pol[pol.policy == cen].miss_E.mean())
            rec.update(best_central=cen, best_central_miss_E=miss)
        out[mode] = rec
    return out, stop


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds-start", type=int, default=1000)
    ap.add_argument("--n-seeds", type=int, default=100)
    ap.add_argument("--modes", nargs="*", default=list(MODES), choices=list(MODES))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    seeds = list(range(a.seeds_start, a.seeds_start + a.n_seeds))
    if a.n_seeds < 1 or seeds[0] < CAL[0] or seeds[-1] > CAL[1]:
        print(f"refusing: calibration seeds {CAL} only (spec 18.4)", file=sys.stderr)
        return 2
    out = Path(a.out)
    if out.exists():
        print(f"refusing: {out} exists", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    import pandas as pd

    t0 = datetime.now(timezone.utc)
    jobs = [(m, s) for m in a.modes for s in seeds]
    if a.workers > 1:
        with mp.get_context("spawn").Pool(a.workers, initializer=_init_worker) as pool:
            res = pool.map(run_one, jobs, chunksize=1)
    else:
        res = [run_one(j) for j in jobs]
    per = pd.DataFrame([r for rows in res for r in rows])
    per.to_csv(out / "per_episode.csv", index=False)
    per[per.policy != "UB-H-prio"].groupby(["mode", "policy"]).mean(numeric_only=True).drop(
        columns=["seed", "ub_optimal"], errors="ignore").to_csv(out / "summary.csv")
    modes, stop = analyse(per, a.modes)
    gate = {"stop_rule_triggered": stop, "modes": modes}
    if "nominal" in modes:
        nom = modes["nominal"]
        gate["eps_E"] = math.ceil(round(nom["best_central_miss_E"] / 0.05, 9)) * 0.05
        gate["pass"] = bool(nom["gap"] >= 0.05 and nom["ci"][0] > 0 and not stop)
    else:
        gate["eps_E"], gate["pass"] = None, None
    gate["rule"] = "pass iff nominal gap >= 5.0 pp and CI lower > 0 (spec 18.4 (d), 18.7); OOD descriptive"
    (out / "gate.json").write_text(json.dumps(gate, indent=2))
    (out / "manifest.json").write_text(json.dumps({
        "seeds": [seeds[0], seeds[-1]], "modes": a.modes, "workers": a.workers,
        "config": str(CONFIG.relative_to(ROOT)), "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        **_git(), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "started": t0.isoformat(), "finished": datetime.now(timezone.utc).isoformat(), "llm_client": "none",
        "policies": list(POLICY_NAMES)}, indent=2))
    print(json.dumps(gate, indent=2))
    return 3 if stop else 0


if __name__ == "__main__":
    sys.exit(main())
