"""C2 evaluation of the compact DRL runs (docs/lin2025_spec.md Section 16.5).

Reads each <run>/manifest.json and <run>/final.pt written by scripts/train.py, rebuilds env + learner (the env
config comes from the run's manifest `env_config`, so the regime is exactly the one trained on), and evaluates
greedily (explore = False) on seeds SEEDS_START .. +N_EPISODES-1 (default 2000.., validation; F-21 used 5000-5099, now closed). On the SAME seeds (paired) it also evaluates, per regime of the runs:
  * the bound: regime v1_2 (no UAV compute, no energy budget) -> UB-0 per slot with f_c = inf (`ub0_arrays`);
    regime v3_2e (sensor_energy_budget_j set) -> UB-H per episode (`ubh_episode`, budget from the config);
  * centralised heuristics: v1_2 GreedyLocalOrOffload, NearestUAVFullPower; v3_2e OpportunisticPaced(1.5, 2),
    BudgetPaced(2, 2), MyopicGreedy;
  * decentralised heuristics, looked up in POLICIES at run time: DecGreedy (both), DecOpportunisticPaced(1.5, 2)
    (v3_2e only), built as cls(1.5, 2.0) (reading: positional margin, pacing);
  * LocalComputing (control).
Stop rule (spec 16.2): a learned run or heuristic above the bound (per slot for UB-0, per episode for UB-H) writes
stop_rule_violation.json to --out and raises.
Regimes: v3_1 configs (uav_compute_hz without a budget) are not part of C2 and are refused. Only POS + SIC runs
are accepted (C2 trains only those).
Readings: "best decentralised / best centralised" = the policy with the highest mean success on the evaluated seeds
(chosen on those seeds, ties by name; a descriptive comparison, nothing is tuned). A learned method's paired value on
a seed is the mean over its training seeds; differences are learned minus comparator (success fraction); the CI is a
paired percentile bootstrap, 10 000 resamples, RNG seed 0, 95%. The HiGHS solver time limit (spec 16.2) is not used
here (N = 8 solves fast); the bound is the optimum.

Modes:
  eval (default): --runs ... --out NEW_DIR [--seeds-start 5000 --n-episodes 100 --workers 1]
      writes per_episode.csv, summary.csv, comparisons.csv, manifest.json.
  --curves: --out NEW_DIR [--env-config CFG ...] [--seeds-start 2000 --n-episodes 20]
      writes curve_refs.csv (means of the bound and heuristics on validation seeds 2000-2019 per regime, the
      reference lines of the learning curves) and manifest.json.
Seeds (spec 17.1): calibration 1000-1099 or validation 2000-4999; fresh test 6000-6099 only with --final-test;
the F-21 test seeds 5000-5099 are closed. --out must not exist. No LLM, llm_client = none.
--skip-missing-dec (smoke only, refused on test seeds) skips decentralised policies not yet in POLICIES.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

CAL_RANGE, VAL_RANGE, TEST_RANGE = (1000, 1099), (2000, 4999), (6000, 6099)  # spec 17.1
CLOSED_RANGE = (5000, 5099)  # opened once in F-21; closed (spec 17.1)
N_BOOT, BOOT_SEED = 10_000, 0
DEFAULT_CURVE_CONFIGS = ("configs/lin2025_v1_2.yaml", "configs/lin2025_v3_2e_eta005_rho16.yaml")
# (kind, POLICIES name, constructor args). OpportunisticPaced / DecOpportunisticPaced: margin 1.5, pacing 2 (spec 16.3).
SPECS = {
    "v1_2": [("centralised", "GreedyLocalOrOffload", ()), ("centralised", "NearestUAVFullPower", ()),
             ("decentralised", "DecGreedy", ()), ("control", "LocalComputing", ())],
    "v3_2e": [("centralised", "OpportunisticPaced", (1.5, 2.0)), ("centralised", "BudgetPaced", (2.0, 2.0)),
              ("centralised", "MyopicGreedy", ()), ("decentralised", "DecGreedy", ()),
              ("decentralised", "DecOpportunisticPaced", (1.5, 2.0)), ("control", "LocalComputing", ())],
}
BOUND_NAME = {"v1_2": "UB-0", "v3_2e": "UB-H"}
PER_EP_COLS = ["regime", "policy", "kind", "train_seed", "run_dir", "seed", "n_tasks", "n_success", "success_rate",
               "mean_latency_ms", "mean_energy_mw", "n_local", "n_offload", "fail_deadline", "fail_energy",
               "fail_rate", "fail_decode", "fail_compute"]
SUMMARY_COLS = ["regime", "kind", "policy", "train_seed", "n_runs", "n_episodes", "success_mean", "success_std",
                "latency_mean_ms", "latency_std_ms", "energy_mean_mw", "energy_std_mw"]
COMP_COLS = ["regime", "method", "n_train_seeds", "comparator_kind", "comparator", "learned_mean",
             "comparator_mean", "diff_mean", "ci_lo", "ci_hi", "n_pairs", "n_boot"]


# ------------------------------------------------------------------ pure helpers

def check_seeds(start: int, n: int, final: bool = False) -> None:
    """Spec 17.1: calibration 1000-1099 and validation 2000-4999 always; fresh test 6000-6099 only with final=True;
    the F-21 test seeds 5000-5099 are closed; a range must lie wholly in one set."""
    end = start + n - 1

    def inside(r):
        return r[0] <= start and end <= r[1]

    if n < 1:
        raise SystemExit("error: --n-episodes must be >= 1")
    if final:
        if not inside(TEST_RANGE):
            raise SystemExit(f"error: --final-test needs seeds wholly in {TEST_RANGE} (spec 17.1)")
        return
    if not (inside(CAL_RANGE) or inside(VAL_RANGE)):
        raise SystemExit(f"error: seeds {start}..{end} must lie wholly in calibration {CAL_RANGE} or validation "
                         f"{VAL_RANGE}; {CLOSED_RANGE} is closed and {TEST_RANGE} needs --final-test (spec 17.1)")


def regime_of(cfg) -> str:
    if cfg.sensor_energy_budget_j is not None:
        return "v3_2e"
    if cfg.uav_compute_hz is None:
        return "v1_2"
    raise SystemExit("error: env config is neither v1.2 (no uav_compute_hz) nor v3.2e (sensor_energy_budget_j set)")


def paired_bootstrap(diff, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    """Mean and 95% paired percentile bootstrap CI of a vector of paired differences."""
    import numpy as np
    d = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def check_stop_rule(out, *, regime, policy, seed, success, bound, per_slot: bool) -> None:
    """success, bound: per-slot lists (per_slot) or one-element lists (per episode). Above the bound -> json + raise."""
    pairs = list(zip(success, bound, strict=True)) if per_slot else [(sum(success), sum(bound))]
    for i, (s, b) in enumerate(pairs):
        if s > b:
            rec = {"regime": regime, "policy": policy, "seed": int(seed), "slot": i if per_slot else None,
                   "success": int(s), "bound": int(b), "bound_name": BOUND_NAME[regime]}
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out) / "stop_rule_violation.json").write_text(json.dumps(rec, indent=2))
            raise RuntimeError(f"stop rule: {policy} {s} > {BOUND_NAME[regime]} {b} (regime {regime}, seed {seed})")


def _nanmean(vals):
    v = [x for x in vals if not (x is None or (isinstance(x, float) and math.isnan(x)))]
    return sum(v) / len(v) if v else float("nan")


def _pooled(rows, key):
    """Mean of `key` over successful tasks pooled across episodes (A-34 convention)."""
    num = den = 0.0
    for r in rows:
        ns = float(r["n_success"])
        v = float(r[key])
        if ns > 0 and not math.isnan(v):
            num += v * ns
            den += ns
    return num / den if den else float("nan")


def _std(vals):
    import numpy as np
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def build_summary(df) -> list[dict]:
    """Rows: learned_run (per training seed), learned_method (mean and std over training seeds), and one row per
    heuristic / control / bound policy, per regime."""
    recs = df.to_dict("records")
    out = []
    groups: dict = {}
    for r in recs:
        ts = "" if r["kind"] != "learned" else str(r["train_seed"])
        groups.setdefault((r["regime"], r["kind"], r["policy"], ts), []).append(r)
    per_run: dict = {}
    for (regime, kind, pol, ts), rs in sorted(groups.items()):
        row = {"regime": regime, "kind": "learned_run" if kind == "learned" else kind, "policy": pol,
               "train_seed": ts, "n_runs": 1 if kind == "learned" else "", "n_episodes": len(rs),
               "success_mean": _nanmean([float(x["success_rate"]) for x in rs]),
               "success_std": "", "latency_mean_ms": _pooled(rs, "mean_latency_ms"), "latency_std_ms": "",
               "energy_mean_mw": _pooled(rs, "mean_energy_mw"), "energy_std_mw": ""}
        out.append(row)
        if kind == "learned":
            per_run.setdefault((regime, pol), []).append(row)
    for (regime, pol), rows in sorted(per_run.items()):
        row = {"regime": regime, "kind": "learned_method", "policy": pol, "train_seed": "", "n_runs": len(rows),
               "n_episodes": rows[0]["n_episodes"]}
        for src, dst in (("success_mean", "success"), ("latency_mean_ms", "latency"), ("energy_mean_mw", "energy")):
            vals = [r[src] for r in rows]
            unit = "_ms" if dst == "latency" else "_mw" if dst == "energy" else ""
            row[f"{dst}_mean{unit}"] = _nanmean(vals)
            row[f"{dst}_std{unit}"] = _std([v for v in vals if not math.isnan(v)])
        out.append(row)
    return out


def build_comparisons(df, n_boot: int = N_BOOT) -> list[dict]:
    """Per regime and learned method: paired differences (learned mean over training seeds minus comparator) to the
    best decentralised, the best centralised and the bound, on the shared seeds."""
    import numpy as np
    out = []
    for regime in sorted(df["regime"].unique()):
        g = df[df["regime"] == regime]
        by_pol = {}
        for (kind, pol), gg in g[g["kind"] != "learned"].groupby(["kind", "policy"]):
            by_pol[(kind, pol)] = gg.set_index("seed")["success_rate"].astype(float).sort_index()
        for method, gm in sorted(g[g["kind"] == "learned"].groupby("policy")):
            vec = gm.groupby("seed")["success_rate"].mean().astype(float).sort_index()
            n_train = int(gm["train_seed"].nunique())
            for ckind, label in (("decentralised", "best_decentralised"), ("centralised", "best_centralised"),
                                 ("bound", "bound")):
                cands = {p: s for (k, p), s in by_pol.items() if k == ckind}
                if not cands:
                    continue
                best = min(cands, key=lambda p: (-float(cands[p].mean()), p))
                comp = cands[best].reindex(vec.index)
                diff = (vec - comp).to_numpy()
                if np.isnan(diff).any():
                    raise ValueError(f"unpaired seeds for {method} vs {best}")
                m, lo, hi = paired_bootstrap(diff, n_boot)
                out.append({"regime": regime, "method": method, "n_train_seeds": n_train,
                            "comparator_kind": label, "comparator": best, "learned_mean": float(vec.mean()),
                            "comparator_mean": float(comp.mean()), "diff_mean": m, "ci_lo": lo, "ci_hi": hi,
                            "n_pairs": int(diff.size), "n_boot": n_boot})
    return out


# ------------------------------------------------------------------ episode loops and jobs

def _cfg_from_dict(d):
    from uavmec.config import LinConfig
    return LinConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()})


def _episode(env, act, seed, record=False):
    """One episode on `seed`. Returns (summary dict, per-slot success counts, slots recorded before acting)."""
    from uavmec.eval.metrics import summarize_outcomes
    obs, info = env.reset(seed=seed)
    state = info.get("state") if isinstance(info, dict) else None
    outs, rec = [], []
    while True:
        if record:
            rec.append((env.task_sizes.copy(), env.task_deadlines.copy(), env.channel_gain.copy()))
        obs, _r, term, trunc, info = env.step(act(obs, state))
        state = info["state"]
        outs.append(info["outcomes"])
        if term or trunc:
            break
    return summarize_outcomes(outs), [sum(o.success for o in s) for s in outs], rec


def _row(regime, policy, kind, train_seed, run_dir, seed, summ):
    r = {"regime": regime, "policy": policy, "kind": kind, "train_seed": train_seed, "run_dir": run_dir,
         "seed": int(seed)}
    r.update({k: summ.get(k, float("nan")) for k in PER_EP_COLS if k not in r})
    return r


def _bound(cfg, regime, rec):
    """Bound per slot (v1_2, list of H ints) or per episode (v3_2e, [value])."""
    import numpy as np
    if regime == "v1_2":
        from uavmec.eval.upper_bound import ub0_arrays
        return [ub0_arrays(s, d, g, c_cyc=cfg.c_cyc, f_sensor_hz=cfg.f_sensor_hz, f_c=float("inf"),
                           bw_hz=cfg.subcarrier_bw_hz, p_max_w=cfg.p_max_w, noise_w=cfg.noise_w,
                           rate_req_bps=cfg.rate_req_bps) for s, d, g in rec]
    from uavmec.eval.upper_bound import ubh_episode
    return [int(ubh_episode(cfg, [(np.asarray(s), np.asarray(d), np.asarray(g)) for s, d, g in rec],
                            budget_j=cfg.sensor_energy_budget_j))]


def _init_worker() -> None:
    os.nice(10)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"


def heuristic_job(job) -> dict:
    """One (regime, seed): the heuristics, then the bound from the slots recorded in the first episode."""
    import numpy as np

    from uavmec.baselines.policies import POLICIES
    from uavmec.env.lin_env import LinMECEnv
    cfg_d, regime, seed, specs = job
    cfg = _cfg_from_dict(cfg_d)
    env = LinMECEnv(cfg, sic=True, mode="POS")
    rows, slots_ok, rec0 = [], {}, None
    for kind, lookup, args in specs:
        pol = POLICIES[lookup](*args)
        rng = np.random.default_rng(seed)  # as eval.runner.run_episode
        summ, ok, rec = _episode(env, lambda obs, _s, pol=pol, rng=rng: pol.act(env, obs, rng), seed,
                                 record=rec0 is None)
        if rec0 is None:
            rec0 = rec
        name = getattr(pol, "name", lookup)
        slots_ok[name] = ok
        rows.append(_row(regime, name, kind, "", "", seed, summ))
    bound = _bound(cfg, regime, rec0)
    n_tasks = cfg.n_sensors * cfg.n_slots
    rows.append(_row(regime, BOUND_NAME[regime], "bound", "", "", seed,
                     {"n_tasks": n_tasks, "n_success": sum(bound), "success_rate": sum(bound) / n_tasks}))
    return {"regime": regime, "seed": seed, "rows": rows, "bound": bound, "slots_ok": slots_ok}


def learned_job(job) -> dict:
    """One run: rebuild env + learner from manifest.json and final.pt (as scripts/evaluate_learned.py), greedy."""
    import torch

    from uavmec.env.lin_env import LinMECEnv
    run_dir, seeds, threads = job
    torch.set_num_threads(threads)
    d = Path(run_dir)
    man = json.loads((d / "manifest.json").read_text())
    ca = man["cli_args"]
    algo, mode, sic, seed = ca["algo"], ca["mode"], bool(ca["sic"]), int(ca["seed"])
    cfg = _cfg_from_dict(man["env_config"])
    regime = regime_of(cfg)
    env = LinMECEnv(cfg, sic=sic, mode=mode)
    from uavmec.agents.factory import make_learner

    learner = make_learner(algo, env, man["train_config"], mode == "FOS", seed)
    learner.load_state_dict(torch.load(d / "final.pt", weights_only=False)["learner"])
    import evaluate_learned as el
    name = el.method_name(algo, mode, sic)
    rows, slots_ok = [], {}
    for s in seeds:
        summ, ok, _ = _episode(env, lambda obs, state: learner.act(obs, state, explore=False), s)
        slots_ok[s] = ok
        rows.append(_row(regime, name, "learned", seed, str(d), s, summ))
    return {"regime": regime, "name": name, "train_seed": seed, "run_dir": str(d), "rows": rows, "slots_ok": slots_ok}


def pmap(fn, jobs, workers: int):
    if workers <= 1:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        return list(ex.map(fn, jobs))


# ------------------------------------------------------------------ main

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", help="run directories written by scripts/train.py (eval mode)")
    p.add_argument("--out", required=True, help="new output directory (must not exist)")
    p.add_argument("--seeds-start", type=int, default=None, help="default 2000 (validation)")
    p.add_argument("--n-episodes", type=int, default=None, help="default 100 (eval) or 20 (--curves)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--extra-dec", nargs=2, type=float, action="append", metavar=("M", "K"),
                   help="also evaluate DecOpportunisticPaced(M, K) in v3_2e (tuned heuristic, spec 17.6)")
    p.add_argument("--final-test", action="store_true",
                   help="evaluate on the fresh test seeds 6000-6099 (once, after freezing; spec 17.1)")
    p.add_argument("--curves", action="store_true", help="write curve_refs.csv (validation seeds) and stop")
    p.add_argument("--env-config", action="append", default=None,
                   help="--curves only: regime config(s); default v1.2 and v3.2e eta 0.05")
    p.add_argument("--skip-missing-dec", action="store_true",
                   help="smoke only: skip decentralised policies not yet in POLICIES (refused on test seeds)")
    return p


def _specs(regime, skip_missing, extra_dec=()):
    """Policy specs of a regime; extra_dec adds tuned DecOpportunisticPaced(m, k) to v3_2e (spec 17.6 (d))."""
    from uavmec.baselines.policies import POLICIES
    out = []
    extra = [("decentralised", "DecOpportunisticPaced", (float(m), float(k))) for m, k in extra_dec]
    for spec in SPECS[regime] + (extra if regime == "v3_2e" else []):
        if spec[1] not in POLICIES:
            if skip_missing:
                print(f"warning: {spec[1]} not in POLICIES, skipped", file=sys.stderr)
                continue
            raise SystemExit(f"error: policy {spec[1]} is not in POLICIES (use --skip-missing-dec for smoke runs)")
        out.append(spec)
    return out


def _write_csv(path, cols, rows):
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    start = args.seeds_start if args.seeds_start is not None else 2000
    n_ep = args.n_episodes if args.n_episodes is not None else (20 if args.curves else 100)
    check_seeds(start, n_ep, final=args.final_test)
    if args.skip_missing_dec and start >= TEST_RANGE[0]:
        print("error: --skip-missing-dec is refused on test seeds (final evaluation needs every policy)",
              file=sys.stderr)
        return 2
    out = Path(args.out)
    if out.exists():
        print(f"error: --out {out} already exists (refusing to overwrite)", file=sys.stderr)
        return 2
    seeds = list(range(start, start + n_ep))

    import dataclasses

    import numpy as np
    import pandas as pd
    import torch

    from uavmec.config import load_config

    runs, regimes = [], {}  # regimes: regime -> cfg dict
    if args.curves:
        for path in args.env_config or DEFAULT_CURVE_CONFIGS:
            cfg = load_config(path)
            regimes[regime_of(cfg)] = dataclasses.asdict(cfg)
    else:
        if not args.runs:
            print("error: --runs is required (or use --curves)", file=sys.stderr)
            return 2
        for r in args.runs:
            d = Path(r)
            if not (d / "final.pt").exists() or not (d / "manifest.json").exists():
                print(f"error: {d} has no final.pt / manifest.json (training not finished?)", file=sys.stderr)
                return 2
            man = json.loads((d / "manifest.json").read_text())
            ca = man["cli_args"]
            if ca["mode"] != "POS" or not ca["sic"]:
                print(f"error: {d} is not a POS + SIC run (C2 trains only those)", file=sys.stderr)
                return 2
            cfg_d = man["env_config"]
            regime = regime_of(_cfg_from_dict(cfg_d))
            if regime in regimes and regimes[regime] != cfg_d:
                print(f"error: runs of regime {regime} do not share one env config ({d})", file=sys.stderr)
                return 2
            regimes[regime] = cfg_d
            runs.append((d, man, regime))

    out.mkdir(parents=True)
    rows, bound_of = [], {}
    hjobs = [(cfg_d, regime, s, _specs(regime, args.skip_missing_dec, args.extra_dec or ())) for regime, cfg_d in sorted(regimes.items())
             for s in seeds]
    for res in pmap(heuristic_job, hjobs, args.workers):
        rows += res["rows"]
        bound_of[(res["regime"], res["seed"])] = res["bound"]
        for name, ok in res["slots_ok"].items():
            check_stop_rule(out, regime=res["regime"], policy=name, seed=res["seed"], success=ok,
                            bound=res["bound"], per_slot=res["regime"] == "v1_2")
    thr = 2 if args.workers <= 1 else 1
    for res in pmap(learned_job, [(str(d), seeds, thr) for d, _, _ in runs], args.workers):
        rows += res["rows"]
        for s, ok in res["slots_ok"].items():
            check_stop_rule(out, regime=res["regime"], policy=res["name"], seed=s, success=ok,
                            bound=bound_of[(res["regime"], s)], per_slot=res["regime"] == "v1_2")

    df = pd.DataFrame(rows, columns=PER_EP_COLS)
    df.to_csv(out / "per_episode.csv", index=False)
    import evaluate_learned as el
    meta = {**el.git_info(), "timestamp": datetime.now(timezone.utc).isoformat(), "cli_args": vars(args),
            "seeds": seeds, "regimes": sorted(regimes), "llm_client": "none", "torch": torch.__version__,
            "numpy": np.__version__, "solver_time_limit_s": None}
    if args.curves:
        summ = [r for r in build_summary(df) if r["kind"] != "learned_run"]
        _write_csv(out / "curve_refs.csv", SUMMARY_COLS, summ)
    else:
        _write_csv(out / "summary.csv", SUMMARY_COLS, build_summary(df))
        _write_csv(out / "comparisons.csv", COMP_COLS, build_comparisons(df))
        meta["runs"] = []
        for d, man, regime in runs:
            hist = []
            hp = d / "manifest_history.jsonl"
            if hp.exists():
                for ln in hp.read_text().splitlines():
                    try:
                        hist.append(json.loads(ln).get("git_commit"))
                    except json.JSONDecodeError:
                        pass
            meta["runs"].append({
                "run_dir": str(d), "regime": regime, "method": el.method_name(
                    man["cli_args"]["algo"], man["cli_args"]["mode"], bool(man["cli_args"]["sic"])),
                "train_seed": man["cli_args"]["seed"], "n_sensors": man["env_config"]["n_sensors"],
                "manifest_git_commit": man.get("git_commit", "unknown"), "manifest_git_dirty": man.get("git_dirty"),
                "history_commits": sorted({c for c in hist if c}), "final_sha256": el_sha(d / "final.pt")})
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, default=str))
    return 0


def el_sha(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
