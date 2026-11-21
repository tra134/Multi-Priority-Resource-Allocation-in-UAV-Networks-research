"""Audit tests T-6, T-7, T-9, T-11, T-A1, T-A2, T-A8, T-12, T-13, T-15 (docs/lin2025_spec.md Section 14).

Usage: python scripts/audit_tests.py <test> --out <NEW folder> [options]
  tests: t6 t7 t9 t11 ta1 ta2 ta8 t12 t13 t15 (t12, t13: addendum 2026-11-21; t15: registered 2026-11-21)
Non-learning policies, fresh or stored actors only (no training), no LLM. Validation seeds only
(seeds >= 5000 are refused). Writes a NEW folder (refuses an existing one) with a manifest.
t7 and t9 read the T-6 output (--t6-dir). Consistency checks only, never calibration (Section 14).

Example (scratch): python scripts/audit_tests.py ta2 --out /tmp/ta2_smoke --n-seeds 3
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TESTS = ("t6", "t7", "t9", "t11", "ta1", "ta2", "ta8", "t12", "t13", "t15")
TEST_SEED_MIN = 5000
V10, V12 = ROOT / "configs" / "lin2025.yaml", ROOT / "configs" / "lin2025_v1_2.yaml"
N_LIST = [2, 4, 6, 8, 10, 12]
T6_DEFAULT = ROOT / "results" / "audit_t6_2026-11-20"
T5_SCORES = ROOT / "results" / "t5_table4_snr_2026-11-20" / "t5_scores.csv"
BASELINES = ROOT / "results" / "v1_2_baselines_2026-11-20" / "per_seed.csv"
DIGITIZED = ROOT / "docs" / "data" / "lin2025_digitized.csv"
T9_BUDGET_CPU_S = 1.2 * 3600.0
METRICS = ("success_rate", "mean_latency_ms", "mean_energy_mw")
# Table 2 (Lin et al. 2025, spec Section 4): energy (mW) and latency (ms) of successful tasks
TABLE2 = {
    "FOS_MADDPG_NOMA": (4.195, 8.11),
    "POS_MADDPG_NOMA": (5.68, 7.48),
    "POS_MAPPO_NOMA": (11.41, 12.50),
    "Local_Computing": (18.76, 18.76),
}


# ---------------------------------------------------------------- plumbing
def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("test", choices=TESTS)
    p.add_argument("--out", required=True, help="new output folder (must not exist)")
    p.add_argument("--seeds-start", type=int, default=2000)
    p.add_argument("--n-seeds", type=int, default=100)
    p.add_argument("--t6-dir", default=str(T6_DEFAULT), help="T-6 output folder (t7, t9)")
    p.add_argument("--ckpt-root", default=str(ROOT / "results"), help="where ta8 looks for final.pt")
    p.add_argument("--n-list", nargs="+", type=int, default=N_LIST)
    p.add_argument("--l-grid-step", type=float, default=0.25, help="t6 only; the registered grid is 0.25")
    return p


def write_manifest(out: Path, args, seeds, wall_s: float, cpu_s: float, extra: dict | None = None) -> None:
    from uavmec.eval import audit

    try:
        commit = _git("rev-parse", "HEAD").strip()
        dirty = bool(_git("status", "--porcelain", "--untracked-files=no").strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", True
    (out / "manifest.json").write_text(json.dumps({
        "test": args.test.upper(), "git_commit": commit, "git_dirty": dirty,
        "configs": {"v1.0": "configs/lin2025.yaml", "v1.2": "configs/lin2025_v1_2.yaml"},
        "config_sha256": {"v1.0": audit.sha256_file(V10), "v1.2": audit.sha256_file(V12)},
        "script_sha256": audit.sha256_file(Path(__file__)),
        "audit_module_sha256": audit.sha256_file(ROOT / "src" / "uavmec" / "eval" / "audit.py"),
        "seeds": [seeds[0], seeds[-1]] if seeds else "none", "n_seeds": len(seeds),
        "timestamp": datetime.now(timezone.utc).isoformat(), "runtime_wall_s": round(wall_s, 2),
        "runtime_cpu_s": round(cpu_s, 2), "llm_client": "none", "training": "none",
        "cli_args": vars(args), **(extra or {}),
    }, indent=2, default=str))


def _run_policy(cfg, policy_name: str, sic: bool, seeds, mode: str = "POS"):
    from uavmec.baselines.policies import POLICIES
    from uavmec.env.lin_env import LinMECEnv
    from uavmec.eval.runner import run_episode

    env = LinMECEnv(cfg, sic=sic, mode=mode)
    pol = POLICIES[policy_name]()
    rows = []
    for s in seeds:
        r = run_episode(env, pol, s)
        r.pop("policy")
        rows.append(r)
    return rows


def _fmt_intervals(vals) -> str:
    from uavmec.eval.audit import intervals

    return "; ".join(f"[{lo}, {hi}] n={n}" for lo, hi, n in intervals(vals))


def _lin_fig5a() -> dict[int, float]:
    """Max over methods of Lin's Fig. 5a success at each N (digitized, +-1 pp), fractions."""
    import pandas as pd

    d = pd.read_csv(DIGITIZED)
    d = d[(d["figure"].astype(str) == "5") & (d["panel"] == "a")]
    d = d.assign(x=d["x"].astype(float).astype(int))
    return {int(n): float(g["y"].max()) / 100.0 for n, g in d.groupby("x")}


# ---------------------------------------------------------------- T-6
def run_t6(args, out: Path, seeds) -> dict:
    import pandas as pd

    from uavmec.eval import audit

    grid = [x * args.l_grid_step for x in range(int(-10 / args.l_grid_step), int(20 / args.l_grid_step) + 1)]
    frames, cells, region = [], {}, []
    for blabel, bhz in audit.BANDWIDTH_READINGS.items():
        for rule in audit.SHARING_RULES:
            cfg = audit.make_cfg(V10, 8, bandwidth_hz=bhz, sharing=rule)
            df = audit.t6_scores(cfg, grid)
            if (blabel, rule) == ("250", "independent") and args.l_grid_step == 0.25:
                t5 = pd.read_csv(T5_SCORES)
                if not (list(df["score_R1"]) == list(t5["score_R1"]) and list(df["score_R2"]) == list(t5["score_R2"])):
                    raise SystemExit("STOP: control cell (250 MHz, independent) does not reproduce T-5 scores")
            f = audit.feasible_sets(df)
            cells[(blabel, rule)] = f
            frames.append(df.assign(B_mhz=blabel, rule=rule))
            region.append({
                "B_mhz": blabel, "rule": rule, "n_F_both": len(f["both"]), "F_both_intervals": _fmt_intervals(f["both"]),
                "n_F_R1": len(f["R1"]), "F_R1_intervals": _fmt_intervals(f["R1"]),
                "n_F_R2": len(f["R2"]), "F_R2_intervals": _fmt_intervals(f["R2"]), "best_summed_score_of_16": f["best_score"],
            })
            print(f"T-6 B={blabel} rule={rule}: |F|={len(f['both'])} {_fmt_intervals(f['both'])}", flush=True)
    scores = pd.concat(frames, ignore_index=True)[["B_mhz", "rule", "L_db", "score_R1", "score_R2"]]
    scores.to_csv(out / "t6_scores.csv", index=False)
    pd.DataFrame(region).to_csv(out / "t6_feasible_region.csv", index=False)
    pts = [{"B_mhz": b, "rule": r, "L_db": L} for (b, r), f in cells.items() for L in f["both"]]
    pd.DataFrame(pts, columns=["B_mhz", "rule", "L_db"]).to_csv(out / "t6_feasible_points.csv", index=False)
    # per-sensor rows of every feasible point, or of the best-score points when F is empty
    detail = []
    for (b, r), f in cells.items():
        sub = scores[(scores["B_mhz"] == b) & (scores["rule"] == r)]
        keep = f["both"] or [float(x) for x in sub.loc[(sub["score_R1"] + sub["score_R2"]) == f["best_score"], "L_db"]]
        cfg = audit.make_cfg(V10, 8, bandwidth_hz=audit.BANDWIDTH_READINGS[b], sharing=r)
        for L in keep:
            for rd in ("R1", "R2"):
                detail += [{"B_mhz": b, "rule": r, "L_db": L, "reading": rd, **row}
                           for row in audit.table4_replay(cfg, rd, L)]
    pd.DataFrame(detail).to_csv(out / "t6_per_sensor_feasible_or_best.csv", index=False)
    label = audit.t6_label({f"{b}|{r}": f for (b, r), f in cells.items()})
    summary = {"label": label, "n_cells": len(cells), "cells_with_nonempty_F": [f"{b}|{r}" for (b, r), f in cells.items() if f["both"]],
               "control_cell_reproduces_t5": args.l_grid_step == 0.25, "n_replays": int(2 * len(scores))}
    (out / "t6_summary.json").write_text(json.dumps(summary, indent=2))
    print(label)
    return {"grid_db": [grid[0], grid[-1], args.l_grid_step]}


# ---------------------------------------------------------------- T-7
def _t6_cells(t6_dir: Path) -> dict:
    import pandas as pd

    pts = pd.read_csv(t6_dir / "t6_feasible_points.csv", dtype={"B_mhz": str})
    reg = pd.read_csv(t6_dir / "t6_feasible_region.csv", dtype={"B_mhz": str})
    cells = {(str(r.B_mhz), r.rule): [] for r in reg.itertuples()}
    for r in pts.itertuples():
        cells[(str(r.B_mhz), r.rule)].append(float(r.L_db))
    return cells


def run_t7(args, out: Path, seeds) -> dict:
    import pandas as pd

    from uavmec.eval import audit

    t6_dir = Path(args.t6_dir)
    cells = _t6_cells(t6_dir)
    f_pairs = {(b, L) for (b, _r), Ls in cells.items() for L in Ls}
    lin = _lin_fig5a()
    rows = []
    grid = audit.GRID_L
    pairs = [(b, L) for b in audit.BANDWIDTH_READINGS for L in grid]
    for b, L in pairs:
        for n in args.n_list:
            cfg = audit.make_cfg(V10, n, bandwidth_hz=audit.BANDWIDTH_READINGS[b], loss_db=L)
            r = audit.oracle_rates(cfg, seeds)
            m, lo, hi = audit.mean_ci(r["pos"])
            mo, _, _ = audit.mean_ci(r["offload_only"])
            row = {"B_mhz": b, "L_db": L, "N": n, "C_oracle": m, "ci_lo": lo, "ci_hi": hi, "C_oracle_offload_only": mo,
                   "in_T6_F": (b, L) in f_pairs, "lin_fig5a_max": lin.get(n)}
            if n == 2:
                row["pass_098"], row["borderline"] = bool(m >= 0.98), bool(lo < 0.98 <= hi or lo <= 0.98 < hi)
            row["necessary_vs_lin_minus_1pp"] = None if lin.get(n) is None else bool(m >= lin[n] - 0.01)
            rows.append(row)
        print(f"T-7 B={b} L={L}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "t7_oracle_by_config.csv", index=False)
    n2 = df[df["N"] == 2].set_index(["B_mhz", "L_db"])
    pm = []
    for (b, rule), Ls in cells.items():
        for L in Ls:
            r = n2.loc[(b, L)]
            pm.append({"B_mhz": b, "rule": rule, "L_db": L, "C_oracle_N2": r["C_oracle"], "ci_lo": r["ci_lo"],
                       "ci_hi": r["ci_hi"], "pass_098": bool(r["pass_098"]), "borderline": bool(r["borderline"])})
    pmd = pd.DataFrame(pm, columns=["B_mhz", "rule", "L_db", "C_oracle_N2", "ci_lo", "ci_hi", "pass_098", "borderline"])
    pmd.to_csv(out / "t7_pass_map_feasible_region.csv", index=False)
    fixed = {k: n2.loc[("250", L)] for k, L in (("v1.0", 0.0), ("v1.2", 7.0))}
    summary = {
        "criterion": "C_oracle(N=2) >= 0.98 (point estimate); necessary consistency check, not calibration",
        "v1.0_N2": {k: float(fixed["v1.0"][k]) for k in ("C_oracle", "ci_lo", "ci_hi")} | {"pass": bool(fixed["v1.0"]["pass_098"])},
        "v1.2_N2": {k: float(fixed["v1.2"][k]) for k in ("C_oracle", "ci_lo", "ci_hi")} | {"pass": bool(fixed["v1.2"]["pass_098"])},
        "n_feasible_points": len(pmd), "n_feasible_points_pass": int(pmd["pass_098"].sum()) if len(pmd) else 0,
        "n_grid_pairs_pass_N2": int(n2["pass_098"].sum()), "n_grid_pairs_N2": len(n2),
        "t6_dir": str(t6_dir), "t6_feasible_points_sha256": audit.sha256_file(t6_dir / "t6_feasible_points.csv"),
    }
    (out / "t7_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, default=str))
    return {"t6_dir": str(t6_dir)}


# ---------------------------------------------------------------- T-9
def _t9_config_rows(desc: dict, seeds, n_list) -> list[dict]:
    from uavmec.eval import audit

    bhz = audit.BANDWIDTH_READINGS[desc["B"]]
    rows = []
    for n in n_list:
        cfg = audit.make_cfg(V10, n, bandwidth_hz=bhz, sharing=desc["rule"], loss_db=desc["L"])
        base = {"config": desc["name"], "B_mhz": desc["B"], "rule": desc["rule"], "L_db": desc["L"], "N": n}
        for pol in ("NearestUAVFullPower", "GreedyLocalOrOffload"):
            for sic in (True, False):
                eps = _run_policy(cfg, pol, sic, seeds)
                rows.append({**base, "policy": pol, "sic": sic,
                             "success": sum(e["n_success"] for e in eps) / sum(e["n_tasks"] for e in eps)})
        rows.append({**base, "policy": "oracle", "sic": True, "success": float(audit.oracle_rates(cfg, seeds)["pos"].mean())})
    return rows


def run_t9(args, out: Path, seeds) -> dict:
    import pandas as pd

    from uavmec.eval import audit

    cells = _t6_cells(Path(args.t6_dir))
    first = {"name": "v1.0", "B": "250", "rule": "independent", "L": 0.0}
    t0 = time.process_time()
    rows = _t9_config_rows(first, seeds, args.n_list)
    cost = time.process_time() - t0
    cfgs, mode = audit.t9_select(cells, cost_s=cost, n_fixed=2, budget_s=T9_BUDGET_CPU_S)
    print(f"T-9 cost per config {cost:.1f} cpu-s; {len(cfgs)} configs; mode={mode}", flush=True)
    for desc in cfgs[1:]:
        rows += _t9_config_rows(desc, seeds, args.n_list)
        print(f"T-9 done {desc['name']}", flush=True)
    long = pd.DataFrame(rows)
    long.to_csv(out / "t9_long.csv", index=False)
    sig = []
    for (name, pol), g in long.groupby(["config", "policy"], sort=False):
        s = {(r.N, r.sic): r.success for r in g.itertuples()}
        meta = g.iloc[0]
        has_sic = pol != "oracle"
        f = audit.t9_flags(s[(2, True)], s[(12, True)], s.get((8, True)) if has_sic else None,
                           s.get((8, False)) if has_sic else None)
        sig.append({"config": name, "B_mhz": meta["B_mhz"], "rule": meta["rule"], "L_db": meta["L_db"], "policy": pol,
                    **{f"S_sic_N{n}": s[(n, True)] for n in args.n_list},
                    **({f"S_nosic_N{n}": s[(n, False)] for n in args.n_list} if has_sic else {}), **f})
    sd = pd.DataFrame(sig)
    sd.to_csv(out / "t9_signatures.csv", index=False)
    summary = {
        "mode": mode, "n_configs_run": len(cfgs), "cost_per_config_cpu_s": round(cost, 2), "budget_cpu_s": T9_BUDGET_CPU_S,
        "n_feasible_points_total": sum(len(v) for v in cells.values()),
        "configs_not_run": "none" if mode == "all" else "all feasible points other than the registered subset",
        "by_policy": {p: {"n_configs": len(g), "n_drop_ok": int(g["drop_ok"].sum()),
                          "n_sic_ok": int(g["sic_ok"].dropna().sum()) if p != "oracle" else None}
                      for p, g in sd.groupby("policy")},
        "note": "consistency check only; never an objective (Section 14, R2)",
        "p_sic": audit.t9_sic_prediction(sd),  # addendum 2026-11-21
    }
    (out / "t9_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    return {"t9_mode": mode, "t6_dir": args.t6_dir}


# ---------------------------------------------------------------- T-11
def run_t11(args, out: Path, seeds) -> dict:
    import numpy as np
    import pandas as pd

    from uavmec.eval import audit

    jobs = [("LocalComputing", True), ("RandomPolicy", True), ("NearestUAVFullPower", True), ("GreedyLocalOrOffload", True),
            ("NearestUAVFullPower", False), ("GreedyLocalOrOffload", False)]
    rows = []
    for rule in audit.SHARING_RULES:
        for n in args.n_list:
            cfg = audit.make_cfg(V12, n, sharing=rule)
            for pol, sic in jobs:
                label = pol if sic else pol + "_noSIC"
                for s, e in zip(seeds, _run_policy(cfg, pol, sic, seeds), strict=True):
                    rows.append({"rule": rule, "policy": label, "n_sensors": n, **e})
            print(f"T-11 rule={rule} N={n}", flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(out / "t11_per_seed.csv", index=False)
    # stop rules
    base = pd.read_csv(BASELINES)
    base = base[base["env"] == "v1.2"]
    ind = per[per["rule"] == "independent"]
    checked = 0
    for (pol, n), g in base.groupby(["policy", "n_sensors"]):
        mine = ind[(ind["policy"] == pol) & (ind["n_sensors"] == n) & ind["seed"].isin(g["seed"])].sort_values("seed")
        ref = g.sort_values("seed")
        if len(mine) != len(ref):
            continue
        for m in METRICS:
            if not np.array_equal(mine[m].to_numpy(), ref[m].to_numpy(), equal_nan=True):
                raise SystemExit(f"STOP: independent rows differ from v1_2_baselines for {pol} N={n} {m}")
        checked += 1
    loc = per[per["policy"] == "LocalComputing"]
    for m in METRICS:
        ref = loc[loc["rule"] == "independent"].sort_values(["n_sensors", "seed"])[m].to_numpy()
        for rule in audit.SHARING_RULES[1:]:
            oth = loc[loc["rule"] == rule].sort_values(["n_sensors", "seed"])[m].to_numpy()
            if not np.array_equal(ref, oth, equal_nan=True):
                raise SystemExit(f"STOP: LocalComputing differs under {rule}")
    srows = []
    for (pol, n), g in per.groupby(["policy", "n_sensors"], sort=False):
        a = g[g["rule"] == "independent"].set_index("seed").sort_index()
        for rule in audit.SHARING_RULES:
            b = g[g["rule"] == rule].set_index("seed").sort_index()
            row = {"policy": pol, "n_sensors": n, "rule": rule}
            for m in METRICS:
                row[f"{m}_mean"] = float(b[m].mean())
                d = (b[m] - a[m]).to_numpy()
                mean, lo, hi = audit.mean_ci(d)
                row[f"{m}_diff_vs_independent"], row[f"{m}_diff_ci_lo"], row[f"{m}_diff_ci_hi"] = mean, lo, hi
            srows.append(row)
    pd.DataFrame(srows).to_csv(out / "t11_summary.csv", index=False)
    (out / "t11_checks.json").write_text(json.dumps(
        {"independent_equals_v1_2_baselines_groups_checked": checked, "local_identical_across_rules": True}, indent=2))
    return {"baselines_sha256": audit.sha256_file(BASELINES)}


# ---------------------------------------------------------------- T-A1
def _run_learner(env, learner, seeds, explore: bool, noise_sigma: float = 0.0, noise_seed=None) -> dict:
    import numpy as np

    from uavmec.eval import audit
    from uavmec.eval.metrics import aggregate_episodes, summarize_outcomes

    eps, p_off, b_off, n_task = [], [], [], 0
    for s in seeds:
        obs, info = env.reset(seed=s)
        state, slots = info["state"], []
        rng = None if noise_seed is None else np.random.default_rng([*noise_seed, int(s)])
        while True:
            acts = learner.act(obs, state, explore=explore)
            if noise_sigma > 0:
                acts = audit.noisy_actions(acts, noise_sigma, rng)
            obs, _r, term, trunc, info = env.step(acts)
            state = info["state"]
            slots.append(info["outcomes"])
            for a in acts:
                n_task += 1
                if a.target > 0:
                    p_off.append(a.power_frac)
                    b_off.append(a.bw_frac)
            if term or trunc:
                break
        eps.append(summarize_outcomes(slots))
    agg = aggregate_episodes(eps)
    return {"success": agg["success_rate"], "latency_ms": agg["mean_latency_ms"], "energy_mw": agg["mean_energy_mw"],
            "offload_fraction": len(p_off) / n_task, "local_fraction": 1 - len(p_off) / n_task,
            "mean_power_frac": float(np.mean(p_off)) if p_off else float("nan"),
            "mean_bw_frac": float(np.mean(b_off)) if b_off else float("nan")}


def run_ta1(args, out: Path, seeds) -> dict:
    import numpy as np
    import pandas as pd
    import torch

    from uavmec.env.lin_env import LinMECEnv
    from uavmec.eval import audit

    torch.set_num_threads(2)
    lin = pd.read_csv(DIGITIZED)
    lin = lin[(lin["figure"].astype(str) == "4") & (lin["panel"] == "a") & (lin["x"].astype(str) == "0")]
    start = {r.algorithm: (float(r.y), float(r.uncertainty)) for r in lin.itertuples()}
    methods = [("POS_MADDPG_NOMA", "maddpg", False), ("FOS_MADDPG_NOMA", "maddpg", True), ("POS_MAPPO_NOMA", "mappo", False)]
    rows = []
    for env_name, base in (("v1.0", V10), ("v1.2", V12)):
        cfg = audit.make_cfg(base, 8)
        for name, algo, fos in methods:
            env = LinMECEnv(cfg, sic=True, mode="FOS" if fos else "POS")
            for init in range(5):
                learner = audit.fresh_learner(algo, env, cfg, fos, init)
                r = _run_learner(env, learner, seeds, explore=True)
                assert getattr(learner, "steps", 0) == 0  # untrained: no observe/update ever called
                rows.append({"env": env_name, "method": name, "init_seed": init, **r,
                             "reward_equivalent": audit.reward_equivalent(r["success"])})
                print(f"T-A1 {env_name} {name} init={init} success={r['success']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "ta1_fresh_actors.csv", index=False)
    srows = []
    for (e, m), g in df.groupby(["env", "method"], sort=False):
        lin_y, unc = start.get(m, (float("nan"), float("nan")))
        row = {"env": e, "method": m, "n_init_seeds": len(g)}
        for k in ("success", "latency_ms", "energy_mw", "offload_fraction", "mean_power_frac", "mean_bw_frac", "reward_equivalent"):
            row[f"{k}_mean"], row[f"{k}_min"], row[f"{k}_max"] = float(g[k].mean()), float(g[k].min()), float(g[k].max())
        row.update({"lin_fig4a_start_reward": lin_y, "lin_start_uncertainty": unc,
                    "diff_reward_ours_minus_lin": row["reward_equivalent_mean"] - lin_y,
                    "within_digitization_uncertainty": bool(abs(row["reward_equivalent_mean"] - lin_y) <= unc)})
        srows.append(row)
    pd.DataFrame(srows).to_csv(out / "ta1_summary.csv", index=False)
    return {"init_seeds": [0, 4], "np": str(np.__version__), "torch": torch.__version__}


# ---------------------------------------------------------------- T-A2
def run_ta2(args, out: Path, seeds) -> dict:
    import numpy as np
    import pandas as pd

    from uavmec.baselines.policies import NearestUAVFullPower
    from uavmec.env.lin_env import LinMECEnv
    from uavmec.eval import audit

    t5 = audit._t5()
    fr = [s[4][3] / 100.0 for s in t5.SENSORS if s[4] is not None]
    lo_p, hi_p = min(fr), max(fr)
    # E[D_n | success] of a non-learning offloader (O3 needs a deadline scale)
    dstat = {}
    for env_name, base in (("v1.0", V10), ("v1.2", V12)):
        cfg = audit.make_cfg(base, 8)
        env = LinMECEnv(cfg, sic=True, mode="POS")
        pol = NearestUAVFullPower()
        d_succ, d_all = [], []
        for s in seeds:
            obs, _ = env.reset(seed=s)
            rng = np.random.default_rng(s)
            while True:
                obs, _r, te, tr, info = env.step(pol.act(env, obs, rng))
                d_succ += [o.deadline_s * 1e3 for o in info["outcomes"] if o.success]
                d_all += [o.deadline_s * 1e3 for o in info["outcomes"]]
                if te or tr:
                    break
        dstat[env_name] = {"mean_deadline_ms_successful": float(np.mean(d_succ)), "mean_deadline_ms_all": float(np.mean(d_all))}
    rows = []

    def add(method, reading, w, p, note):
        rows.append({"method": method, "reading": reading, "w_local": w, "implied_power_w": p,
                     "within_table4_power_range": None if p is None else bool(lo_p <= p <= hi_p), "note": note})

    for method, (e, l) in TABLE2.items():
        if method == "FOS_MADDPG_NOMA":
            add(method, "O1", 0.0, audit.implied_power_o1(e, l), "A-11 e0 = p T0, A-34, all tasks offloaded")
            add(method, "O2", 0.0, audit.implied_power_o2(e), "rejected alternative e0 = p x slot (1 s)")
            for env_name, d in dstat.items():
                add(method, f"O3_{env_name}", 0.0, audit.implied_power_o3(e, d["mean_deadline_ms_successful"]),
                    "rejected alternative e0 = p x D_n, D_n = mean deadline of successful tasks of NearestUAVFullPower")
        elif method == "Local_Computing":
            add(method, "O1", 1.0, audit.implied_power_o1(e, l), "calibration identity (C-2: kappa F^3 = 1 W), not a finding")
        else:
            for w in (0.0, 0.25, 0.5, 0.75):
                add(method, "O1", w, audit.implied_power_pos(e, l, w), "POS: latency-weighted local share w; p = (e/l - w)/(1 - w)")
            add(method, "O1_upper_bound", 0.0, audit.implied_power_o1(e, l), "p <= e/l for any w >= 0")
    pd.DataFrame(rows).to_csv(out / "ta2_implied_power.csv", index=False)
    statement = ("The implied 0.517 W of FOS_MADDPG_NOMA depends on the energy assumption e0 = p T0 (A-11) and on averaging "
                 "the energy over successful tasks (A-34). It is conditional evidence, not a power value confirmed by the "
                 "authors; a different energy formula gives a different power.")
    (out / "ta2_summary.json").write_text(json.dumps({
        "statement_R3": statement, "table2_inputs_mW_ms": TABLE2, "table4_power_fraction_range": [lo_p, hi_p],
        "deadline_stats_ms": dstat,
    }, indent=2))
    print(statement)
    return {"table4_power_range": [lo_p, hi_p]}


# ---------------------------------------------------------------- T-A8
def run_ta8(args, out: Path, seeds) -> dict:
    import pandas as pd
    import torch

    from uavmec.env.lin_env import LinMECEnv
    from uavmec.eval import audit

    torch.set_num_threads(2)
    uniq, dups = audit.list_checkpoints(args.ckpt_root, 8)
    pd.DataFrame([{k: v for k, v in e.items() if k != "train_config"} for e in uniq]
                 + [{k: v for k, v in e.items() if k != "train_config"} for e in dups]).to_csv(out / "ta8_runs.csv", index=False)
    sigmas = [0.0, 0.1, 0.3, 0.5, 0.7, 1.0]
    rows = []
    for ri, e in enumerate(uniq):
        cfg = audit.make_cfg(V10, 8, sharing=e["bandwidth_sharing"], loss_db=float(e["extra_link_loss_db"]))
        env = LinMECEnv(cfg, sic=e["sic"], mode=e["mode"])
        learner = audit.fresh_learner(e["algo"], env, cfg, e["mode"] == "FOS", int(e["seed"] or 0),
                                      train_cfg=e["train_config"][e["algo"]])  # the stored run's own settings
        ck = torch.load(Path(e["dir"]) / "final.pt", weights_only=False)
        learner.load_state_dict(ck["learner"])
        for si, sg in enumerate(sigmas):
            r = _run_learner(env, learner, seeds, explore=False, noise_sigma=sg, noise_seed=(ri, si))
            rows.append({"run_dir": e["dir"], "sha256": e["sha256"], "method": f"{e['mode']}_{e['algo'].upper()}_{'NOMA' if e['sic'] else 'noSIC'}",
                         "env_sharing": e["bandwidth_sharing"], "seed": e["seed"], "sigma": sg, **r})
        print(f"T-A8 {e['dir']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "ta8_noise_sweep.csv", index=False)
    cols = ["success", "latency_ms", "energy_mw", "local_fraction", "mean_power_frac", "mean_bw_frac"]
    df.groupby(["method", "env_sharing", "sigma"])[cols].agg(["mean", "min", "max"]).to_csv(out / "ta8_summary.csv")
    return {"n_unique_checkpoints": len(uniq), "n_duplicates": len(dups)}


# ---------------------------------------------------------------- T-12 / T-13 (addendum 2026-11-21)
def run_t12(args, out: Path, seeds) -> dict:
    import pandas as pd
    from scipy.stats import spearmanr

    from uavmec.eval import audit

    cfg = audit.make_cfg(V10, 8)
    tc, td = audit.table4_cd()
    ec, ed = audit.env_cd(cfg, seeds)
    pd.DataFrame({"source": ["table4"] * len(tc) + ["env"] * len(ec), "C_bits": list(tc) + list(ec),
                  "D_s": list(td) + list(ed)}).assign(rate_mbps=lambda d: d["C_bits"] / d["D_s"] / 1e6).to_csv(
        out / "t12_cd.csv", index=False)
    s = audit.cd_stats(tc / td, ec / ed, cfg.rate_req_bps)
    s["table4"]["spearman_C_D"] = float(spearmanr(tc, td).statistic)
    s["env"]["spearman_C_D"] = float(spearmanr(ec, ed).statistic)
    s["note"] = "report only; not used to choose a deadline law or any value (Section 14 addendum)"
    (out / "t12_summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s))
    return {}


def run_t13(args, out: Path, seeds) -> dict:
    import pandas as pd

    from uavmec.baselines.policies import POLICIES
    from uavmec.env.lin_env import LinMECEnv
    from uavmec.eval import audit

    rows = []
    for env_name, path in (("v1.0", V10), ("v1.2", V12)):
        for n in (8, 12):
            env = LinMECEnv(audit.make_cfg(path, n), sic=True, mode="POS")
            for pol in ("LocalComputing", "RandomPolicy", "NearestUAVFullPower", "GreedyLocalOrOffload"):
                eps = [audit.energy_headroom_episode(env, POLICIES[pol](), s) for s in seeds]
                d = pd.DataFrame(eps)
                rows.append({"env": env_name, "N": n, "policy": pol, "n_episodes": len(d),
                             "n_tasks": int(d["n_tasks"].sum()), "fail_energy": int(d["fail_energy"].sum()),
                             "max_sensor_frac_max": float(d["max_sensor_frac"].max()),
                             "max_sensor_frac_mean": float(d["max_sensor_frac"].mean()),
                             "max_uav_frac_max": float(d["max_uav_frac"].max()),
                             "max_uav_frac_mean": float(d["max_uav_frac"].mean())})
            print(f"T-13 {env_name} N={n}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "t13_energy.csv", index=False)
    s = {"total_fail_energy": int(df["fail_energy"].sum()), "max_sensor_frac": float(df["max_sensor_frac_max"].max()),
         "max_uav_frac": float(df["max_uav_frac_max"].max()),
         "statement": ("energy branches of Eq. 15 never triggered in these runs" if df["fail_energy"].sum() == 0
                       else "energy failures occurred; see t13_energy.csv")}
    (out / "t13_summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s))
    return {}


# ---------------------------------------------------------------- T-15 (registered 2026-11-21)
def run_t15(args, out: Path, seeds) -> dict:
    import pandas as pd
    import torch

    from uavmec.env.lin_env import LinMECEnv
    from uavmec.eval import audit

    torch.set_num_threads(2)
    summary: dict = {}
    # Part A (new): stored actors, greedy, on their own training environment
    uniq, dups = audit.list_checkpoints(args.ckpt_root, 8)
    events, runs = [], []
    for e in uniq:
        cfg = audit.make_cfg(V10, 8, sharing=e["bandwidth_sharing"], loss_db=float(e["extra_link_loss_db"]))
        env = LinMECEnv(cfg, sic=e["sic"], mode=e["mode"])
        learner = audit.fresh_learner(e["algo"], env, cfg, e["mode"] == "FOS", int(e["seed"] or 0),
                                      train_cfg=e["train_config"][e["algo"]])
        learner.load_state_dict(torch.load(Path(e["dir"]) / "final.pt", weights_only=False)["learner"])
        method = f"{e['mode']}_{e['algo'].upper()}_{'NOMA' if e['sic'] else 'noSIC'}|{e['bandwidth_sharing']}"
        ev = audit.sharing_events(env, learner, seeds).assign(method=method, run_dir=e["dir"], sha256=e["sha256"])
        events.append(ev)
        sh = ev[ev["shared"]]
        runs.append({"method": method, "run_dir": e["dir"], "sha256": e["sha256"], "n_offload": len(ev),
                     "n_shared": len(sh), "frac_shared": len(sh) / len(ev) if len(ev) else float("nan"),
                     "mean_p_alone": float(ev.loc[~ev["shared"], "power"].mean()),
                     "mean_p_shared": float(sh["power"].mean()) if len(sh) else float("nan")})
        print(f"T-15 A {e['dir']} shared={len(sh)}", flush=True)
    by_method = []
    if events:
        allev = pd.concat(events, ignore_index=True)
        allev.to_csv(out / "t15_a_events.csv", index=False)
        for method, ev in allev.groupby("method", sort=True):
            ev2 = ev.assign(seed=ev["run_dir"] + "#" + ev["seed"].astype(str))  # episode = (run, seed) cluster
            sh = ev2[ev2["shared"]]
            d, lo, hi = audit.power_diff_ci(ev2) if len(sh) and (~ev2["shared"]).any() else (float("nan"),) * 3
            grp = sh.drop_duplicates(["run_dir", "seed", "slot", "uav", "sub"])
            by_method.append({
                "method": method, "n_runs": ev2["run_dir"].nunique(), "n_offload": len(ev2), "n_shared": len(sh),
                "frac_shared": len(sh) / len(ev2), "mean_p_alone": float(ev2.loc[~ev2["shared"], "power"].mean()),
                "mean_p_shared": float(sh["power"].mean()) if len(sh) else float("nan"),
                "diff_shared_minus_alone": d, "ci_lo": lo, "ci_hi": hi,
                "frac_br_below_085": float((sh["br_p"] < 0.85).mean()) if len(sh) else float("nan"),
                "median_br": float(sh["br_p"].median()) if len(sh) else float("nan"),
                "mean_rate_ratio_br": float((sh["rate_br"] / sh["rate"]).mean()) if len(sh) else float("nan"),
                "median_rate_ratio_br": float((sh["rate_br"] / sh["rate"]).median()) if len(sh) else float("nan"),
                "frac_within_005_of_br": float(((sh["power"] - sh["br_p"]).abs() <= 0.05).mean()) if len(sh) else float("nan"),
                "n_shared_groups": len(grp), "frac_groups_order_inversion": float(grp["order_inversion"].mean()) if len(grp) else float("nan"),
                "reading": audit.t15_reading(d, hi, len(sh)) if len(sh) else "too few shared events",
            })
    pd.DataFrame(runs).to_csv(out / "t15_a_runs.csv", index=False)
    pd.DataFrame(by_method).to_csv(out / "t15_a_by_method.csv", index=False)
    summary["part_a"] = {"n_checkpoints": len(uniq), "n_duplicates": len(dups),
                         "readings": {r["method"]: r["reading"] for r in by_method}}
    # Part B (seen): best response on the env geometry
    rows_b = []
    for name, path in (("v1.0", V10), ("v1.2", V12)):
        for f in (1.0, 0.45):
            rows_b.append({"env": name, "bw_frac": f, **audit.geometry_best_response(audit.make_cfg(path, 8), seeds, f)})
    pd.DataFrame(rows_b).to_csv(out / "t15_b_geometry.csv", index=False)
    summary["part_b"] = rows_b
    # Part C (seen): Table 4 sensors
    rows_c = [r for rd in ("R1", "R2") for L in (0.0, 7.0) for r in audit.table4_best_response(audit.make_cfg(V10, 8), rd, L)]
    pd.DataFrame(rows_c).to_csv(out / "t15_c_table4.csv", index=False)
    # Part D (seen): RandomPolicy SIC vs noSIC
    rows_d = []
    for name, path in (("v1.0", V10), ("v1.2", V12)):
        for mode in ("POS", "FOS"):
            for n in args.n_list:
                cfg = audit.make_cfg(path, n)
                sr = {}
                for sic in (True, False):
                    eps = _run_policy(cfg, "RandomPolicy", sic, seeds, mode=mode)
                    sr[sic] = sum(e["n_success"] for e in eps) / sum(e["n_tasks"] for e in eps)
                rows_d.append({"env": name, "mode": mode, "N": n, "success_sic": sr[True], "success_nosic": sr[False],
                               "gap_pp": 100 * (sr[True] - sr[False])})
    pd.DataFrame(rows_d).to_csv(out / "t15_d_random.csv", index=False)
    summary["part_d"] = {"n_rows": len(rows_d)}
    summary["note"] = "Parts B-D seen before registration (descriptive); Part A new. Never used to change an assumption."
    (out / "t15_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, default=str))
    return {"n_unique_checkpoints": len(uniq)}


RUNNERS = {"t6": run_t6, "t7": run_t7, "t9": run_t9, "t11": run_t11, "ta1": run_ta1, "ta2": run_ta2, "ta8": run_ta8,
           "t12": run_t12, "t13": run_t13, "t15": run_t15}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    seeds = list(range(args.seeds_start, args.seeds_start + args.n_seeds))
    if args.n_seeds < 1 or any(s >= TEST_SEED_MIN for s in seeds):
        print("refusing: validation seeds only (< 5000); test seeds are never used here", file=sys.stderr)
        return 2
    out = Path(args.out)
    if out.exists():
        print(f"refusing: {out} already exists (use a new folder)", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    t0, c0 = time.perf_counter(), time.process_time()
    extra = RUNNERS[args.test](args, out, seeds)
    write_manifest(out, args, seeds, time.perf_counter() - t0, time.process_time() - c0, extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
