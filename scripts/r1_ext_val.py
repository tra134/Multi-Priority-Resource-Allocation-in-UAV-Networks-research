"""Validation-seed runs of spec 20.10 (S-G3 selection of V, S-G4 ablation of M3'), seeds 2000-2099 only.

  lyapunov  LyapunovEnergyQueue for the registered V grid (A-92), nominal mode, one instance per environment;
            selection.json by the registered rule; M2 and DecOpportunisticPaced(2, 2) as context, which must reproduce
            the stored rows of results/r1_supp_compare_2026-12-15 exactly (the run stops otherwise).
  ablation  modes nominal, O1, O2, O3. Arms M2, M2+M3', trained variants `unbounded` and `unbounded_no_shield`
            (results/r1_ext_train_2026-12-15, 50 000 episodes), masked variants fix_m ... only_b of the stored M3'
            checkpoints (A-93). No slow loop, default directive. M2 and M2+M3' must reproduce the stored rows.

Descriptive, nothing is tuned, no LLM, no network. Any seed outside 2000-2099 is refused. An existing output folder is
refused. The manifest is written first (completed false); rows are saved per finished job under jobs/.

  python scripts/r1_ext_val.py lyapunov --out results/r1_ext_val_lyapunov_<date>
  python scripts/r1_ext_val.py ablation --out results/r1_ext_val_ablation_<date>
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import r1_analyse as ra
import r1_test as rt

VAL = (2000, 2099)
SEEDS = list(range(VAL[0], VAL[1] + 1))
MODES = ("nominal", "O1", "O2", "O3")
OOD = ("O1", "O2", "O3")
LABEL = "validation seeds 2000-2099, descriptive, not a test result"
STORED = ROOT / "results/r1_supp_compare_2026-12-15/per_episode.csv"
TRAIN_DIR = ROOT / "results/r1_ext_train_2026-12-15"
TRAIN_EPISODES = 50_000
M2, M3, PACED = "M2", "M2+M3'", "DecOppPaced"

# S-G3 (spec 20.10, A-92)
V_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
WS_THRESHOLD = 0.4445702080601491  # rule of 19.7b for M2
SELECT_TOL = 1e-12

# S-G4 (spec 20.10, A-93): (m, k, b) components that stay active
TRAINED = ("unbounded", "unbounded_no_shield")
MASKS = {"fix_m": (False, True, True), "fix_k": (True, False, True), "fix_b": (True, True, False),
         "only_m": (True, False, False), "only_k": (False, True, False), "only_b": (False, False, True)}
ABLATION_ARMS = (M2, M3, *TRAINED, *MASKS)
FLAG_PP, FLAG_TOL = 1.0, 1e-9  # registered reading: >= +1.0 pp and CI lower bound > 0
DIFF_KEYS = ("ws_nominal", "success_E_nominal", "ws_ood", "success_E_ood", "window_success_E_ood")


class ReproductionError(RuntimeError):
    """A re-run row differs from the stored row it must reproduce exactly."""


def check_seeds(seeds) -> list[int]:
    s = [int(x) for x in seeds]
    if not s or s != sorted(set(s)) or s[0] < VAL[0] or s[-1] > VAL[1]:
        raise ValueError("only unique, ascending validation seeds 2000-2099 are allowed (spec 20.10)")
    return s


# ------------------------------------------------------------------------------------------------ S-G3 selection
def lyap_arm(v) -> str:
    return f"Lyapunov(V={float(v):g})"


def grid_means(per, grid=V_GRID) -> list[dict]:
    """Nominal mean ws and success_E per V, in the listed order."""
    out = []
    for v in grid:
        g = per[(per["arm"] == lyap_arm(v)) & (per["mode"] == "nominal")]
        out.append({"V": float(v), "ws": float(g["ws"].mean()), "success_E": float(g["success_E"].mean())})
    return out


def select_v(grid) -> dict:
    """Rule of 19.7b: among V with ws >= threshold the highest success_E, otherwise the highest ws; ties to the first listed."""
    qual = [g for g in grid if g["ws"] >= WS_THRESHOLD - SELECT_TOL]
    key, pool = ("success_E", qual) if qual else ("ws", list(grid))
    best = pool[0]
    for g in pool[1:]:
        if g[key] > best[key]:  # strict: a tie keeps the earlier one
            best = g
    return {"V": best["V"], "fallback": not qual, "criterion": key, "qualifying": [g["V"] for g in qual],
            "threshold": WS_THRESHOLD, "tolerance": SELECT_TOL, "grid": list(grid)}


# ------------------------------------------------------------------------------------------------ S-G4 flag, report
def contribution_flag(stat) -> str:
    ok = stat["mean"] >= FLAG_PP / 100.0 - FLAG_TOL and stat["ci_lo"] > 0
    return "contributes" if ok else "no contribution shown"


def _diffs(per, a, b, modes) -> dict:
    d, ood = {}, [m for m in modes if m in OOD]
    if "nominal" in modes:
        for c in ("ws", "success_E"):
            d[f"{c}_nominal"] = ra._diff(per, a, b, c, ["nominal"], False)
    if ood:
        for c in ("ws", "success_E"):
            d[f"{c}_ood"] = ra._diff(per, a, b, c, ood, False)
        d["window_success_E_ood"] = ra._diff(per, a, b, "window_success_E", ood)
    return d


def ablation_report(per, modes, counters=None) -> dict:
    variants = [a for a in per["arm"].unique() if a not in (M2, M3)]
    rep = {}
    for v in variants:
        r = {"m3_minus_variant": _diffs(per, M3, v, modes), "variant_minus_m2": _diffs(per, v, M2, modes)}
        r["flag"] = contribution_flag(r["m3_minus_variant"]["ws_nominal"]) if "ws_nominal" in r["m3_minus_variant"] else None
        rep[v] = r
    n_diff = sum(len(r["m3_minus_variant"]) + len(r["variant_minus_m2"]) for r in rep.values())
    out = {"label": LABEL, "n_variants": len(rep), "n_comparisons": n_diff,
           "n_flag_comparisons": sum(r["flag"] is not None for r in rep.values()),
           "flag_rule": {"statistic": "M2+M3' minus variant, nominal ws", "threshold_pp": FLAG_PP, "tolerance": FLAG_TOL,
                         "ci": "lower bound > 0, bootstrap of f3_analyse (10 000, seed 0)"},
           "variants": rep, "means": _means(per)}
    if counters is not None:
        out["counters"] = sum_counters(counters)
    return out


def _means(per) -> dict:
    return {a: {m: {c: (None if not np.isfinite(g[c].mean()) else float(g[c].mean()))
                    for c in ("ws", "success_E", "window_success_E")} for m, g in x.groupby("mode")}
            for a, x in per.groupby("arm")}


def sum_counters(c) -> dict:
    cols = ["n_actions", "n_shield_changed", "n_above_cap"]
    return {str(a): {k: int(v) for k, v in g[cols].sum().items()} for a, g in c.groupby("arm")}


# ------------------------------------------------------------------------------------------------ reproduction
def check_reproduction(rows, stored) -> None:
    """Every (arm, mode, checkpoint, seed) of `rows` must exist in `stored` with identical metric values (NaN = NaN)."""
    key = ["arm", "mode", "checkpoint", "seed"]
    cols = list(rt.COLUMNS[4:])
    a = rows.set_index(key)[cols].sort_index()
    if not a.index.is_unique:
        raise ReproductionError("duplicate rows")
    b = stored.set_index(key)[cols].sort_index()
    missing = a.index.difference(b.index)
    if len(missing):
        raise ReproductionError(f"{len(missing)} rows are not in the stored file, first {missing[0]}")
    b = b.loc[a.index]
    x, y = a.to_numpy(float), b.to_numpy(float)
    same = (x == y) | (np.isnan(x) & np.isnan(y))
    if not same.all():
        i, j = np.argwhere(~same)[0]
        raise ReproductionError(f"row {a.index[i]} column {cols[j]}: {x[i, j]!r} differs from stored {y[i, j]!r}")


# ------------------------------------------------------------------------------------------------ checkpoints
def check_trained(variant, train_dir=TRAIN_DIR) -> list[str]:
    """The three runs of a trained variant: final.pt and manifest.json present and final.pt at 50 000 episodes."""
    import torch

    train_dir, runs = Path(train_dir), []
    for i in range(3):
        d = train_dir / f"{variant}_seed{i}"
        for f in ("final.pt", "manifest.json"):
            if not (d / f).is_file():
                raise FileNotFoundError(f"missing {d / f}")
        ep = torch.load(d / "final.pt", weights_only=False, map_location="cpu").get("episode")
        if ep != TRAIN_EPISODES:
            raise ValueError(f"{d / 'final.pt'} is at episode {ep}, not {TRAIN_EPISODES} (training not finished)")
        runs.append(_rel(d))
    return runs


def _rel(p) -> str:
    p = Path(p)
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def plan_jobs(arms, modes, train_dir=TRAIN_DIR) -> list[tuple[str, str, str]]:
    jobs = []
    for arm in arms:
        if arm == M2:
            cks = ["-"]
        elif arm == M3 or arm in MASKS:
            cks = list(rt.M3_RUNS)
        elif arm in TRAINED:
            cks = [_rel(Path(train_dir) / f"{arm}_seed{i}") for i in range(3)]
        else:
            raise ValueError(f"unknown arm {arm!r}")
        jobs += [(arm, m, c) for m in modes for c in cks]
    return jobs


# ------------------------------------------------------------------------------------------------ run scaffolding
def _sha(p) -> str:
    return rt._sha(p)


def _start(out, seeds, modes, extra, inputs, checkpoints):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"output directory exists: {out}")
    import torch

    porcelain = rt._git(["status", "--porcelain"]).splitlines()
    man = {"label": LABEL, "llm_client": "none", "git_commit": rt._git(["rev-parse", "HEAD"]).strip(),
           "git_dirty": bool(porcelain), "git_status_porcelain": porcelain, "seeds": seeds, "modes": list(modes),
           "inputs_sha256": {_rel(p): _sha(p) for p in inputs}, "checkpoints_sha256": {c: _sha(ROOT / c / "final.pt")
                                                                                       for c in checkpoints},
           "script_sha256": _sha(Path(__file__).resolve()),
           "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
           "timestamp": datetime.now(UTC).isoformat(), "completed": False, **extra}
    out.mkdir(parents=True)
    (out / "jobs").mkdir()
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    return man


def _finish(out, man) -> None:
    man.update(completed=True, finished=datetime.now(UTC).isoformat())
    (Path(out) / "manifest.json").write_text(json.dumps(man, indent=2))


def _save_job(out, idx, rows, extra=None) -> None:
    arm, mode, ck = rows["arm"].iloc[0], rows["mode"].iloc[0], rows["checkpoint"].iloc[0]
    name = re.sub(r"[^A-Za-z0-9_.=-]+", "_", f"{idx:03d}_{arm}_{mode}_{Path(str(ck)).name}")
    rows.to_csv(Path(out) / "jobs" / f"{name}.csv", index=False)
    if extra is not None:
        (Path(out) / "jobs" / f"{name}.json").write_text(json.dumps(extra))


def _frame(rows, arm, mode, ck) -> pd.DataFrame:
    return pd.DataFrame([rt.normalise(r, arm, mode, ck) for r in rows], columns=list(rt.COLUMNS))


def _common_checks() -> None:
    rt.rb._check_config()
    rt.rb._check_m2_selection()
    missing = [c for c in rt.M3_RUNS if not (ROOT / c / "final.pt").is_file()]
    if missing:
        raise FileNotFoundError(f"missing final.pt: {missing}")


def _inputs(stored) -> list[Path]:
    return [Path(stored), rt.rb.CONFIG, rt.rb.f3.SEL / "heuristic" / "selection_heuristic.json",
            *(ROOT / f for f in ("scripts/r1_test.py", "scripts/r1_supplement.py", "scripts/r1_analyse.py",
                                 "src/uavmec/agents/res_ablation.py", "src/uavmec/baselines/lyapunov.py",
                                 "src/uavmec/agents/residual_m2.py"))]


def _context_rows(arm, mode, seeds) -> pd.DataFrame:
    if arm == M2:
        rows = rt.rb.default_runner("M2", mode, seeds, None)
    else:
        rows = rt.rb.f3.run_reference(PACED, mode, seeds)
    return _frame(rows, arm, mode, "-")


# ------------------------------------------------------------------------------------------------ S-G3
def _lyap_rows(v, mode, seeds) -> pd.DataFrame:
    """Episode loop as f3_test._heuristic_rows, with one LyapunovEnergyQueue instance for this env only."""
    from e3_test import _episode_metrics

    from uavmec.baselines.lyapunov import LyapunovEnergyQueue

    f3 = rt.rb.f3
    env, pol, rows = f3.guard_test_env(f3.make_env(mode), mode), LyapunovEnergyQueue(v), []
    for s in seeds:
        obs, info = env.reset(seed=s)
        win, rng, outs = info.get("ood"), np.random.default_rng(s), []
        while True:
            obs, _r, _t, tr, inf = env.step(pol.act(env, obs, rng))
            outs.append(inf["outcomes"])
            if tr:
                break
        rows.append({"seed": s, "violations": 0, "reserved_violations": 0,
                     **_episode_metrics(outs, win, env.cfg.class_weights)})
    return _frame(rows, lyap_arm(v), mode, "-")


def lyapunov(out, seeds=SEEDS, stored=STORED) -> dict:
    seeds, out = check_seeds(seeds), Path(out)
    if out.exists():
        raise FileExistsError(f"output directory exists: {out}")
    _common_checks()
    if not Path(stored).is_file():
        raise FileNotFoundError(f"stored rows not found: {stored}")
    st = pd.read_csv(stored)
    man = _start(out, seeds, ("nominal",), {"arms": [PACED, M2, *map(lyap_arm, V_GRID)], "v_grid": list(V_GRID),
                                            "ws_threshold": WS_THRESHOLD, "select_tolerance": SELECT_TOL,
                                            "stored_rows": _rel(stored)}, _inputs(stored), ())
    parts = []
    for i, arm in enumerate((M2, PACED)):  # context first: a mismatch stops the run before any Lyapunov job
        df = _context_rows(arm, "nominal", seeds)
        check_reproduction(df, st)
        _save_job(out, i, df)
        parts.append(df)
    for i, v in enumerate(V_GRID, start=2):
        df = _lyap_rows(v, "nominal", seeds)
        _save_job(out, i, df)
        parts.append(df)
    per = pd.concat(parts, ignore_index=True)
    per.to_csv(out / "per_episode.csv", index=False)
    sel = select_v(grid_means(per))
    sel["n_seeds"] = len(seeds)
    (out / "selection.json").write_text(json.dumps(sel, indent=2))
    report = {"label": LABEL, "selection": sel, "means": _means(per)}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    _finish(out, man)
    return report


# ------------------------------------------------------------------------------------------------ S-G4
def _build_learner(arm, run, env):
    """Trained variant: the learner of its own manifest. Masked variant: the stored M3' checkpoint through PDResAblation."""
    import e2_tune as e2
    import torch

    if arm in TRAINED:
        return e2._learner(str(ROOT / run), env)[0]
    from uavmec.agents.factory import make_learner

    man = json.loads((ROOT / run / "manifest.json").read_text())
    ca, tc = man["cli_args"], dict(man["train_config"])
    sec = {**tc["res_gru"], "bounded": True, "shield": True, "active": [True, True, True]}
    lrn = make_learner("res_abl", env, {**tc, "res_abl": sec}, ca["mode"] == "FOS", int(ca["seed"]))
    lrn.load_state_dict(torch.load(ROOT / run / "final.pt", weights_only=False)["learner"])
    lrn.set_active(list(MASKS[arm]))
    return lrn


def check_no_slow_loop(rows, arm) -> None:
    """S-G4 has no slow loop: any trigger, call or directive slot stops the run."""
    if any(r[k] for r in rows for k in ("n_triggers", "n_calls", "n_directive_slots")):
        raise RuntimeError(f"the slow loop acted in arm {arm!r}")


def _variant_rows(arm, mode, seeds, run):
    """Per-episode rows of one variant job (default directive, trigger that cannot fire, as arm M2+M3') and its counters."""
    from uavmec.agents import residual_m2 as r
    from uavmec.control import m4

    f3 = rt.rb.f3
    env = f3.guard_test_env(f3.make_env(mode), mode)
    lrn = _build_learner(arm, run, env)
    pol = lrn.policy
    pol.n_actions = pol.n_shield_changed = pol.n_above_cap = 0  # counters reset per job
    trig, rule = m4.HybridTrigger(1e9, 1e9, 1e9, inert=("u", "v", "k")), r.rule_from_config(0)
    rows, _slots = r.run_m4v2_episodes(env, lrn, list(seeds), trig, rule, rule)
    check_no_slow_loop(rows, arm)
    counters = {"n_actions": int(pol.n_actions), "n_shield_changed": int(pol.n_shield_changed),
                "n_above_cap": int(pol.n_above_cap)}
    return rows, counters


def _run_job(arm, mode, ck, seeds, fail_arm=None):
    """One independent job: (per-episode frame, counters or None). Used in-process and in the worker processes."""
    seeds = check_seeds(seeds)  # the seed guard also holds in a child process
    if fail_arm is not None and arm == fail_arm:
        raise RuntimeError(f"injected failure in arm {arm!r}")
    if arm == M2:
        return _context_rows(M2, mode, seeds), None
    if arm == M3:
        return _frame(rt._residual_rows(M3, mode, seeds, ck, rt.THRESHOLDS, 0, ROOT), arm, mode, ck), None
    rows, cnt = _variant_rows(arm, mode, seeds, ck)
    return _frame(rows, arm, mode, ck), {"arm": arm, "mode": mode, "checkpoint": ck, **cnt}


def _worker_init() -> None:
    import os

    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    import torch

    torch.set_num_threads(1)


def _worker(idx, arm, mode, ck, seeds, fail_arm):
    """Entry point of a child process (the module is imported there by name, scripts/ is on the inherited sys.path)."""
    df, extra = _run_job(arm, mode, ck, seeds, fail_arm)
    return idx, df, extra


def _register_module() -> None:
    """Tests load this file by path without registering it; spawn pickles functions by module name, so register it."""
    if __name__ not in sys.modules:
        import types

        me = types.ModuleType(__name__)
        me.__dict__.update(globals())  # same function objects, so pickle's identity check passes
        sys.modules[__name__] = me


def _run_jobs(out, jobs, seeds, stored, workers, fail_arm=None) -> dict:
    """Run all jobs, M2 and M2+M3' first (reproduction check; a mismatch stops the run before any variant starts).
    Returns {job index: (frame, counters)}. Any failure cancels the pending jobs and is re-raised."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    phases = [[i for i, j in enumerate(jobs) if j[0] in (M2, M3)], [i for i, j in enumerate(jobs) if j[0] not in (M2, M3)]]
    results = {}

    def handle(i, df, extra):
        if jobs[i][0] in (M2, M3):
            check_reproduction(df, stored)
        _save_job(out, i, df, extra)
        results[i] = (df, extra)

    if workers <= 1:
        for idxs in phases:
            for i in idxs:
                arm, mode, ck = jobs[i]
                df, extra = _run_job(arm, mode, ck, seeds, fail_arm)
                handle(i, df, extra)
        return results
    _register_module()
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_worker_init) as ex:
        try:
            for idxs in phases:
                futs = [ex.submit(_worker, i, *jobs[i], seeds, fail_arm) for i in idxs]
                for f in as_completed(futs):
                    handle(*f.result())
        except BaseException:
            ex.shutdown(wait=True, cancel_futures=True)
            raise
    return results


def ablation(out, seeds=SEEDS, modes=MODES, arms=ABLATION_ARMS, train_dir=TRAIN_DIR, stored=STORED, workers=1,
             _fail_arm=None) -> dict:
    seeds, out, modes, arms = check_seeds(seeds), Path(out), tuple(modes), tuple(arms)
    workers = int(workers)
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if out.exists():
        raise FileExistsError(f"output directory exists: {out}")
    if not modes or any(m not in MODES for m in modes):
        raise ValueError(f"modes must be a non-empty subset of {MODES}")
    if any(a not in ABLATION_ARMS for a in arms) or M2 not in arms or M3 not in arms:
        raise ValueError(f"arms must be a subset of {ABLATION_ARMS} containing {M2} and {M3}")
    _common_checks()
    if not Path(stored).is_file():
        raise FileNotFoundError(f"stored rows not found: {stored}")
    for a in arms:  # every checkpoint is checked before any output exists
        if a in TRAINED:
            check_trained(a, train_dir)
    jobs = plan_jobs(arms, modes, train_dir)
    cks = sorted({c for a, _m, c in jobs if c != "-"})
    st = pd.read_csv(stored)
    man = _start(out, seeds, modes, {"arms": list(arms), "n_jobs": len(jobs), "stored_rows": _rel(stored),
                                     "train_episodes": TRAIN_EPISODES, "flag_rule": [FLAG_PP, FLAG_TOL],
                                     "workers": workers},
                 _inputs(stored), cks)
    results = _run_jobs(out, jobs, seeds, st, workers, _fail_arm)
    parts = [results[i][0] for i in range(len(jobs))]  # job order, not completion order
    counters = [results[i][1] for i in range(len(jobs)) if results[i][1] is not None]
    per = pd.concat(parts, ignore_index=True)
    cdf = pd.DataFrame(counters, columns=["arm", "mode", "checkpoint", "n_actions", "n_shield_changed", "n_above_cap"])
    cdf.to_csv(out / "counters.csv", index=False)
    report = ablation_report(per, modes, cdf if len(cdf) else None)
    per.to_csv(out / "per_episode.csv", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    _finish(out, man)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Validation-seed runs of spec 20.10 (S-G3 and S-G4), seeds 2000-2099")
    ap.add_argument("what", choices=("lyapunov", "ablation"))
    ap.add_argument("--out", required=True, help="new output directory")
    ap.add_argument("--workers", type=int, default=1, help="ablation only: number of worker processes (default 1)")
    a = ap.parse_args(argv)
    if a.what == "ablation":
        rep = ablation(a.out, workers=a.workers)
    else:
        rep = lyapunov(a.out)
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
