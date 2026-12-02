"""Re-selection of the non-API slow-loop configurations on the GRU fast loop (docs/lin2025_spec.md 19.7b).

Sub-commands (each writes a NEW, empty-or-absent folder --out; nothing is ever overwritten):
  heuristic  DecOpportunisticPacedPrio grid (12), run as in E2 (no checkpoint); determinism control against
             results/e2_heuristic_grid_2026-12-01/grid.csv (equal to 1e-12, otherwise exit 1 after writing the files).
  pd         PD arbiter grid (12) on each GRU checkpoint, as E2 (`run_episodes` + SlowLoop("pd")), A-62.
  rule       Rule arbiter grid (12) on each GRU checkpoint, as arm A1 (`run_m4_episodes`, hybrid trigger from
             --thresholds, one continuous run per (configuration, checkpoint)), A-61.
Per method: per_episode.csv, grid.csv, selection_<method>.json, manifest.json. Selection = `select_e3` against
WS_fast read from results/f2_eval_2026-12-02/gates.json (ws_gru_mean), threshold WS_fast - 0.01 (A-60).
Seeds: validation 2000-2099 only; info.get("ood") must be None on every reset. No LLM, no network (llm_client "none").
Example: python scripts/f3_reselect.py rule --out DIR --thresholds results/m4_thresholds_2026-12-02_frozen/thresholds.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import e2_tune as e2

from uavmec.control import m4
from uavmec.control.arbiter import RuleArbiter

GRIDS = {"heuristic": e2.HEUR_GRID, "pd": e2.PD_GRID, "rule": e2.RULE_GRID}
select_e3, WS_MARGIN, EPS_E = e2.select_e3, e2.WS_MARGIN, e2.EPS_E
_E2_ENV = e2._env  # the unguarded E2 env factory; e2._env is swapped for make_env only while an e2 job runs
VAL = (2000, 2099)
DEFAULT_RUNS = [f"results/f2_runs_2026-12-02/fast_loop_gru_seed{i}" for i in range(3)]
GATES = "results/f2_eval_2026-12-02/gates.json"
A0_DIR = "results/f2_eval_2026-12-02"
HEUR_CONTROL = "results/e2_heuristic_grid_2026-12-01/grid.csv"
CONTROL_TOL = 1e-12
N_BOOT, BOOT_SEED = 10000, 0
SEL_RULE = "spec 18.9 / 19.7b: highest mean success_E among mean WS >= WS_fast - 1 pp; else highest WS; ties first listed"


# ------------------------------------------------------------------------------------------------ guards
def check_seeds(start: int, n: int) -> list[int]:
    """Validation seeds 2000-2099 only (19.7b); anything else raises ValueError (incl. 8000-8099)."""
    return m4.validation_seeds(start, n)


def guard_env(env):
    """Refuse an env with an OOD scenario on; make every reset assert info.get("ood") is None and a seed in 2000-2099."""
    if getattr(env.cfg, "ood_scenario", None) is not None:
        raise RuntimeError("refusing an OOD config (19.7b: nominal validation only)")
    orig = env.reset

    def reset(*args, seed=None, **kw):
        if seed is None or not VAL[0] <= int(seed) <= VAL[1]:
            raise ValueError(f"seed {seed} outside validation {VAL[0]}-{VAL[1]}")
        out = orig(*args, seed=seed, **kw)
        if out[1].get("ood") is not None:
            raise RuntimeError(f"info['ood'] is set at seed {seed}: OOD data is refused in 19.7b")
        return out

    env.reset = reset
    return env


def make_env():
    return guard_env(_E2_ENV())


def _abs(run) -> Path:
    p = Path(run)
    return p if p.is_absolute() else ROOT / p


def norm_run(run) -> str:
    p = Path(run)
    if p.is_absolute():
        try:
            return p.relative_to(ROOT).as_posix()
        except ValueError:
            return str(p)
    return p.as_posix()


def _sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_thresholds_manifest(path, runs, allow_dirty: bool = False) -> dict:
    """Refuse a thresholds.json built on a dirty tree (unless allow_dirty, smoke only), on other seeds/mode, or whose
    checkpoints (keys and final.pt sha256) do not match `runs`. Content validation is m4.load_thresholds' job."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"cannot read thresholds file {path}: {e}") from e
    if not isinstance(doc, dict):
        raise ValueError("thresholds file is not a JSON object")  # noqa: TRY004
    man = doc.get("manifest")
    if doc.get("schema") != m4.THRESHOLDS_SCHEMA or not isinstance(man, dict):
        raise ValueError(f"thresholds file has no schema {m4.THRESHOLDS_SCHEMA} / manifest")
    if man.get("git_dirty") is not False and not allow_dirty:
        raise ValueError(f"thresholds manifest git_dirty is {man.get('git_dirty')!r}, not false: refusing")
    if man.get("llm_client") not in (None, "none"):
        raise ValueError("thresholds manifest llm_client is not none")
    sd = man.get("seeds")
    if not (isinstance(sd, list) and len(sd) == 2 and VAL[0] <= sd[0] <= sd[1] <= VAL[1]) or man.get("mode") not in (
            None, "nominal"):
        raise ValueError(f"thresholds manifest seeds/mode are not nominal validation {VAL}: {sd} {man.get('mode')}")
    for key, path_ in (("m4_py_sha256", ROOT / "src" / "uavmec" / "control" / "m4.py"),
                       ("env_config_sha256", e2.CONFIG)):
        if man.get(key) != _sha_file(path_):
            raise ValueError(f"thresholds manifest {key} differs from the current {path_.name}: thresholds are stale")
    cps = man.get("checkpoints")
    keys = [norm_run(r) for r in runs]
    if not isinstance(cps, dict) or set(cps) != set(keys):
        raise ValueError(f"thresholds checkpoints {sorted(cps or [])} do not match the runs {sorted(keys)}")
    for r, k in zip(runs, keys, strict=True):
        if cps[k].get("final_pt_sha256") != _sha_file(_abs(r) / "final.pt"):
            raise ValueError(f"final.pt sha256 of {k} differs from the thresholds manifest")
    entries = doc.get("checkpoints")
    if not isinstance(entries, dict) or any(
            not isinstance(entries.get(k), dict) or entries[k].get("W") != m4.W_DEFAULT for k in keys):
        raise ValueError(f"thresholds entries must exist for every checkpoint with W == {m4.W_DEFAULT}")
    return {"path": str(path), "sha256": _sha_file(path), "git_dirty": man.get("git_dirty"),
            "git_commit": man.get("git_commit"), "manifest_seeds": sd}


# ------------------------------------------------------------------------------------------------ one rule object
def build_rule(conf: dict) -> RuleArbiter:
    """The rule of a RULE_GRID configuration: a_E 2.5 (directive default), ttl 3, class_first False (EDF)."""
    return RuleArbiter(conf["a_I"], conf["a_N"], int(conf["r"]), class_first=False)


def wire_rule(rule: RuleArbiter, client=None) -> dict:
    """19.7b: ONE rule object feeds the arbiter (A1), the fallback and the A2 prompt reference (reference=None, so the
    prompt's caps, the (g) estimates and the fallback all come from `rule`). `client` is never created here."""
    return {"arbiter": rule, "fallback": rule, "llm": m4.M4LLMArbiter(client, rule, reference=None)}


# ------------------------------------------------------------------------------------------------ jobs
def run_job(job):
    """One (kind, config, run) evaluation over the seeds -> (rows, slots). heuristic/pd go through e2_tune._job
    (the E2 code path) with a guarded env; rule goes through m4.run_m4_episodes."""
    kind, conf, run, seeds, extra = job
    if kind == "rule":
        env = make_env()
        lrn, algo = e2._learner(str(_abs(run)), env)
        trig = m4.trigger_from_thresholds(extra["thresholds"], norm_run(run))
        w = wire_rule(build_rule(conf))
        rows, slots = m4.run_m4_episodes(env, lrn, seeds, trig, arbiter=w["arbiter"], fallback=w["fallback"])
        for r in rows:
            r.update(run=norm_run(run), algo=algo)
        return rows, slots
    old = e2._env
    e2._env = make_env
    try:
        rows, slots = e2._job((kind, conf, None if run is None else str(_abs(run)), seeds, {}))
    finally:
        e2._env = old
    for r in rows:
        r["run"] = norm_run(run) if run is not None else "none"
    return rows, slots


def _map(jobs, workers):
    if workers > 1:
        with mp.get_context("spawn").Pool(workers, initializer=e2._init_worker) as pool:
            return pool.map(run_job, jobs, chunksize=1)
    return [run_job(j) for j in jobs]


# ------------------------------------------------------------------------------------------------ means, selection
def read_ws_fast(gates) -> tuple[float, float]:
    ref = float(json.loads(Path(gates).read_text())["ws_gru_mean"])
    return ref, ref - WS_MARGIN


def aggregate(per: pd.DataFrame, grid: list) -> pd.DataFrame:
    """Pandas groupby means over all (checkpoint, episode) rows, NaN skipped (as e2_tune._grid)."""
    g = per.groupby("config").agg(ws=("ws", "mean"), miss_E=("miss_E", "mean"), success_E=("success_E", "mean"),
                                  success_I=("success_I", "mean"), success_N=("success_N", "mean")).reset_index()
    for col in ("violations", "reserved_violations"):
        if col in per:
            g[col] = per.groupby("config")[col].sum().values
    for col in ("n_triggers", "n_directive_slots"):
        if col in per:
            g[col] = per.groupby("config")[col].mean().values  # per cycle (one episode = one cycle)
    for k in grid[0]:
        g[k] = [grid[i][k] for i in g.config]
    return g


def paired_bootstrap(x) -> dict:
    """Mean and 95% percentile bootstrap CI of the paired differences x (NaN pairs dropped); 10 000 resamples,
    default_rng(0), joint episode-index resampling as results/f2_eval_2026-12-02/aggregate.py."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    out = {"n": len(x), "B": N_BOOT, "rng_seed": BOOT_SEED, "method": "paired percentile 95%"}
    if len(x) == 0:
        return {**out, "mean": None, "ci95": [None, None]}
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(x), size=(N_BOOT, len(x)))
    m = x[idx].mean(1)
    return {**out, "mean": float(x.mean()), "ci95": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]}


def load_a0(eval_dir, runs, root=ROOT) -> dict:
    """A0 per-episode values (per-episode mean over the checkpoints), checked against the checkpoint sha256."""
    frames = []
    for r in runs:
        ev = json.loads((Path(eval_dir) / f"eval_{Path(r).name}.json").read_text())
        if ev["final_pt_sha256"] != _sha_file(_abs(r) / "final.pt"):
            raise ValueError(f"A0 eval of {r} was made with another final.pt")
        frames.append(pd.DataFrame(ev["episodes"], columns=["seed", "ws", "success_E"]).astype(float))
    a = pd.concat(frames).groupby("seed").mean()
    a.index = a.index.astype(int)
    return {"ws": a["ws"], "success_E": a["success_E"]}


def paired_vs_a0(per: pd.DataFrame, a0: dict) -> dict:
    """Per configuration: paired difference (config - A0) in ws and success_E, per-episode mean over checkpoints."""
    res = {}
    for c, d in per.groupby("config"):
        m = d.groupby("seed")[["ws", "success_E"]].mean()
        res[int(c)] = {k: paired_bootstrap(m[k].to_numpy() - a0[k].reindex(m.index).to_numpy())
                       for k in ("ws", "success_E")}
    return res


def _clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, np.generic):
        return _clean(v.item())
    return v


def build_selection(method: str, g: pd.DataFrame, grid: list, ws_fast: float, extra: dict) -> dict:
    assert len(grid) == len(g)
    thr = ws_fast - WS_MARGIN
    i = select_e3(g, ws_fast)
    qual = [int(c) for c, w in zip(g.config, g.ws, strict=True) if w >= thr - 1e-12]
    paired = extra.get("paired", {})
    rows = []
    for r in g.to_dict("records"):
        row = {k: _clean(v) for k, v in r.items()}
        if row["config"] in paired:
            row["paired_vs_A0"] = paired[row["config"]]
        rows.append(row)
    doc = {"method": method, "ws_fast": ws_fast, "margin": WS_MARGIN, "threshold": thr, "qualifying": qual,
           "choice": {**rows[i], "qualified": int(g.config[i]) in qual}, "rule": SEL_RULE, "rows": rows}
    doc.update({k: v for k, v in extra.items() if k != "paired"})
    return doc


def heuristic_control(g: pd.DataFrame, path) -> dict:
    """Determinism control (A-63): recomputed grid equal to the stored one to 1e-12 (NaN positions must agree).
    A NaN-position mismatch fails the control and is flagged in `nan_mismatch`; max_abs_diff stays finite (over the
    comparable entries) so the result is always JSON-serialisable."""
    ref = pd.read_csv(path).set_index("config")
    new = g.set_index("config")
    cols = [c for c in ref.columns if c in new.columns]
    diffs, nan_mismatch = [], False
    for c in cols:
        a, b = new[c].to_numpy(float), ref.loc[new.index, c].to_numpy(float)
        nan_mismatch |= bool((np.isnan(a) != np.isnan(b)).any())
        ok = ~(np.isnan(a) | np.isnan(b))
        diffs.append(float(np.abs(a[ok] - b[ok]).max()) if ok.any() else 0.0)
    mx = max(diffs) if diffs else 0.0
    return {"passed": bool(mx <= CONTROL_TOL and not nan_mismatch and cols), "max_abs_diff": mx,
            "nan_mismatch": nan_mismatch, "tolerance": CONTROL_TOL, "columns": cols,
            "configs": [int(c) for c in new.index], "reference": str(path), "sha256": _sha_file(path)}


# ------------------------------------------------------------------------------------------------ manifest
def _git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def build_manifest(method, seeds, runs, thresholds, workers, configs, started, **extra) -> dict:
    import torch

    man = {"method": method, "git_commit": _git("rev-parse", "HEAD"),
           "git_dirty_tracked": bool(_git("status", "--porcelain", "--untracked-files=no")),
           "git_status_porcelain": _git("status", "--porcelain").splitlines(), "timestamp": started,
           "seeds": [seeds[0], seeds[-1]], "n_seeds": len(seeds), "mode": "nominal", "configs": list(configs),
           "full_validation": bool(list(seeds) == list(range(VAL[0], VAL[1] + 1)) and len(configs) == 12
                                   and (method == "heuristic" or sorted(norm_run(r) for r in runs or [])
                                        == sorted(DEFAULT_RUNS))),
           "runs": [norm_run(r) for r in runs or []],
           "checkpoint_sha256": {norm_run(r): _sha_file(_abs(r) / "final.pt") for r in runs or []},
           "thresholds": thresholds, "thresholds_sha256": thresholds["sha256"] if thresholds else None,
           "script_sha256": _sha_file(Path(__file__)), "e2_tune_sha256": _sha_file(ROOT / "scripts" / "e2_tune.py"),
           "env_config": str(e2.CONFIG.relative_to(ROOT)), "env_config_sha256": _sha_file(e2.CONFIG),
           "torch_version": torch.__version__, "numpy_version": np.__version__, "llm_client": "none",
           "workers": workers, "e2_grid": GRIDS[method]}
    man.update(extra)
    return man


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method", choices=["heuristic", "pd", "rule"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS, help="GRU run folders (pd, rule)")
    ap.add_argument("--thresholds", default=None, help="rule: thresholds.json of scripts/m4_thresholds.py (required)")
    ap.add_argument("--allow-dirty-thresholds", action="store_true", help="smoke only; refused with 100 seeds")
    ap.add_argument("--seeds-start", type=int, default=VAL[0])
    ap.add_argument("--n-seeds", type=int, default=VAL[1] - VAL[0] + 1)
    ap.add_argument("--configs", nargs="*", type=int, default=None, help="subset of grid indices (smoke)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--gates", default=str(ROOT / GATES))
    ap.add_argument("--a0-dir", default=str(ROOT / A0_DIR))
    ap.add_argument("--heuristic-control", default=str(ROOT / HEUR_CONTROL))
    a = ap.parse_args(argv)

    def refuse(msg):
        print(f"refusing: {msg}", file=sys.stderr)
        return 2

    try:
        seeds = check_seeds(a.seeds_start, a.n_seeds)
    except ValueError as e:
        return refuse(e)
    out = Path(a.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        return refuse(f"{out} exists and is not an empty folder")
    grid = GRIDS[a.method]
    configs = list(range(12)) if a.configs is None else list(a.configs)
    if not configs or any(c < 0 or c >= 12 for c in configs) or len(set(configs)) != len(configs):
        return refuse(f"--configs must be distinct indices in 0..11, got {configs}")
    if a.allow_dirty_thresholds and len(seeds) >= VAL[1] - VAL[0] + 1:
        return refuse("--allow-dirty-thresholds is for smoke runs only and is refused with the full 100 seeds")
    runs = None if a.method == "heuristic" else [norm_run(r) for r in a.runs]
    if runs is not None and len(seeds) == VAL[1] - VAL[0] + 1 and sorted(runs) != sorted(DEFAULT_RUNS):
        return refuse("a run subset is for smoke only; the 100-seed run needs the 3 GRU checkpoints (A0 uses all 3)")
    thr = None
    if a.method == "rule" and not a.thresholds:
        return refuse("rule needs --thresholds (the frozen thresholds.json)")
    if runs is not None:
        miss = [r for r in runs if not (_abs(r) / "final.pt").exists()]
        if miss or not runs:
            return refuse(f"final.pt missing for {miss or 'any run'}")
    if a.method == "rule":
        try:
            thr = check_thresholds_manifest(a.thresholds, runs, allow_dirty=a.allow_dirty_thresholds)
        except ValueError as e:
            return refuse(e)
    try:
        ws_fast, _ = read_ws_fast(a.gates)
        a0 = load_a0(a.a0_dir, DEFAULT_RUNS, ROOT)
    except (OSError, KeyError, ValueError) as e:
        return refuse(f"cannot read the A0 reference: {e}")
    if not set(seeds) <= set(a0["ws"].index):
        return refuse("A0 per-episode values do not cover the seeds")

    started = datetime.now(timezone.utc).isoformat()
    out.mkdir(parents=True, exist_ok=True)
    extra = {"thresholds": a.thresholds} if a.method == "rule" else {}
    jobs = [(a.method, grid[c], r, seeds, extra) for c in configs for r in (runs or [None])]
    res = _map(jobs, a.workers)
    recs = []
    for (_, conf, _, _, _), (rows, _) in zip(jobs, res, strict=True):
        for r in rows:
            recs.append({**{f"cfg_{k}": v for k, v in conf.items()}, "config": grid.index(conf), **r})
    per = pd.DataFrame(recs)
    per.to_csv(out / "per_episode.csv", index=False)
    g = aggregate(per, grid)
    g.to_csv(out / "grid.csv", index=False)
    sel_extra = {"paired": paired_vs_a0(per, {k: a0[k].reindex(seeds) for k in ("ws", "success_E")}),
                 "a0_inputs": a.a0_dir, "gates": a.gates, "seeds": [seeds[0], seeds[-1]]}
    rc = 0
    if a.method == "heuristic":
        if list(seeds) == list(range(VAL[0], VAL[1] + 1)):
            ctl = heuristic_control(g, a.heuristic_control)
            rc = 0 if ctl["passed"] else 1
        else:
            ctl = {"passed": None, "reason": "control needs the full 100 seeds"}
        sel_extra["control"] = ctl
    sel = build_selection(a.method, g, [grid[c] for c in g.config], ws_fast, sel_extra)
    if a.method == "rule":
        ch = sel["choice"]
        sel["g_e4"] = {"violations": ch["violations"], "reserved_violations": ch["reserved_violations"],
                       "zero": ch["violations"] == 0 and ch["reserved_violations"] == 0}
    (out / f"selection_{a.method}.json").write_text(json.dumps(sel, indent=2, allow_nan=False))
    man = build_manifest(a.method, seeds, runs, thr, a.workers, configs, started,
                         gates_sha256=_sha_file(a.gates),
                         a0_eval_sha256={f"eval_{Path(r).name}.json": _sha_file(Path(a.a0_dir) / f"eval_{Path(r).name}.json")
                                         for r in DEFAULT_RUNS},
                         heuristic_control=sel_extra.get("control"))
    man["finished"] = datetime.now(timezone.utc).isoformat()
    (out / "manifest.json").write_text(json.dumps(man, indent=2, default=_clean))
    print(json.dumps({"choice": sel["choice"], "qualifying": sel["qualifying"], "threshold": sel["threshold"]},
                     indent=2, default=str))
    if rc:
        print("DETERMINISM CONTROL FAILED: heuristic grid differs from the stored E2 grid.csv", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
