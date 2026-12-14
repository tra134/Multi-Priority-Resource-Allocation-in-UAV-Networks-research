"""Trigger thresholds of direction (g) (spec 20.6 (d); A-80, A-81): validation-only script, nominal seeds 2000-2099.

Same procedure as the frozen F3 script `scripts/m4_thresholds.py` (0.95 quantile, W = 10, statistics, degenerate and
inert rule of 19.6b (c), (d), (j): all taken from `uavmec.control.m4`), applied to
  * each M3' checkpoint (`results/r1_m3_train_2026-12-14/seed{0,1,2}/final.pt`, A-80) under M2 + M3': u_t is
    `learner.uncertainty(state)` (the 5 ensemble heads of the GRU critic, as in `run_m4v2_episodes`);
  * X1 (A-81) under plain M2 (no residual): no critic, so component u is "untested".
One continuous ascending run per checkpoint, default directive (DEFAULT_DIRECTIVE_V2), no slow loop, no cool-down.
Writes OUT/thresholds.json (schema m4_thresholds_v1, entries keyed by run path and "X1"), OUT/threshold_report.json
and OUT/manifest.json. No LLM, no network (llm_client = "none"). Refuses any seed outside 2000-2099.

  python scripts/r1_thresholds.py --out results/r1_thresholds_<date>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch

from uavmec.agents.residual_m2 import DEFAULT_DIRECTIVE_V2, M2Acting
from uavmec.control import m4

M3_RUNS = [f"results/r1_m3_train_2026-12-14/seed{i}" for i in range(3)]  # A-80
CONFIG = "configs/lin2025_v3_3.yaml"
W = m4.W_DEFAULT
QUANTILE = m4.QUANTILE
X1_KEY = "X1"


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _git(*c) -> str:
    return subprocess.run(["git", *c], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def check_seeds(seeds) -> None:
    """Validation-only: unique, ascending, all inside 2000-2099 (5000-8099 and 9000-9099 are never touched)."""
    seeds = [int(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds) or seeds != sorted(seeds):
        raise ValueError("seeds must be a non-empty, unique, ascending list")
    if seeds[0] < m4.VAL_SEEDS[0] or seeds[-1] > m4.VAL_SEEDS[1]:
        raise ValueError(f"this script uses nominal validation seeds {m4.VAL_SEEDS[0]}-{m4.VAL_SEEDS[1]} only")


def _env():
    import e2_tune

    return e2_tune._env()


def load_m3(run: str, env):
    import e2_tune

    lrn, algo = e2_tune._learner(str(ROOT / run), env)
    if algo != "res_gru":
        raise ValueError(f"{run} is not an M3' (res_gru) checkpoint")
    return lrn


def _files_exist(runs) -> None:
    missing = [str(ROOT / r / "final.pt") for r in runs if not (ROOT / r / "final.pt").is_file()]
    if missing:
        raise FileNotFoundError(f"missing checkpoint final.pt: {missing}")


def collect_series(env, actor, seeds, W: int = W):
    """Per-slot series of one continuous run (as `m4.collect_validation_series`, with the v2 default directive):
    u_t (nan if the actor has no `uncertainty`), v_t, k_t, full flag, no-Emergency flag. Refuses an OOD env."""
    seeds = list(seeds)
    check_seeds(seeds)
    if getattr(env.cfg, "ood_scenario", None) is not None:
        raise ValueError("refusing a config with an ood scenario switched on (thresholds are nominal only)")
    win = m4.SlotWindow(W)
    rec = {"u": [], "v": [], "k": [], "full": [], "no_emergency": []}
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        if info.get("ood") is not None:
            raise ValueError("info['ood'] is set on reset: refusing (nominal validation only)")
        state = info["state"]
        for _t in range(env.cfg.n_slots):
            rec["u"].append(float(actor.uncertainty(state)) if hasattr(actor, "uncertainty") else float("nan"))
            rec["v"].append(win.v)
            rec["k"].append(win.k)
            rec["full"].append(win.full)
            env.set_directive(DEFAULT_DIRECTIVE_V2)
            actor.directive = DEFAULT_DIRECTIVE_V2
            obs, _r, _te, _tr, info = env.step(actor.act(obs, state, explore=False))
            if info.get("ood") is not None:
                raise ValueError("info['ood'] is set on a step: refusing (nominal validation only)")
            state = info["state"]
            win.push(info["outcomes"])
            rec["no_emergency"].append(not any(o.task_class == 0 for o in info["outcomes"]))
    return {n: np.asarray(x) for n, x in rec.items()}


def entry_for(ser: dict, n_cycles: int, has_u: bool):
    """(thresholds entry, report) of one run via the frozen F3 procedure; component u is 'untested' without critic."""
    entry, rep = m4.threshold_report(ser, n_cycles=n_cycles, W=W, has_u=has_u)
    for c in rep["components"].values():
        c["status"] = ("untested" if c["reason"] == "no_ensemble_heads"
                       else "inert" if c["inert"] else "active")
    return entry, rep


def run_thresholds(out_dir, seeds, runs=M3_RUNS, x1: bool = True) -> dict:
    seeds = [int(s) for s in seeds]
    check_seeds(seeds)
    out_dir = Path(out_dir)
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise FileExistsError(f"output directory exists and is not empty: {out_dir}")
    _files_exist(runs)
    started = datetime.now(UTC).isoformat()
    entries, reports = {}, {}
    for run in runs:
        env = _env()
        entries[run], reports[run] = entry_for(collect_series(env, load_m3(run, env), seeds), len(seeds), True)
    if x1:
        env = _env()
        entries[X1_KEY], reports[X1_KEY] = entry_for(collect_series(env, M2Acting(env), seeds), len(seeds), False)
    manifest = {"git_commit": _git("rev-parse", "HEAD"),
                "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
                "timestamp": started, "seeds": [seeds[0], seeds[-1]], "n_seeds": len(seeds), "mode": "nominal",
                "directive": "default", "cooldown": False, "W": W, "quantile": QUANTILE, "runs": list(runs),
                "x1": bool(x1), "env_config": CONFIG, "env_config_sha256": _sha(ROOT / CONFIG),
                "checkpoints_sha256": {r: _sha(ROOT / r / "final.pt") for r in runs},
                "script_sha256": _sha(Path(__file__)), "m4_py_sha256": _sha(ROOT / "src/uavmec/control/m4.py"),
                "assumptions": ["A-80", "A-81"],
                "git_status_porcelain": _git("status", "--porcelain").splitlines(),
                "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__}, "llm_client": "none"}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "thresholds.json").write_text(json.dumps(m4.make_thresholds_doc(entries, manifest), indent=2,
                                                        allow_nan=False))
    (out_dir / "threshold_report.json").write_text(json.dumps({"manifest": manifest, "runs": reports}, indent=2,
                                                              allow_nan=False))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="new or empty output folder")
    ap.add_argument("--runs", nargs="+", default=M3_RUNS)
    ap.add_argument("--no-x1", action="store_true")
    ap.add_argument("--seeds-start", type=int, default=m4.VAL_SEEDS[0])
    ap.add_argument("--n-seeds", type=int, default=100)
    a = ap.parse_args(argv)
    try:
        seeds = m4.validation_seeds(a.seeds_start, a.n_seeds)  # raises outside 2000-2099
        run_thresholds(a.out, seeds, a.runs, x1=not a.no_x1)
    except (FileExistsError, FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    print("ok", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
