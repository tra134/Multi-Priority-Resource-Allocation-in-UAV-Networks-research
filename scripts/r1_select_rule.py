"""M4'-Rule selection (spec 20.6 (d), A-78, A-80, A-82). Nominal validation seeds 2000-2099 only.

Arm 5 = M2 + M3' (default directive, no slow loop) gives WS(M2+M3'). Arm 6 = M2 + M3' + hybrid trigger + M4'-Rule, run for
each of the 12 configurations (g, r, ttl) of A-78 and each of the 3 checkpoints (A-80; thresholds per checkpoint from
--thresholds). One configuration for all checkpoints (A-82): mean over 3 checkpoints x 100 episodes; among configurations
with WS >= WS(M2+M3') - 1.0 pp the highest Emergency success, else the highest WS; ties: lowest configuration index.
No LLM, no network. Writes grid.csv, selection.json, manifest.json to a new --out directory.

thresholds.json: frozen F3 schema m4_thresholds_v1 written by scripts/r1_thresholds.py, entries keyed by checkpoint run path
(e.g. results/r1_m3_train_2026-12-14/seed0); read with m4.trigger_from_thresholds (the "X1" entry is not used here).

  python scripts/r1_select_rule.py --out results/r1_select_rule_<date> --thresholds <thresholds.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

CONFIG = ROOT / "configs" / "lin2025_v3_3.yaml"
CKPTS = tuple(f"results/r1_m3_train_2026-12-14/seed{i}" for i in range(3))  # A-80, run paths (keys of thresholds.json)
VAL = (2000, 2099)  # nominal validation only
N_CONFIGS = 12  # A-78
WS_MARGIN = 0.01  # 1.0 pp, as e2_tune.WS_MARGIN
TIE_RULE = "lowest config index"
COUNTS = ("n_triggers", "n_fallbacks", "violations", "cap_violations", "reserved_violations", "gamma_violations")


def check_seeds(seeds) -> None:
    s = [int(x) for x in seeds]
    if not s or any(not VAL[0] <= x <= VAL[1] for x in s):
        raise ValueError("selection uses nominal validation seeds 2000-2099 only")
    if len(set(s)) != len(s) or s != sorted(s):
        raise ValueError("seeds must be unique and strictly ascending")


def pool_configs(df):
    """Per-episode rows of all checkpoints -> per config: mean of ws and success_E (pandas mean, NaN episodes skipped, as
    e2_tune), counters summed."""
    agg = {"ws": "mean", "success_E": "mean", **{c: "sum" for c in COUNTS if c in df}}
    return df.groupby("config", sort=True, as_index=False).agg(agg)


def select_config(pooled, ws_ref: float) -> int:
    """A-78: among ws >= ws_ref - 1 pp the highest success_E, else the highest ws; ties: lowest config index."""
    d = pooled.sort_values("config", kind="stable").reset_index(drop=True)
    d = d.assign(success_E=d.success_E.fillna(-1.0))  # an all-NaN success never wins
    ok = d[d.ws >= ws_ref - WS_MARGIN - 1e-12]
    col, pool = ("success_E", ok) if len(ok) else ("ws", d)
    best = pool[col].max()
    return int(pool[pool[col] >= best - 1e-12].config.min())


def default_evaluator(arm, cfg, ck, seeds, trig):
    """One continuous run (19.6b) of one (arm, config, checkpoint) on nominal; fresh env and learner."""
    import e2_tune as e2

    from uavmec.agents import residual_m2 as r
    from uavmec.control.m4 import HybridTrigger

    env = e2._env()
    lrn, _algo = e2._learner(str(ROOT / ck), env)
    if arm == "arm5":  # no component can fire: default directive throughout
        trig, rule = HybridTrigger(1e9, 1e9, 1e9, inert=("u", "v", "k")), r.rule_from_config(0)
    else:
        rule = r.rule_from_config(cfg)
    rows, _ = r.run_m4v2_episodes(env, lrn, list(seeds), trig, rule, rule)
    return rows


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _git(args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def run_selection(out_dir, seeds, thresholds_path, evaluator=None, root=None, check_files=True) -> dict:
    import pandas as pd

    seeds, out_dir = [int(s) for s in seeds], Path(out_dir)
    check_seeds(seeds)
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise FileExistsError(f"output directory exists and is not empty: {out_dir}")
    from uavmec.control import m4

    root = Path(root or ROOT)
    for c in CKPTS:  # validates schema, keys and flags of every checkpoint entry before any run
        m4.load_thresholds(thresholds_path, c)
    files = {c: root / c / "final.pt" for c in CKPTS}
    if check_files:
        miss = [str(p) for p in files.values() if not p.is_file()]
        if miss:
            raise FileNotFoundError(f"missing checkpoint final.pt: {miss}")
    ev = evaluator or default_evaluator
    started = datetime.now(UTC).isoformat()
    eps = []
    for ck in CKPTS:
        for arm, cfg in [("arm5", -1)] + [("arm6", i) for i in range(N_CONFIGS)]:
            trig = None if arm == "arm5" else m4.trigger_from_thresholds(thresholds_path, ck)
            for x in ev(arm, cfg, ck, seeds, trig):
                eps.append({"arm": arm, "config": cfg, "checkpoint": ck, "seed": int(x["seed"]), "ws": x["ws"],
                            "success_E": x["success_E"], **{c: x[c] for c in COUNTS}})
    out_dir.mkdir(parents=True, exist_ok=True)
    pe = pd.DataFrame(eps)
    pe.to_csv(out_dir / "per_episode.csv", index=False)
    agg = {"ws": "mean", "success_E": "mean", "seed": "count", **{c: "sum" for c in COUNTS}}
    g = pe.groupby(["arm", "config", "checkpoint"], sort=False, as_index=False).agg(agg).rename(columns={"seed": "n_episodes"})
    g.to_csv(out_dir / "grid.csv", index=False)
    ref = float(pe[pe.arm == "arm5"].ws.mean())  # per-episode mean over 3 checkpoints x episodes (A-82)
    pooled = pool_configs(pe[pe.arm == "arm6"])
    best = select_config(pooled, ref)
    from uavmec.agents.residual_m2 import M4_RULE_GRID

    row = pooled[pooled.config == best].iloc[0]
    safe = bool((pe[["violations", "cap_violations", "reserved_violations", "gamma_violations"]] == 0).all().all())
    sel = {"selected_config_index": best, "selected_gamma_r_ttl": list(M4_RULE_GRID[best]), "ws_ref": ref,
           "ws_margin": WS_MARGIN, "tie_rule": TIE_RULE, "rule": "A-78 with A-82 scope", "g_e4_safe": safe,
           "qualified": [int(c) for c in pooled[pooled.ws >= ref - WS_MARGIN - 1e-12].config],
           "selected_ws": float(row.ws), "selected_success_E": float(row.success_E),
           "pooled": pooled.to_dict(orient="records")}
    (out_dir / "selection.json").write_text(json.dumps(sel, indent=2))
    import numpy
    import torch

    porcelain = _git(["status", "--porcelain"])
    manifest = {"config": str(CONFIG), "config_sha256": _sha(CONFIG), "git_commit": _git(["rev-parse", "HEAD"]).strip(),
                "git_dirty": bool(_git(["status", "--porcelain", "--untracked-files=no"]).strip()),
                "git_status_porcelain": porcelain.splitlines(), "seeds": seeds,
                "script_sha256": {n: _sha(q) for n, q in (("r1_select_rule.py", Path(__file__)),
                                                          ("residual_m2.py", ROOT / "src/uavmec/agents/residual_m2.py"))},
                "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": numpy.__version__},
                "rule_grid": [list(t) for t in M4_RULE_GRID],
                "mode": "nominal", "checkpoints": list(CKPTS), "threshold_schema": m4.THRESHOLDS_SCHEMA, "n_configs": N_CONFIGS,
                "checkpoints_sha256": {c: _sha(p) for c, p in files.items() if p.is_file()},
                "thresholds": str(thresholds_path), "thresholds_sha256": _sha(thresholds_path), "llm_client": "none",
                "timestamp": started, "finished": datetime.now(UTC).isoformat()}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M4'-Rule selection on nominal validation seeds (spec 20.6 (d))")
    ap.add_argument("--out", required=True, help="new or empty output directory")
    ap.add_argument("--thresholds", required=True, help="thresholds.json (schema in the module docstring)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(VAL[0], VAL[1] + 1)))
    a = ap.parse_args(argv)
    try:
        run_selection(a.out, a.seeds, a.thresholds)
    except Exception:  # noqa: BLE001
        print(traceback.format_exc(), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
