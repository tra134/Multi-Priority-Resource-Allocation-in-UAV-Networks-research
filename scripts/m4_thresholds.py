"""M4 threshold report (spec 19.6b (c), (d), (j)): per GRU checkpoint, play nominal validation seeds (2000-2099 only) as
one continuous run under the fast loop with the default directive and no slow loop, and write

  OUT/thresholds.json        schema m4_thresholds_v1 (read by uavmec.control.m4.load_thresholds)
  OUT/threshold_report.json  everything 19.6b (j) lists, per checkpoint
  OUT/threshold_report.md    short human-readable table

No LLM and no network client is used (llm_client = "none"). Refuses seeds outside 2000-2099 and any OOD config.
Example: python scripts/m4_thresholds.py --runs results/f2_runs_2026-12-02/fast_loop_gru_seed{0,1,2} --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from uavmec.control import m4

CONFIG = "configs/lin2025_v3_3.yaml"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git(*c) -> str:
    return subprocess.run(["git", *c], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def markdown(report: dict) -> str:
    out = ["# M4 threshold report (spec 19.6b (j))", "",
           f"Seeds {report['manifest']['seeds']}, W = 10, quantile 0.95, ttl = {m4.TTL_REPORT} for the cool-down estimate.", ""]
    for run, r in report["checkpoints"].items():
        c = r["components"]
        out += [f"## {run}", "", "| component | threshold | fire rate | distinct | inert | reason |", "|---|---|---|---|---|---|"]
        for n in m4.COMPONENTS:
            x = c[n]
            thr = "n/a" if x["threshold"] is None else f"{x['threshold']:.6g}"
            if n == "k":
                thr += f" (>= {x['tau_k_int']})"
            out.append(f"| {n} | {thr} | {x['fire_rate']:.4f} | {x['n_distinct']} | {x['inert']} | {x['reason']} |")
        kd = ", ".join(f"{j}:{v:.3f}" for j, v in r["k_distribution"].items())
        out += ["", f"- k_t distribution (full-window slots): {kd}",
                f"- v_t fraction of zeros: {r['v_fraction_zero']:.4f}; slots with no Emergency task: {r['frac_no_emergency']:.4f}",
                f"- hybrid rule fire rate: {r['union_fire_rate']:.4f}; trigger degenerate: {r['trigger_degenerate']}",
                (f"- expected LLM calls per cycle: raw {r['expected_calls_per_cycle_raw']:.2f}, "
                 f"with cool-down {r['expected_calls_per_cycle_cooldown']:.2f}"), ""]
    t = report["totals"]
    out += [(f"Total over {t['n_cycles']} cycles x {t['n_checkpoints']} checkpoints: raw {t['calls_raw']}, "
             f"with cool-down {t['calls_cooldown']} (cap 2 500, spec 19.6b (0))."), ""]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True, help="run dirs holding final.pt and manifest.json")
    ap.add_argument("--out", required=True, help="new output folder (must not hold thresholds.json yet)")
    ap.add_argument("--seeds-start", type=int, default=m4.VAL_SEEDS[0])
    ap.add_argument("--n-seeds", type=int, default=100)
    a = ap.parse_args(argv)
    seeds = m4.validation_seeds(a.seeds_start, a.n_seeds)  # refuses anything outside 2000-2099
    out = Path(a.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        sys.exit(f"{out} exists and is not an empty folder: refusing to write into it (use a new folder)")
    import e2_tune
    import numpy as np
    import torch

    env = e2_tune._env()
    entries, reports, ckpt_meta = {}, {}, {}
    for run in a.runs:
        lrn, algo = e2_tune._learner(str(ROOT / run), env)
        ser = m4.collect_validation_series(env, lrn, seeds)
        entries[run], reports[run] = m4.threshold_report(ser, n_cycles=len(seeds), has_u=hasattr(lrn, "uncertainty"))
        ckpt_meta[run] = {"algo": algo, "final_pt_sha256": _sha(ROOT / run / "final.pt")}
    manifest = {"git_commit": _git("rev-parse", "HEAD"),
                "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
                "timestamp": datetime.now(timezone.utc).isoformat(), "seeds": [seeds[0], seeds[-1]],
                "n_seeds": len(seeds), "mode": "nominal", "runs": list(a.runs), "checkpoints": ckpt_meta,
                "env_config": CONFIG, "script_sha256": _sha(Path(__file__)), "llm_client": "none", "W": m4.W_DEFAULT,
                "quantile": m4.QUANTILE, "ttl_report": m4.TTL_REPORT,
                "m4_py_sha256": _sha(ROOT / "src" / "uavmec" / "control" / "m4.py"),
                "env_config_sha256": _sha(ROOT / CONFIG),
                "git_status_porcelain": _git("status", "--porcelain").splitlines(),
                "versions": {"torch": torch.__version__, "numpy": np.__version__}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "thresholds.json").write_text(json.dumps(m4.make_thresholds_doc(entries, manifest), indent=2, allow_nan=False))
    totals = {"n_cycles": len(seeds), "n_checkpoints": len(reports),
              "calls_raw": sum(r["total_calls_raw"] for r in reports.values()),
              "calls_cooldown": sum(r["total_calls_cooldown"] for r in reports.values()), "cap": 2500}
    rep = {"manifest": manifest, "checkpoints": reports, "totals": totals}
    (out / "threshold_report.json").write_text(json.dumps(rep, indent=2, allow_nan=False))
    (out / "threshold_report.md").write_text(markdown(rep))
    print("ok", out)


if __name__ == "__main__":
    main()
