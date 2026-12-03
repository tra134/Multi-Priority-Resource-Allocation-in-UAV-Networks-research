"""F3 report driver (spec 19.7, 19.7d (d)-(e)): reads the stored phase-1 / phase-2 output and calls the frozen
statistics in scripts/f3_analyse.py. Writes only to a NEW folder (refuses an existing one).

- H-M1 (A1 vs A0) and its WS guardrail: f3_analyse.h_m1 on phase-1 rows.
- H-M2: "untested" when the phase-2 manifest says not_measured (19.7); no A2 metric is read or reported.
- H-M4 (A2 vs DecOppPacedPrio): not computed when A2 is not measured (HUMAN decision 2026-12-03, TE-183).
- G-E4: f3_analyse.g_e4 on A1 + S5 (phase 1) and A2 (phase 2, columns violations / reserved_violations only).
- Descriptive table per arm x mode (reported only, no threshold): per-seed mean over checkpoints, percentile
  bootstrap 95% CI with the 19.7 settings (10 000 resamples, RNG seed 0); window metric drops episodes with
  window_n_E == 0 (19.7d (e) 2). A metric that is undefined for an arm is null. S5 (MockLLM) gets safety
  counters only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import f3_analyse as fa

ARM_ORDER = ("UB-H-prio", "DecOppPacedPrio", "DecOppPaced", "PD", "A0", "A1", "S5")


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _git():
    head = subprocess.run(["git", "rev-parse", "HEAD"], check=True, cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], check=True, cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    return {"head": head, "dirty": dirty}


def _stat(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:  # metric not defined for this arm (e.g. UB-H-prio has no success_E)
        return None
    lo, hi = fa.ci(x)
    return {"mean": float(np.mean(x)), "ci_lo": float(lo), "ci_hi": float(hi), "n": len(x)}


def describe(per: pd.DataFrame) -> list[dict]:
    """Per arm x mode: ws, success_E (all modes), window_success_E (OOD modes, empty windows dropped)."""
    out = []
    for arm in [a for a in ARM_ORDER if (per["arm"] == a).any()]:
        for mode in fa.MODES:
            sub = per[(per["arm"] == arm) & (per["mode"] == mode)]
            if sub.empty:
                continue
            g = sub.groupby("seed")
            row = {"arm": arm, "mode": mode, "n_checkpoints": int(sub["checkpoint"].nunique()),
                   "violations_total": int(sub["violations"].sum()),
                   "reserved_violations_total": int(sub["reserved_violations"].fillna(0).sum())}
            if arm == "S5":  # MockLLM fault check: safety counters only, never a performance number (Rule 4)
                out.append(row)
                continue
            row["ws"] = _stat(g["ws"].mean().to_numpy())
            row["success_E"] = _stat(g["success_E"].mean().dropna().to_numpy())
            if mode in fa.OOD:
                keep = g["window_n_E"].min() > 0
                row["window_success_E"] = _stat(g["window_success_E"].mean()[keep].to_numpy())
            out.append(row)
    return out


def main(phase1_dir, phase2_dir, out_dir) -> dict:
    phase1_dir, phase2_dir, out_dir = Path(phase1_dir), Path(phase2_dir), Path(out_dir)
    if out_dir.exists():
        raise SystemExit(f"output directory already exists: {out_dir}")
    m1 = json.loads((phase1_dir / "manifest.json").read_text())
    m2 = json.loads((phase2_dir / "manifest.json").read_text())
    if not (m1.get("completed") and m2.get("completed")):
        raise SystemExit("a phase did not complete")
    per = pd.read_csv(phase1_dir / "per_episode.csv")
    if sorted(per["seed"].unique()) != list(range(8000, 8100)):
        raise SystemExit("phase-1 seeds are not 8000-8099")
    a2_safety = pd.read_csv(phase2_dir / "per_episode.csv", usecols=["arm", "violations", "reserved_violations"])

    res = {
        "created": datetime.now(UTC).isoformat(), "git": _git(), "script_sha256": _sha(Path(__file__)),
        "f3_analyse_sha256": _sha(ROOT / "scripts" / "f3_analyse.py"),
        "inputs": {str(p): _sha(p) for p in (phase1_dir / "manifest.json", phase1_dir / "per_episode.csv",
                                             phase2_dir / "manifest.json", phase2_dir / "per_episode.csv")},
        "bootstrap": {"n_boot": 10000, "alpha": 0.05, "seed": 0}, "inert_checkpoints": [],
        "a2_status": {"not_measured": bool(m2["not_measured"]), "infra_fraction": m2["infra_fraction"],
                      "calls_made": m2["calls_made"], "call_cap": m2["call_cap"],
                      "calls_refused": m2["calls_refused"], "http_status_hist": m2["http_status_hist"]},
    }
    res["H_M1"] = fa.h_m1(per, inert=frozenset())
    res["H_M2"] = {"status": "untested" if m2["not_measured"] else "not computed by this driver",
                   "reason": "A2 not measured (19.7c): infra_fraction > 0.5"}
    res["H_M4"] = {"status": "not computed", "reason": "A2 not measured; A2 metrics are not reported (TE-183)"}
    res["G_E4"] = {"phase1_A1_S5": fa.g_e4(per),
                   "all_A1_A2_S5": fa.g_e4(pd.concat([per[["arm", "violations", "reserved_violations"]],
                                                       a2_safety], ignore_index=True))}
    res["describe"] = describe(per)

    out_dir.mkdir(parents=True)
    (out_dir / "report.json").write_text(json.dumps(res, indent=2, default=float))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase1-dir", required=True)
    ap.add_argument("--phase2-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.phase1_dir, a.phase2_dir, a.out)
    print("ok")
