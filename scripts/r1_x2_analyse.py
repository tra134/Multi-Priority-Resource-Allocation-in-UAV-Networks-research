"""H-R4 analysis (spec 20.3, 20.6 (g), A-86): X2 minus M2+M3'+M4'-Rule and minus M2+M3', paired by seed with the Phase 1
rows. Descriptive only, no pass/fail. Statistics as r1_analyse (f3_analyse.paired: per-episode mean over checkpoints;
percentile bootstrap, 10 000 resamples, RNG seed 0). "not measured" if (late + invalid + failed calls) / calls > 0.5 or if
no call was made.

  python scripts/r1_x2_analyse.py --x2 <phase 2 dir> --phase1 results/r1_test_phase1_2026-12-14 --out <new dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_analyse as ra
import r1_x2_slice as rs

X2 = "X2"
REFS = {"X2_minus_rule": ra.FULL, "X2_minus_M2M3": ra.M3}
MODES = ra.NOMINAL + ra.OOD
INFRA_MAX = 0.5


def _check(per, arm):
    d = per[per["arm"] == arm]
    want = list(ra.EXPECTED_SEEDS)
    g = {k: sorted(v["seed"]) for k, v in d.groupby(["mode", "checkpoint"])}
    cks = sorted(d["checkpoint"].unique())
    if len(cks) != 3 or set(g) != {(m, c) for m in MODES for c in cks} or any(v != want for v in g.values()):
        raise ValueError(f"arm {arm!r} is incomplete: needs 4 modes x 3 checkpoints x seeds 9000..9099")
    return cks


def analyse(x2, phase1, calls) -> dict:
    per = pd.concat([x2[ra.COLUMNS], phase1[phase1["arm"].isin(REFS.values())][ra.COLUMNS]], ignore_index=True)
    if len({tuple(_check(per, a)) for a in (X2, *REFS.values())}) != 1:
        raise ValueError("checkpoints differ between arms")
    n = len(calls)
    infra = sum(c["cause"] != "ok" for c in calls) / n if n else None
    out = {"status": "measured" if n and infra <= INFRA_MAX else "not measured", "descriptive_only": True,
           "infra_fraction": infra, "infra_max": INFRA_MAX, "calls": rs.call_stats(calls), "differences": {}}
    for name, ref in REFS.items():
        out["differences"][name] = {
            "window_success_E_ood": ra._diff(per, X2, ref, "window_success_E", ra.OOD),
            "ws_nominal": ra._diff(per, X2, ref, "ws", ra.NOMINAL, False),
            "ws_ood": ra._diff(per, X2, ref, "ws", ra.OOD, False),
            "success_E_nominal": ra._diff(per, X2, ref, "success_E", ra.NOMINAL, False),
            "success_E_ood": ra._diff(per, X2, ref, "success_E", ra.OOD, False)}
    out["g_e4"] = {c: int(x2[c].sum()) for c in ra.COUNTERS}
    out["means_x2"] = {m: {c: float(x2.loc[x2["mode"] == m, c].mean()) for c in ("ws", "success_E")} for m in MODES}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="H-R4 (descriptive)")
    p.add_argument("--x2", required=True, type=Path)
    p.add_argument("--phase1", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="new folder")
    a = p.parse_args(argv)
    if a.out.exists():
        p.error(f"{a.out} exists; refusing to overwrite")
    for d in (a.x2, a.phase1):
        m = json.loads((d / "manifest.json").read_text())
        if not (m["completed"] and m["final_test"]):
            p.error(f"{d} is not a completed test run")
    if json.loads((a.x2 / "manifest.json").read_text())["llm_client"] != "real_local_gpu_gguf":
        p.error("X2 was not run with the real LocalLLM")
    calls = [json.loads(x) for x in (a.x2 / "calls.jsonl").read_text().splitlines()]
    rep = analyse(pd.read_csv(a.x2 / "per_episode.csv"), pd.read_csv(a.phase1 / "per_episode.csv"), calls)
    rep["inputs_sha256"] = {str(f): rs._sha(f) for f in (a.x2 / "per_episode.csv", a.x2 / "calls.jsonl",
                                                          a.phase1 / "per_episode.csv")}
    a.out.mkdir(parents=True)
    (a.out / "report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps({"status": rep["status"], "infra_fraction": rep["infra_fraction"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
