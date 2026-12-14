"""R1 Phase 1 analysis (spec 20.3, 20.5; statistics as 19.7 / A-71).

Pure functions on the per-episode frame written by the Phase 1 runner, plus a CLI that
writes report.json to a new folder. Reuses the frozen scripts/f3_analyse.py (not modified):
paired (per-episode mean over checkpoints, pairing by seed, empty-window drop) and ci
(percentile bootstrap, 10 000 resamples, RNG seed 0). No new assumption.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f3_analyse as f3

COLUMNS = ["arm", "mode", "checkpoint", "seed", "ws", "success_E", "window_success_E",
           "window_n_E", "violations", "cap_violations", "reserved_violations",
           "gamma_violations", "n_triggers"]
COUNTERS = ["violations", "cap_violations", "reserved_violations", "gamma_violations"]
ARMS = ["UB-H-prio", "M2", "MAPPO", "PD-ES-MAPPO", "M2+M3'", "M2+M3'+M4'-Rule", "X1"]
NOMINAL = ["nominal"]
OOD = ["O1", "O2", "O3"]
M2, M3, FULL, X1 = "M2", "M2+M3'", "M2+M3'+M4'-Rule", "X1"
TOL = f3.TOL
EXPECTED_SEEDS = range(9000, 9100)
H_R1_THRESHOLD = 0.025
H_R1_EMERGENCY_FLOOR = -0.010
H_R2_THRESHOLD = 0.040
H_R2_GUARDRAIL_FLOOR = -0.010


def _validate(per):
    missing = [c for c in COLUMNS if c not in per.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")


def _stats(diff):
    return f3._stats(diff)


def _diff(per, a, b, metric, modes, drop=None):
    r = f3.paired(per, a, b, metric, modes, drop)
    s = _stats(r["diff"])
    s["n_pairs"], s["n_dropped"] = r["n_pairs"], r["n_dropped"]
    return s


def g_e4_per_arm(per):
    """Sum of each violation counter and number of rows per arm.

    A NaN counter raises for the two G-E4 arms; for other arms the sum is None.
    """
    _validate(per)
    out = {}
    for arm, sub in per.groupby("arm", sort=False):
        out[str(arm)] = {}
        for c in COUNTERS:
            if sub[c].isna().any():
                if arm in (M3, FULL):
                    raise ValueError(f"NaN in {c} of arm {arm!r}")
                out[str(arm)][c] = None
            else:
                out[str(arm)][c] = int(sub[c].sum())
        out[str(arm)]["rows"] = len(sub)
    return out


def g_e4_safe(per):
    """All four counters zero in every row of M2+M3' and of the full arm (20.3 H-R2 iii, 20.5)."""
    _validate(per)
    for arm in (M3, FULL):
        if not (per["arm"] == arm).any():
            raise KeyError(f"arm {arm!r} missing")
    sub = per[per["arm"].isin([M3, FULL])][COUNTERS]
    if sub.isna().any().any():
        raise ValueError("NaN in violation counters")
    return not bool((sub > 0).any().any())


def h_r1(per):
    ws = _diff(per, M3, M2, "ws", NOMINAL, False)
    ws["threshold"] = H_R1_THRESHOLD
    ws["passes"] = bool(ws["mean"] >= H_R1_THRESHOLD - TOL and ws["ci_lo"] > 0)
    se = _diff(per, M3, M2, "success_E", NOMINAL, False)
    se["floor"] = H_R1_EMERGENCY_FLOOR  # CI reported only
    se["passes"] = bool(se["mean"] >= H_R1_EMERGENCY_FLOOR - TOL)
    return {"status": "pass" if ws["passes"] and se["passes"] else "fail",
            "ws_nominal": ws, "success_E_nominal": se}


def h_r2(per):
    prim = _diff(per, FULL, M2, "window_success_E", OOD)
    prim["threshold"] = H_R2_THRESHOLD
    prim["passes"] = bool(prim["mean"] >= H_R2_THRESHOLD - TOL and prim["ci_lo"] > 0)
    safe = g_e4_safe(per)
    nom = _diff(per, FULL, M3, "ws", NOMINAL, False)
    ood = _diff(per, FULL, M3, "ws", OOD, True)  # same dropped set as the window metric
    guard = {
        "floor": H_R2_GUARDRAIL_FLOOR,
        "passes": bool(nom["mean"] >= H_R2_GUARDRAIL_FLOOR - TOL
                       and ood["mean"] >= H_R2_GUARDRAIL_FLOOR - TOL),
        "nominal": nom, "ood": ood,
        "nominal_mean": nom["mean"], "ood_mean": ood["mean"],
        "ood_n": ood["n"], "ood_n_dropped": ood["n_dropped"],
    }
    ok = prim["passes"] and safe and guard["passes"]
    return {"status": "pass" if ok else "fail", "primary": prim, "g_e4_safe": safe,
            "guardrail": guard}


def decomposition(per):
    """Descriptive, pooled OOD window_success_E."""
    return {
        "full_minus_M2M3": _diff(per, FULL, M3, "window_success_E", OOD),
        "M2M3_minus_M2": _diff(per, M3, M2, "window_success_E", OOD),
        "X1_minus_M2": _diff(per, X1, M2, "window_success_E", OOD),
    }


def h_r3(per):
    """Descriptive: M2+M3' minus PD-ES-MAPPO and MAPPO (blocks as f3_analyse.h_m4)."""
    out = {}
    for ref in ("PD-ES-MAPPO", "MAPPO"):
        out[ref] = {
            "nominal": {"ws": _diff(per, M3, ref, "ws", NOMINAL, False),
                        "success_E": _diff(per, M3, ref, "success_E", NOMINAL, False)},
            "ood": {"ws": _diff(per, M3, ref, "ws", OOD, False),
                    "window_success_E": _diff(per, M3, ref, "window_success_E", OOD, True),
                    "success_E": _diff(per, M3, ref, "success_E", OOD, False)},
        }
    return out


def reference_table(per):
    """Per arm and mode: mean ws, success_E, window_success_E (UB-H-prio: ws only)."""
    _validate(per)
    out = {}
    for arm in ARMS:
        sub = per[per["arm"] == arm]
        if sub.empty:
            continue
        out[arm] = {}
        for mode in NOMINAL + OOD:
            m = sub[sub["mode"] == mode]
            if m.empty:
                continue
            cell = {"ws": float(m["ws"].mean()), "n_rows": len(m)}
            if arm != "UB-H-prio":
                cell["success_E"] = float(m["success_E"].mean())
                w = m["window_success_E"].dropna()
                cell["window_success_E"] = float(w.mean()) if len(w) else None
            out[arm][mode] = cell
    return out


def seed_check(per, seeds=EXPECTED_SEEDS):
    """Every ladder arm and mode present; each (arm, mode[, checkpoint]) has exactly `seeds`."""
    _validate(per)
    want = sorted(seeds)
    missing, bad = [], []
    for arm in ARMS:
        for mode in NOMINAL + OOD:
            sub = per[(per["arm"] == arm) & (per["mode"] == mode)]
            if sub.empty:
                missing.append([arm, mode])
                continue
            for cp, g in sub.groupby("checkpoint", sort=True):
                got = sorted(g["seed"].tolist())
                if got != want:
                    bad.append([arm, mode, str(cp), len(got)])
    return {"ok": not missing and not bad, "n_expected_seeds": len(want),
            "missing": missing, "bad": bad}


def analyse(per):
    _validate(per)
    return {"seed_check": seed_check(per), "h_r1": h_r1(per), "h_r2": h_r2(per), "decomposition": decomposition(per),
            "h_r3": h_r3(per), "reference": reference_table(per), "g_e4": g_e4_per_arm(per),
            "g_e4_safe": g_e4_safe(per)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-episode", required=True, type=Path)
    p.add_argument("--allow-partial", action="store_true",
                   help="write a report although seed_check fails; verdicts are labelled not valid")
    p.add_argument("--out", required=True, type=Path, help="new folder; must not exist")
    a = p.parse_args(argv)
    if a.out.exists():
        p.error(f"{a.out} exists; refusing to overwrite")
    per = pd.read_csv(a.per_episode)
    report = analyse(per)
    report["partial"] = not report["seed_check"]["ok"]
    if report["partial"]:
        if not a.allow_partial:
            p.error(f"seed_check failed ({report['seed_check']}); use --allow-partial")
        for k in ("h_r1", "h_r2"):
            report[k]["status_if_complete"] = report[k]["status"]
            report[k]["status"] = "not valid (partial)"
    a.out.mkdir(parents=True)
    (a.out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"h_r1 {report['h_r1']['status']}  h_r2 {report['h_r2']['status']}  "
          f"g_e4_safe {report['g_e4_safe']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
