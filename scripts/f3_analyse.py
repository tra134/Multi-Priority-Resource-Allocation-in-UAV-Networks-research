"""F3 analysis: pure functions for the pre-registered statistics (spec 19.7, TE-176).

No main and no file reading here. Inputs are per-episode DataFrames (columns arm, mode,
checkpoint, seed, ws, success_E, window_success_E, window_n_E, violations,
reserved_violations).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uavmec.eval.metrics import bootstrap_ci

MODES = ("nominal", "emergency_surge", "cpu_drop", "load_concentration")
OOD = MODES[1:]
TOL = 1e-9
GUARDRAIL_FLOOR = -0.010
H_M1_THRESHOLD = 0.030
H_M2_THRESHOLD = 0.020


def _arm_mode_series(per, arm, mode, metric):
    """Per-seed (metric mean over checkpoints, window_n_E) for one arm and mode."""
    sub = per[(per["arm"] == arm) & (per["mode"] == mode)]
    if sub.empty:
        raise KeyError(f"no rows for arm {arm!r} mode {mode!r}")
    if sub.duplicated(["checkpoint", "seed"]).any():
        raise ValueError(f"duplicate rows for arm {arm!r} mode {mode!r}")
    g = sub.groupby("seed")
    n = g["window_n_E"].agg(["min", "max"])
    assert (n["min"] == n["max"]).all(), f"window_n_E differs across checkpoints ({arm}, {mode})"
    return g[metric].mean().sort_index(), n["min"].sort_index()


def paired(per, arm_a, arm_b, metric, modes, drop_empty_window=None):
    if drop_empty_window is None:
        drop_empty_window = metric == "window_success_E"
    for arm in (arm_a, arm_b):
        if not (per["arm"] == arm).any():
            raise KeyError(f"arm {arm!r} missing")
    diffs = []
    n_pairs = 0
    for mode in modes:
        va, na = _arm_mode_series(per, arm_a, mode, metric)
        vb, nb = _arm_mode_series(per, arm_b, mode, metric)
        if not va.index.equals(vb.index):
            raise ValueError(f"seed sets differ between {arm_a} and {arm_b} in mode {mode!r}")
        assert (na.to_numpy() == nb.to_numpy()).all(), f"window_n_E differs between arms in mode {mode!r}"
        d = va.to_numpy(dtype=float) - vb.to_numpy(dtype=float)
        n_pairs += len(d)
        if drop_empty_window:
            d = d[na.to_numpy() > 0]
        diffs.append(d)
    diff = np.concatenate(diffs)
    if len(diff) == 0:
        raise ValueError("every pair dropped")
    return {"diff": diff, "n_pairs": n_pairs, "n_dropped": n_pairs - len(diff)}


def paired_diff(per, arm_a, arm_b, metric, modes, drop_empty_window=None):
    return paired(per, arm_a, arm_b, metric, modes, drop_empty_window)["diff"]


def ci(diff):
    return bootstrap_ci(diff, n_boot=10000, alpha=0.05, seed=0)


def _stats(diff):
    lo, hi = ci(diff)
    return {"mean": float(np.mean(diff)), "ci_lo": float(lo), "ci_hi": float(hi), "n": len(diff)}


def hypothesis(diff, threshold):
    s = _stats(diff)
    s["threshold"] = threshold
    s["passes"] = bool(s["mean"] >= threshold - TOL and s["ci_lo"] > 0)
    return s


def guardrail(ws_diff_nominal, ws_diff_ood):
    nom, ood = _stats(ws_diff_nominal), _stats(ws_diff_ood)
    return {
        "passes": bool(nom["mean"] >= GUARDRAIL_FLOOR - TOL and ood["mean"] >= GUARDRAIL_FLOOR - TOL),
        "nominal_mean": nom["mean"], "nominal_ci_lo": nom["ci_lo"], "nominal_ci_hi": nom["ci_hi"],
        "ood_mean": ood["mean"], "ood_ci_lo": ood["ci_lo"], "ood_ci_hi": ood["ci_hi"],
    }


def _evaluate(per, hi_arm, lo_arm, threshold, guard_hi, guard_lo):
    prim = paired(per, hi_arm, lo_arm, "window_success_E", OOD)
    primary = hypothesis(prim["diff"], threshold)
    primary["n_pairs"], primary["n_dropped"] = prim["n_pairs"], prim["n_dropped"]
    nom = paired_diff(per, guard_hi, guard_lo, "ws", ["nominal"], drop_empty_window=False)
    ood = paired(per, guard_hi, guard_lo, "ws", OOD, drop_empty_window=True)
    g = guardrail(nom, ood["diff"])
    g["ood_n_pairs"], g["ood_n_dropped"] = ood["n_pairs"], ood["n_dropped"]
    status = "pass" if primary["passes"] and g["passes"] else "fail"
    return {"status": status, "primary": primary, "guardrail": g}


def _checkpoints(per, arms):
    cp = per[per["arm"].isin(arms) & (per["checkpoint"] != "none")]["checkpoint"]
    return set(cp.unique())


def _run(per, hi_arm, lo_arm, threshold, guard_hi, guard_lo, inert, not_measured):
    inert = set(inert)
    res = _evaluate(per, hi_arm, lo_arm, threshold, guard_hi, guard_lo)
    res["untested_checkpoints"] = sorted(inert)
    res["remaining"] = None
    all_cp = _checkpoints(per, {hi_arm, lo_arm, guard_hi, guard_lo})
    left = all_cp - inert
    if inert and left:
        sub = per[~per["checkpoint"].isin(inert)]
        rem = _evaluate(sub, hi_arm, lo_arm, threshold, guard_hi, guard_lo)
        rem["n_checkpoints"] = len(left)
        if not_measured:
            rem["status"] = "untested"
        res["remaining"] = rem
    if not_measured or (inert and not left):
        res["status"] = "untested"
    return res


def h_m1(per, inert=frozenset(), not_measured=False):
    """A1 - A0 pooled OOD window_success_E >= 0.030; not_measured is ignored."""
    return _run(per, "A1", "A0", H_M1_THRESHOLD, "A1", "A0", inert, False)


def h_m2(per, inert=frozenset(), not_measured=False):
    """A2 - A1 pooled OOD window_success_E >= 0.020; guardrail A2 - A0."""
    return _run(per, "A2", "A1", H_M2_THRESHOLD, "A2", "A0", inert, not_measured)


def h_m4(per, ref_arm):
    def blk(metric, modes):
        r = paired(per, "A2", ref_arm, metric, modes, drop_empty_window=(metric == "window_success_E"))
        s = _stats(r["diff"])
        s["n_pairs"], s["n_dropped"] = r["n_pairs"], r["n_dropped"]
        return s

    nom = ["nominal"]
    return {
        "nominal": {"ws": blk("ws", nom), "success_E": blk("success_E", nom)},
        "ood": {
            "ws": blk("ws", OOD),
            "window_success_E": blk("window_success_E", OOD),
            "success_E": blk("success_E", OOD),
        },
    }


def g_e4(per):
    sub = per[per["arm"].isin(["A1", "A2", "S5"])]
    cols = sub[["violations", "reserved_violations"]]
    if cols.isna().any().any():
        raise ValueError("NaN in violations or reserved_violations")
    return "unsafe" if bool((cols > 0).any().any()) else "safe"
