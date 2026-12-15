"""Diagnostic runner: are the slow loop's actions too weak? (findings F-32, F-35; P-065). Validation seeds 2000-2099 only.

Arms (all with the learned M3' fast loop of the three frozen checkpoints and the frozen hybrid trigger/thresholds):
  M2+M3'            trigger that cannot fire (default directive throughout)
  M2+M3'+M4'-Rule   unchanged config 9 (gamma 2.0, no reserved carrier, ttl 5)
  S1, S2, S3        config 9 plus stronger actions, see src/uavmec/control/m4_strong.py
Modes nominal, O1, O2, O3. Only the frozen hybrid trigger is implemented: no trigger reads the true OOD window label
(CLAUDE.md Rule 4). The trigger is an argument (`trigger_factory(checkpoint) -> trigger`). No LLM. Never overwrites.

  python scripts/r1_diag_m4.py --out results/r1_diag_m4_<date>
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import traceback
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
OOD = ["O1", "O2", "O3"]
CONFIG_INDEX = 9
M3, C9 = "M2+M3'", "M2+M3'+M4'-Rule"
ARMS = (M3, C9, "S1", "S2", "S3")
COLUMNS = ("arm", "mode", "checkpoint", "seed", "ws", "success_E", "success_I", "success_N", "window_success_E",
           "window_n_E", "violations", "cap_violations", "reserved_violations", "gamma_violations", "n_triggers",
           "n_directive_slots")
COUNTERS = ("violations", "cap_violations", "reserved_violations", "gamma_violations")
LABEL = "validation seeds 2000-2099, diagnostic, not a test result"


def check_seeds(seeds) -> list[int]:
    s = [int(x) for x in seeds]
    if not s or s != sorted(set(s)) or s[0] < VAL[0] or s[-1] > VAL[1]:
        raise ValueError("only unique, ascending validation seeds 2000-2099 are allowed")
    return s


def frozen_trigger(ck):
    """The frozen hybrid trigger with the thresholds of checkpoint `ck`."""
    from uavmec.control import m4

    return m4.trigger_from_thresholds(rt.THRESHOLDS, ck)


def run_arm(arm, mode, ck, seeds, trigger_factory=None, root=ROOT):
    """One continuous run (19.6b) of one (arm, mode, checkpoint): fresh env, learner, trigger. Rows of run_m4v2_episodes."""
    return run_arm_full(arm, mode, ck, seeds, trigger_factory, root)[0]


def run_arm_full(arm, mode, ck, seeds, trigger_factory=None, root=ROOT):
    """As run_arm, but returns (rows, slot records, trigger used)."""
    import e2_tune as e2

    from uavmec.agents import residual_m2 as r
    from uavmec.control import m4, m4_strong

    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    trigger_factory = trigger_factory or frozen_trigger
    env = rt.rb.f3.guard_test_env(rt.rb.f3.make_env(mode), mode)
    actor, _algo = e2._learner(str(Path(root) / ck), env)
    if arm == M3:  # no component can fire: default directive throughout
        trig, rule = m4.HybridTrigger(1e9, 1e9, 1e9, inert=("u", "v", "k")), r.rule_from_config(0)
    elif arm == C9:
        trig, rule = trigger_factory(ck), r.rule_from_config(CONFIG_INDEX)
    else:
        trig = trigger_factory(ck)
        rule, scale = m4_strong.arm_parts(arm)
        m4_strong.strengthen(actor, scale)
    rows, slots = r.run_m4v2_episodes(env, actor, list(seeds), trig, rule, rule)
    return rows, slots, trig


def _row(x, arm, mode, ck) -> dict:
    nan = float("nan")
    return {"arm": arm, "mode": mode, "checkpoint": ck, **{c: x.get(c, nan) for c in COLUMNS[3:]}}


def _diff(per, a, b, metric, modes, drop=False):
    return ra._diff(per, a, b, metric, modes, drop)


def differences(per, arms=ARMS, modes=MODES) -> dict:
    """Paired (by seed, mean over checkpoints) differences of S1-S3 against M2+M3' and against config 9, plus config 9 against
    M2+M3'. Per metric: nominal and pooled OOD (O1-O3); the window metric is OOD only (empty windows dropped)."""
    ood = [m for m in modes if m in OOD]
    out = {}
    pairs = [(a, ref, name) for a in arms if a.startswith("S") for ref, name in ((M3, M3), (C9, "config9"))]
    if C9 in arms and M3 in arms:
        pairs.append((C9, M3, M3))
    for a, ref, name in pairs:
        if a not in arms or ref not in arms:
            continue
        d = out[f"{'config9' if a == C9 else a}_minus_{name}"] = {}
        for m in ("ws", "success_E", "success_I", "success_N"):
            if "nominal" in modes:
                d[f"{m}_nominal"] = _diff(per, a, ref, m, ["nominal"])
            if ood:
                d[f"{m}_ood"] = _diff(per, a, ref, m, ood)
        if ood:
            d["window_success_E_ood"] = _diff(per, a, ref, "window_success_E", ood, True)
    return out


def _num(x):
    return None if x is None or not np.isfinite(x) else float(x)


def _inputs(extra=()):
    files = {"script": Path(__file__).resolve(), "m4_strong": ROOT / "src/uavmec/control/m4_strong.py",
             "residual_m2": ROOT / "src/uavmec/agents/residual_m2.py", "m4": ROOT / "src/uavmec/control/m4.py",
             "thresholds": rt.THRESHOLDS, "selection": rt.SELECTION, "env_config": rt.rb.CONFIG,
             **{c: ROOT / c / "final.pt" for c in rt.M3_RUNS}, **dict(extra)}
    return {k: rt._sha(p) for k, p in files.items() if Path(p).is_file()}


SLOT_COLUMNS = ("arm", "mode", "checkpoint", "seed", "t", "t_abs", "u", "v", "k", "full", "fired", "source", "gamma_emg")


def fire_counts(slots, trig) -> dict:
    """Fires by component from the slot records and the trigger's thresholds. A slot that fired is attributed to the
    components that hold at its (u, v, k, full): "u", "v", "k" if exactly one holds, "multiple" if several, "other" if
    none (should not happen). A trigger without `components` gives the total only."""
    fired = [x for x in slots if x["fired"]]
    out = {"total": len(fired)}
    comp = getattr(trig, "components", None)
    if comp is None:
        return out
    out |= {"u": 0, "v": 0, "k": 0, "multiple": 0, "other": 0}
    for x in fired:
        on = [n for n, v in comp(x["u"], x["v"], x["k"], x["full"]).items() if v]
        out["multiple" if len(on) > 1 else on[0] if on else "other"] += 1
    return out


def _unpack(res):
    """Runner result: rows, or (rows, slots) or (rows, slots, trigger)."""
    if isinstance(res, tuple):
        return res[0], (res[1] if len(res) > 1 else None), (res[2] if len(res) > 2 else None)
    return res, None, None


def check_pairing(runner, arms, modes, seeds, trigger_factory) -> None:
    """One seed per (arm, mode, checkpoint); window_n_E must be equal across arms. Rows are discarded."""
    seen = {}
    for arm in arms:
        for mode in modes:
            for ck in rt.M3_RUNS:
                x = _unpack(runner(arm, mode, ck, seeds[:1], trigger_factory))[0][0]["window_n_E"]
                ref = seen.setdefault((mode, ck), (arm, x))
                if not (ref[1] == x or (np.isnan(ref[1]) and np.isnan(x))):
                    raise ValueError(f"window_n_E differs between arms {ref[0]!r} and {arm!r} in {mode}, {ck}: "
                                     f"{ref[1]} vs {x} (pairing error)")


def _summary(per, fires) -> dict:
    out = {}
    for (a, m), g in per.groupby(["arm", "mode"]):
        n = len(g)
        out.setdefault(a, {})[m] = {"episodes": n, "mean_n_triggers": float(g["n_triggers"].mean()),
                                    "mean_n_directive_slots": float(g["n_directive_slots"].mean()),
                                    "fires_by_component": fires.get((a, m), {"total": int(g["n_triggers"].sum())})}
    return out


def run_diag(out, seeds=SEEDS, modes=MODES, arms=ARMS, trigger_factory=None, runner=None, check_inputs=True,
             check_pairs=True) -> dict:
    seeds, out, modes, arms = check_seeds(seeds), Path(out), list(modes), list(arms)
    if out.exists():
        raise FileExistsError(f"output directory exists: {out}")
    if not modes or any(m not in MODES for m in modes) or not arms or any(a not in ARMS for a in arms):
        raise ValueError(f"unknown or empty modes or arms; modes {MODES}, arms {ARMS}")
    if runner is None and rt.preflight(rt.THRESHOLDS, rt.SELECTION) != CONFIG_INDEX:
        raise ValueError(f"selected configuration is not {CONFIG_INDEX}")
    runner = runner or (lambda arm, mode, ck, sd, tf: run_arm_full(arm, mode, ck, sd, tf))
    man = {"label": LABEL, "llm_client": "none", "seeds": seeds, "modes": modes, "arms": arms,
           "git_commit": rt._git(["rev-parse", "HEAD"]).strip(),
           "git_dirty": bool(rt._git(["status", "--porcelain", "--untracked-files=no"]).strip()),
           "git_status_porcelain": rt._git(["status", "--porcelain"]).splitlines(),
           "trigger": "frozen hybrid trigger, thresholds " + ("injected" if trigger_factory else "r1_thresholds_2026-12-14"),
           "config_index": CONFIG_INDEX, "inputs_sha256": _inputs() if check_inputs else {},
           "versions": {"python": platform.python_version(), "numpy": np.__version__},
           "timestamp": datetime.now(UTC).isoformat(), "completed": False}
    out.mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    try:
        if check_pairs:
            check_pairing(runner, arms, modes, seeds, trigger_factory)
        rows, fires, first = [], {}, True
        for arm in arms:
            for mode in modes:
                for ck in rt.M3_RUNS:
                    job_rows, slots, trig = _unpack(runner(arm, mode, ck, seeds, trigger_factory))
                    new = [_row(x, arm, mode, ck) for x in job_rows]
                    rows += new
                    pd.DataFrame(new, columns=list(COLUMNS)).to_csv(out / "per_episode.partial.csv", mode="a",
                                                                    header=first, index=False)
                    if slots is not None:
                        sl = pd.DataFrame([{"arm": arm, "mode": mode, "checkpoint": ck, **x} for x in slots],
                                          columns=list(SLOT_COLUMNS))
                        sl.to_csv(out / "per_slot.csv", mode="a", header=first, index=False)
                        f = fire_counts(slots, trig)
                        acc = fires.setdefault((arm, mode), {})
                        for k_, v_ in f.items():
                            acc[k_] = acc.get(k_, 0) + v_
                    first = False
        per = pd.DataFrame(rows, columns=list(COLUMNS))
        per.to_csv(out / "per_episode.csv", index=False)
        means = {a: {m: {c: _num(g[c].mean()) for c in ("ws", "success_E", "success_I", "success_N", "window_success_E")}
                     for m, g in x.groupby("mode")} for a, x in per.groupby("arm")}
        g_e4 = {a: {c: int(x[c].sum()) for c in COUNTERS} | {"rows": len(x)} for a, x in per.groupby("arm")}
        rep = {"label": LABEL, "differences": differences(per, arms, modes), "means": means, "g_e4": g_e4,
               "g_e4_safe": all(v[c] == 0 for v in g_e4.values() for c in COUNTERS), "slow_loop": _summary(per, fires)}
        (out / "report.json").write_text(json.dumps(rep, indent=2, default=float))
    except Exception:
        (out / "errors.txt").write_text(traceback.format_exc())
        man["finished"] = datetime.now(UTC).isoformat()
        (out / "manifest.json").write_text(json.dumps(man, indent=2))
        raise
    man.update(completed=True, n_rows=len(rows), finished=datetime.now(UTC).isoformat())
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Diagnostic of stronger slow-loop actions on validation seeds 2000-2099")
    ap.add_argument("--out", required=True, help="new output directory")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    a = ap.parse_args(argv)
    print(json.dumps(run_diag(a.out, a.seeds, a.modes, a.arms), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
