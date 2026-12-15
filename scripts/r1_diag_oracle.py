"""DIAGNOSTIC, uses the true OOD label (A-90), not a method. Spec 20.10 S-G2, oracle trigger x {config 9, S1, S2, S3}.

Thin runner over scripts/r1_diag_m4.py (imported, unchanged): each (arm, mode, checkpoint) run gets an OracleTrigger built
from the schedule of its own mode and the seed list, through a runner closure. Validation seeds 2000-2099 only. The arm
M2+M3' (trigger cannot fire) is run as the reference of the differences. No LLM. Never overwrites.

  python scripts/r1_diag_oracle.py --out results/r1_diag_oracle_<date>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import r1_diag_m4 as d4

MODES, VAL = d4.MODES, d4.VAL
SEEDS = list(range(VAL[0], VAL[1] + 1))
ARMS = (d4.M3, d4.C9, "S1", "S2", "S3")  # reference, then oracle x {config 9, S1, S2, S3}
LABEL = "DIAGNOSTIC, uses the true OOD label (A-90), not a method; validation seeds 2000-2099"
NOTE = "diagnostic, uses the true OOD label (A-90), not a method"
check_seeds = d4.check_seeds


def oracle_runner(arm, mode, ck, seeds, _trigger_factory=None):
    """Runner for r1_diag_m4.run_diag: the trigger of the arm is an OracleTrigger for (mode, seeds)."""
    import f3_test as f3

    from uavmec.control.oracle_trigger import OracleTrigger, build_schedule

    holder = []

    def factory(_ck):
        sch = build_schedule(lambda: f3.guard_test_env(f3.make_env(mode), mode), seeds, mode)
        env_cfg = f3.make_env(mode).cfg
        holder.append(OracleTrigger(sch, n_slots=env_cfg.n_slots, ttl_slots=5))
        return holder[-1]

    rows, slots, trig = d4.run_arm_full(arm, mode, ck, seeds, factory)
    for t in holder:  # one call per slot, one fire per window, or the run is void (also for the one-seed pairing call)
        t.check_complete()
    return rows, slots, trig  # trig is None for the reference arm; no `components` method: totals only


def _annotate(out: Path) -> None:
    for name in ("manifest.json", "report.json"):
        p = out / name
        if p.is_file():
            x = json.loads(p.read_text())
            x.update(label=LABEL, note=NOTE, oracle_trigger="OracleTrigger, schedule from info['ood']['start'] (A-90)",
                     oracle_trigger_sha256=d4.rt._sha(ROOT / "src/uavmec/control/oracle_trigger.py"),
                     runner_sha256=d4.rt._sha(Path(__file__).resolve()))
            if name == "manifest.json":
                x["trigger"] = "oracle (reads the true OOD window label), arm M2+M3' uses a trigger that cannot fire"
            p.write_text(json.dumps(x, indent=2))


def _label_first(out: Path, runner):
    """Wrap the runner so that its first call (before any episode) labels the folder; the annotation is repeated at the end."""
    done = []

    def wrapped(*a):
        if not done:
            _annotate(out)
            (out / "DIAGNOSTIC.txt").write_text(NOTE + "\n")
            done.append(1)
        return runner(*a)

    return wrapped


def run_oracle(out, seeds=SEEDS, modes=MODES, arms=ARMS, runner=None, check_inputs=True) -> dict:
    seeds = check_seeds(seeds)
    if runner is None and d4.rt.preflight(d4.rt.THRESHOLDS, d4.rt.SELECTION) != d4.CONFIG_INDEX:
        raise ValueError(f"selected configuration is not {d4.CONFIG_INDEX}")
    try:
        rep = d4.run_diag(out, seeds, modes, arms, trigger_factory=None,
                          runner=_label_first(Path(out), runner or oracle_runner),
                          check_inputs=check_inputs)
    finally:
        if Path(out).is_dir():
            _annotate(Path(out))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Oracle-trigger diagnostic (A-90), validation seeds 2000-2099")
    ap.add_argument("--out", required=True, help="new output directory")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    a = ap.parse_args(argv)
    print(json.dumps(run_oracle(a.out, a.seeds, a.modes, a.arms), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
