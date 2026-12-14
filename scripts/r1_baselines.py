"""Non-trained baseline arms of spec 20.4 (arms 1-4): UB-H-prio, M2, MAPPO, PD-ES-MAPPO.

Reuses scripts/f3_test.py (frozen) for the env builder, UB-H-prio, M2 and the episode metrics; nothing is
reimplemented. Learned arms are averaged per episode over their 3 checkpoints, as in 19.7. No LLM, no network.
Seeds 5000-8099 are refused always (closed); 9000-9099 only with --allow-test and an existing frozen record.
"""

import argparse
import hashlib
import json
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import f3_test as f3  # frozen under tag f3-frozen; imported, not modified

ARMS = ("UB-H-prio", "M2", "MAPPO", "PD-ES-MAPPO")  # spec 20.4 arms 1-4
MODES = f3.MODES  # nominal, O1, O2, O3
M2_CONFIG = (2, 3, 2)  # spec 20.2: DecOpportunisticPacedPrio(m, k, s)
_RUNS = "results/e2_runs_2026-12-01"
CHECKPOINTS = {
    "MAPPO": [f"{_RUNS}/mappo_v3_3_seed{i}" for i in range(3)],
    "PD-ES-MAPPO": [f"{_RUNS}/fast_loop_v3_3_seed{i}" for i in range(3)],
}
CONFIG = ROOT / "configs" / "lin2025_v3_3.yaml"
CLOSED = range(5000, 8100)  # spec 20.1: closed permanently
FRESH_TEST = range(9000, 9100)  # spec 20.1: opened only after tag r1-frozen
METRICS = ("ws", "success_E", "window_success_E", "window_n_E")


def check_seeds(seeds, allow_test=False, record=None, git=None) -> None:
    """Seeds must be unique and ascending. Refuse 5000-8099 always. Refuse 9000-9099 unless allow_test, `record` is
    an existing file, git tag r1-frozen exists, HEAD equals it and the tracked tree is clean (as f3_test, 19.7d)."""
    seeds = [int(s) for s in seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate seeds")
    if seeds != sorted(seeds):
        raise ValueError("seeds must be in strictly ascending order")
    if any(s in CLOSED for s in seeds):
        raise ValueError("seeds in 5000-8099 are closed permanently (spec 20.1)")
    if any(s in FRESH_TEST for s in seeds):
        if not allow_test:
            raise ValueError("seeds 9000-9099 need --allow-test (spec 20.1)")
        if record is None or not Path(record).is_file():
            raise ValueError("seeds 9000-9099 need an existing frozen record file (spec 20.6 (e))")
        git = git or f3._git
        try:
            tag = git(["rev-parse", "r1-frozen^{commit}"]).strip()
        except Exception as e:
            raise ValueError("seeds 9000-9099 need git tag r1-frozen, which does not exist") from e
        if git(["rev-parse", "HEAD"]).strip() != tag:
            raise ValueError("seeds 9000-9099: HEAD is not the r1-frozen commit")
        if git(["status", "--porcelain", "--untracked-files=no"]).strip():
            raise ValueError("seeds 9000-9099: tracked files are modified")


def _check_config() -> None:
    """The env builder (f3.make_env -> e2_tune.CONFIG) and the manifest must use one config file."""
    import e2_tune

    if Path(e2_tune.CONFIG).resolve() != CONFIG.resolve():
        raise RuntimeError(f"env CONFIG {e2_tune.CONFIG} differs from manifest CONFIG {CONFIG}")


def _check_m2_selection() -> None:
    """f3_test reads the M2 configuration from the stored selection file; it must be (2, 3, 2) (spec 20.2)."""
    c = json.loads((f3.SEL / "heuristic" / "selection_heuristic.json").read_text())["choice"]
    if (c["m"], c["k"], c["s"]) != M2_CONFIG:
        raise RuntimeError(f"stored heuristic selection {(c['m'], c['k'], c['s'])} is not M2 {M2_CONFIG}")


def _learned_rows(mode, seeds, checkpoint):
    """One checkpoint, no slow loop and no shield beyond the learner's own (spec 20.4 arms 3-4); as e2_tune._job."""
    import f3_reselect as f3r

    from uavmec.control.two_timescale import SlowLoop, run_episodes

    env = f3.guard_test_env(f3.make_env(mode), mode)
    lrn, _algo = f3r.e2._learner(str(f3r._abs(checkpoint)), env)
    rows, _ = run_episodes(env, lrn, list(seeds), SlowLoop("none"))
    return rows


def default_runner(arm, mode, seeds, checkpoint):
    """Per-episode rows of one (arm, mode, checkpoint) job."""
    if arm == "UB-H-prio":
        return f3.run_reference("UB-H-prio", mode, seeds)
    if arm == "M2":
        _check_m2_selection()
        return f3.run_reference("DecOppPacedPrio", mode, seeds)
    if arm in CHECKPOINTS:
        return _learned_rows(mode, seeds, checkpoint)
    raise ValueError(f"unknown arm {arm!r}")


def average_over_checkpoints(df):
    """Per-episode mean over checkpoints (19.7): one row per (arm, mode, seed); NaN-only stays NaN."""
    cols = [c for c in METRICS if c in df]
    out = df.groupby(["arm", "mode", "seed"], sort=True, as_index=False)[cols].mean()
    out.insert(3, "checkpoint", "mean")
    return out


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run_baselines(out_dir, seeds, modes=MODES, arms=ARMS, checkpoints=None, allow_test=False, record=None,
                  runner=None) -> dict:
    """Run the arms and write per_episode.csv (one row per checkpoint), per_episode_mean.csv and manifest.json."""
    import pandas as pd

    seeds, out_dir = [int(s) for s in seeds], Path(out_dir)
    check_seeds(seeds, allow_test, record)
    _check_config()
    bad = [a for a in arms if a not in ARMS] + [m for m in modes if m not in MODES]
    if bad:
        raise ValueError(f"unknown arms or modes: {bad}")
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise FileExistsError(f"output directory exists and is not empty: {out_dir}")
    cks = CHECKPOINTS if checkpoints is None else checkpoints
    runner = runner or default_runner
    ck_files = {c: ROOT / c / "final.pt" for a in arms if a in CHECKPOINTS for c in cks[a]}
    missing = [str(p) for p in ck_files.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing checkpoint final.pt: {missing}")
    sel = f3.SEL / "heuristic" / "selection_heuristic.json"
    started = datetime.now(UTC).isoformat()
    rows = []
    for arm in arms:
        for mode in modes:
            for ck in (cks[arm] if arm in CHECKPOINTS else [None]):
                for r in runner(arm, mode, seeds, ck):
                    rows.append({**r, "arm": arm, "mode": f3._LONG[mode], "checkpoint": ck or "none"})
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["arm", "mode", "checkpoint", "seed", *METRICS]
    df = pd.DataFrame(rows, columns=None if rows else cols)
    for c in METRICS:  # UB-H-prio has no per-class outcomes: those columns are NaN, not estimated
        if c not in df:
            df[c] = float("nan")
    df = df.sort_values(["arm", "mode", "checkpoint", "seed"], kind="stable").reset_index(drop=True)
    df.to_csv(out_dir / "per_episode.csv", index=False)
    mean = average_over_checkpoints(df) if rows else pd.DataFrame(columns=cols)
    mean.to_csv(out_dir / "per_episode_mean.csv", index=False)
    manifest = {"config": str(CONFIG), "config_sha256": _sha(CONFIG), "git_commit": f3._git(["rev-parse", "HEAD"]).strip(),
                "seeds": seeds, "arms": list(arms), "modes": list(modes), "m2_config": list(M2_CONFIG),
                "checkpoints": {a: list(cks[a]) for a in arms if a in CHECKPOINTS},
                "git_dirty": bool(f3._git(["status", "--porcelain", "--untracked-files=no"]).strip()),
                "selection_heuristic_sha256": _sha(sel), "allow_test": bool(allow_test),
                "record": None if record is None else str(record),
                "checkpoints_sha256": {c: _sha(p) for c, p in ck_files.items()},
                "llm_client": "none", "timestamp": started, "finished": datetime.now(UTC).isoformat(),
                "n_rows": len(df)}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Non-trained baseline arms of spec 20.4 (UB-H-prio, M2, MAPPO, PD-ES-MAPPO)")
    ap.add_argument("--out", required=True, help="output directory (must not exist or be empty)")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    ap.add_argument("--allow-test", action="store_true", help="needed for 9000-9099, together with --record")
    ap.add_argument("--record", default=None, help="frozen record file (spec 20.6 (e)); must exist for 9000-9099")
    a = ap.parse_args(argv)
    try:
        run_baselines(a.out, a.seeds, a.modes, a.arms, allow_test=a.allow_test, record=a.record)
    except Exception:  # noqa: BLE001 (one failure line, exit 1)
        print(traceback.format_exc(), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
