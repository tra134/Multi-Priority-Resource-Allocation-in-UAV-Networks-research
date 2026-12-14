"""Phase 1 runner of direction (g) (spec 20.6 (f)): arms 1-6 and X1 on 9000-9099, modes nominal, O1, O2, O3.

Arms (spec 20.4): "UB-H-prio", "M2", "MAPPO", "PD-ES-MAPPO" (arms 1-4, reused from scripts/r1_baselines.py), "M2+M3'"
(arm 5: default directive, trigger that cannot fire), "M2+M3'+M4'-Rule" (arm 6: per-checkpoint thresholds, configuration of
selection.json, A-78/A-82) and "X1" (plain M2 + M4'-Rule, same configuration, X1 thresholds entry of A-81; u untested).
Learned arms run per M3' checkpoint results/r1_m3_train_2026-12-14/seed{0,1,2} (A-80); one continuous run per
(arm, mode, checkpoint) over the given seeds with a fresh env and learner; env per mode as f3_test.make_env.
Output: per_episode.csv (one row per arm, mode, checkpoint, seed; the per-episode mean over checkpoints is left to the
analysis), manifest.json. No LLM, no network (llm_client "none").

Without --final-test only 1000-1099 and 2000-2099 are allowed (smoke). --final-test opens 9000-9099 and needs --frozen
<record.json>, a JSON object with exactly these keys checked (others are ignored):
  script_sha256       sha256 of scripts/r1_test.py
  thresholds_sha256   sha256 of the thresholds.json used
  selection_sha256    sha256 of the selection.json used
  checkpoints_sha256  {run path: sha256 of <run path>/final.pt} for results/r1_m3_train_2026-12-14/seed{0,1,2}
  files_sha256        {path relative to the repo root: sha256} for every path of FROZEN_FILES: the 6 baseline
                      checkpoints results/e2_runs_2026-12-01/{mappo,fast_loop}_v3_3_seed{0,1,2}/final.pt, scripts/r1_baselines.py,
                      src/uavmec/agents/residual_m2.py, src/uavmec/control/m4.py, configs/lin2025_v3_3.yaml,
                      results/f3_reselect_2026-12-02/heuristic/selection_heuristic.json
A missing key, a missing file or any mismatch refuses the run. Also required:
git tag r1-frozen equal to HEAD, a clean tracked tree; all checks run before any episode. Seeds 5000-8099 are always refused.

  python scripts/r1_test.py --out <new dir> --seeds 1000 --modes nominal O1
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

import r1_baselines as rb  # arms 1-4 (frozen reuse); imports f3_test

ARMS = ("UB-H-prio", "M2", "MAPPO", "PD-ES-MAPPO", "M2+M3'", "M2+M3'+M4'-Rule", "X1")
MODES = rb.MODES
COLUMNS = ("arm", "mode", "checkpoint", "seed", "ws", "success_E", "window_success_E", "window_n_E", "violations",
           "cap_violations", "reserved_violations", "gamma_violations", "n_triggers")
M3_RUNS = tuple(f"results/r1_m3_train_2026-12-14/seed{i}" for i in range(3))  # A-80
THRESHOLDS = ROOT / "results/r1_thresholds_2026-12-14/thresholds.json"
SELECTION = ROOT / "results/r1_select_rule_2026-12-14/selection.json"
X1_KEY = "X1"  # entry of thresholds.json (A-81)
CLOSED = range(5000, 8100)  # spec 20.1
FRESH_TEST = (9000, 9099)
SMOKE = ((1000, 1099), (2000, 2099))
FROZEN_FILES = (*(f"results/e2_runs_2026-12-01/{n}_v3_3_seed{i}/final.pt" for n in ("mappo", "fast_loop") for i in range(3)),
                "scripts/r1_baselines.py", "src/uavmec/agents/residual_m2.py", "src/uavmec/control/m4.py",
                "configs/lin2025_v3_3.yaml", "results/f3_reselect_2026-12-02/heuristic/selection_heuristic.json")
MANIFEST_FILES = (*FROZEN_FILES, "scripts/f3_test.py", "scripts/r1_analyse.py")  # hashed in the manifest if present
_M3_ARMS = ("M2+M3'", "M2+M3'+M4'-Rule")
_NOCK = "-"


def _git(args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_seeds(seeds, final_test=False, frozen=None, git=None) -> None:
    """Unique, ascending. 5000-8099 always refused. Without final_test only 1000-1099 and 2000-2099. With final_test only
    9000-9099 and: existing frozen record, tag r1-frozen exists and equals HEAD, tracked tree clean (spec 20.1, 20.6 (e))."""
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise ValueError("no seeds")
    if len(set(seeds)) != len(seeds) or seeds != sorted(seeds):
        raise ValueError("seeds must be unique and strictly ascending")
    if any(s in CLOSED for s in seeds):
        raise ValueError("seeds in 5000-8099 are closed permanently (spec 20.1)")
    in_fresh = [FRESH_TEST[0] <= s <= FRESH_TEST[1] for s in seeds]
    if not final_test:
        if any(in_fresh):
            raise ValueError("seeds 9000-9099 need --final-test (spec 20.1)")
        if not all(any(lo <= s <= hi for lo, hi in SMOKE) for s in seeds):
            raise ValueError("without --final-test only seeds 1000-1099 and 2000-2099 are allowed")
        return
    if not all(in_fresh):
        raise ValueError("--final-test opens seeds 9000-9099 only")
    if frozen is None or not Path(frozen).is_file():
        raise ValueError("--final-test needs an existing frozen record file (--frozen, spec 20.6 (e))")
    git = git or _git
    try:
        tag = git(["rev-parse", "r1-frozen^{commit}"]).strip()
    except Exception as e:
        raise ValueError("--final-test needs git tag r1-frozen, which does not exist") from e
    if git(["rev-parse", "HEAD"]).strip() != tag:
        raise ValueError("HEAD is not the r1-frozen commit")
    if git(["status", "--porcelain", "--untracked-files=no"]).strip():
        raise ValueError("tracked files are modified")
    if seeds != list(range(FRESH_TEST[0], FRESH_TEST[1] + 1)):  # spec 20.3: 100 episodes per mode
        raise ValueError("--final-test needs exactly the 100 seeds 9000..9099")


def verify_record(frozen, thresholds, selection, root, script, runs=M3_RUNS) -> dict:
    """The record's sha256 of this script, thresholds.json, selection.json and the final.pt of every M3' run must equal
    the files on disk. Returns the record."""
    try:
        rec = json.loads(Path(frozen).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"cannot read frozen record {frozen}: {e}") from e
    if not isinstance(rec, dict):
        raise TypeError("frozen record is not a JSON object")
    checks = [("script_sha256", script), ("thresholds_sha256", thresholds), ("selection_sha256", selection)]
    for key, path in checks:
        if rec.get(key) != _sha(path):
            raise ValueError(f"frozen record {key} does not match {path}")
    cks = rec.get("checkpoints_sha256")
    if not isinstance(cks, dict):
        raise TypeError("frozen record has no checkpoints_sha256")
    for run in runs:
        p = Path(root) / run / "final.pt"
        if cks.get(run) is None or not p.is_file() or cks[run] != _sha(p):
            raise ValueError(f"frozen record checkpoint sha256 does not match {p}")
    fs = rec.get("files_sha256")
    if not isinstance(fs, dict):
        raise ValueError("frozen record has no files_sha256 dict")  # noqa: TRY004
    for rel in FROZEN_FILES:
        p = Path(root) / rel
        if fs.get(rel) is None or not p.is_file() or fs[rel] != _sha(p):
            raise ValueError(f"frozen record files_sha256 entry missing or not matching for {rel}")
    return rec


def load_selection(path) -> int:
    """selected_config_index of selection.json, checked against M4_RULE_GRID (A-78)."""
    from uavmec.agents.residual_m2 import M4_RULE_GRID

    d = json.loads(Path(path).read_text())
    i = d.get("selected_config_index")
    if not isinstance(i, int) or not 0 <= i < len(M4_RULE_GRID):
        raise ValueError(f"selected_config_index {i!r} is not in 0..{len(M4_RULE_GRID) - 1}")
    if list(M4_RULE_GRID[i]) != list(d.get("selected_gamma_r_ttl", [])):
        raise ValueError("selected_gamma_r_ttl does not match M4_RULE_GRID[selected_config_index]")
    return i


def plan(arms, modes):
    """Jobs (arm, mode, checkpoint) in arm, mode, checkpoint order; checkpoint '-' where the arm has none."""
    jobs = []
    for arm in arms:
        cks = rb.CHECKPOINTS.get(arm, M3_RUNS if arm in _M3_ARMS else (_NOCK,))
        jobs += [(arm, m, c) for m in modes for c in cks]
    return jobs


def normalise(row, arm, mode, ck) -> dict:
    """One output row with exactly COLUMNS. Missing values are NaN (not measured by the arm), n_triggers 0 (no slow loop)."""
    nan = float("nan")
    out = {"arm": arm, "mode": mode, "checkpoint": ck, "seed": int(row["seed"])}
    for c in COLUMNS[4:]:
        out[c] = row.get(c, 0 if c == "n_triggers" else nan)
    return out


def _residual_rows(arm, mode, seeds, ck, thresholds, cfg_index, root):
    """Arms 5, 6 and X1 via run_m4v2_episodes, built as scripts/r1_select_rule.default_evaluator (env per mode)."""
    import e2_tune as e2
    import f3_test as f3

    from uavmec.agents import residual_m2 as r
    from uavmec.control import m4

    env = f3.guard_test_env(f3.make_env(mode), mode)
    if arm == "X1":
        actor, trig = r.M2Acting(env), m4.trigger_from_thresholds(thresholds, X1_KEY)
    else:
        actor, _algo = e2._learner(str(Path(root) / ck), env)
        trig = m4.trigger_from_thresholds(thresholds, ck) if arm == "M2+M3'+M4'-Rule" else None
    if arm == "M2+M3'":  # no component can fire: default directive throughout
        trig, rule = m4.HybridTrigger(1e9, 1e9, 1e9, inert=("u", "v", "k")), r.rule_from_config(0)
    else:
        rule = r.rule_from_config(cfg_index)
    rows, _slots = r.run_m4v2_episodes(env, actor, list(seeds), trig, rule, rule)
    return rows


def preflight(thresholds, selection, root=None, runs=M3_RUNS) -> int:
    """Everything the real runner needs, checked before any output exists: all 9 final.pt (3 M3' + 6 baselines),
    thresholds entries of the M3' runs and X1 (m4.load_thresholds), selection.json, the M2 selection, the config.
    Returns the selected configuration index. Raises on any failure."""
    from uavmec.control import m4

    root = Path(root or ROOT)
    cks = [*runs, *(c for a in ("MAPPO", "PD-ES-MAPPO") for c in rb.CHECKPOINTS[a])]
    miss = [str(root / c / "final.pt") for c in cks if not (root / c / "final.pt").is_file()]
    if miss:
        raise FileNotFoundError(f"missing checkpoint final.pt: {miss}")
    for key in (*runs, X1_KEY):
        m4.load_thresholds(thresholds, key)
    idx = load_selection(selection)
    rb._check_m2_selection()
    rb._check_config()
    return idx


def default_runner_factory(thresholds, selection, root):
    """The real runner (arm, mode, seeds, checkpoint) -> per-episode rows."""
    rb._check_config()
    idx = load_selection(selection)

    def run(arm, mode, seeds, ck):
        if arm in rb.ARMS:
            return rb.default_runner(arm, mode, seeds, None if ck == _NOCK else ck)
        return _residual_rows(arm, mode, seeds, ck, thresholds, idx, root)

    return run


def run_test(out_dir, seeds, modes=MODES, arms=ARMS, final_test=False, frozen=None, thresholds=THRESHOLDS,
             selection=SELECTION, runner=None, git=None, root=None, script=None, runs=M3_RUNS) -> dict:
    """Guard, then one continuous run per job. A crash leaves manifest.json with completed false (and no per_episode.csv)."""
    import numpy
    import pandas as pd
    import torch

    seeds, out_dir, modes, arms = [int(s) for s in seeds], Path(out_dir), list(modes), list(arms)
    git, root, script = git or _git, Path(root or ROOT), Path(script or Path(__file__).resolve())
    check_seeds(seeds, final_test, frozen, git)
    bad = [a for a in arms if a not in ARMS] + [m for m in modes if m not in MODES]
    if bad or not arms or not modes:
        raise ValueError(f"unknown or empty arms or modes: {bad}")
    rec = verify_record(frozen, thresholds, selection, root, script, runs) if final_test else None
    if out_dir.exists():
        raise FileExistsError(f"output directory exists: {out_dir}")
    if runner is None:
        preflight(thresholds, selection, root, runs)  # before any output exists
        runner = default_runner_factory(thresholds, selection, root)
    jobs = plan(arms, modes)
    from uavmec.agents.residual_m2 import M4_RULE_GRID

    sel_idx, hsel = load_selection(selection), rb.f3.SEL / "heuristic" / "selection_heuristic.json"
    ck_files = {c: root / c / "final.pt" for a in arms if a in _M3_ARMS for c in runs}
    ck_files.update({c: root / c / "final.pt" for a in arms if a in rb.CHECKPOINTS for c in rb.CHECKPOINTS[a]})
    manifest = {"git_commit": git(["rev-parse", "HEAD"]).strip(),
                "git_dirty": bool(git(["status", "--porcelain", "--untracked-files=no"]).strip()),
                "git_status_porcelain": git(["status", "--porcelain"]).splitlines(), "seeds": seeds, "modes": modes,
                "arms": arms, "n_jobs": len(jobs), "final_test": bool(final_test),
                "record_sha256": None if frozen is None else _sha(frozen), "record_checked": rec is not None,
                "thresholds": str(thresholds), "thresholds_sha256": _sha(thresholds), "selection": str(selection),
                "selection_sha256": _sha(selection), "script_sha256": _sha(script), "llm_client": "none",
                "checkpoints_sha256": {c: _sha(p) for c, p in ck_files.items() if p.is_file()},
                "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": numpy.__version__},
                "config": str(rb.CONFIG), "config_sha256": _sha(rb.CONFIG) if rb.CONFIG.is_file() else None,
                "heuristic_selection_sha256": _sha(hsel) if hsel.is_file() else None, "m2_config": list(rb.M2_CONFIG),
                "selected_config_index": sel_idx, "selected_gamma_r_ttl": list(M4_RULE_GRID[sel_idx]),
                "files_sha256": {f: _sha(root / f) if (root / f).is_file() else None for f in MANIFEST_FILES},
                "n_rows": None, "timestamp": datetime.now(UTC).isoformat(), "completed": False}
    out_dir.mkdir(parents=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))  # stays completed false unless all jobs finish
    try:
        rows = [normalise(r, arm, mode, ck) for arm, mode, ck in jobs for r in runner(arm, mode, seeds, ck)]
        pd.DataFrame(rows, columns=list(COLUMNS)).to_csv(out_dir / "per_episode.csv", index=False)
    except Exception:  # noqa: BLE001 (a crash voids the run; recorded, not hidden)
        (out_dir / "errors.txt").write_text(traceback.format_exc())
        manifest["finished"] = datetime.now(UTC).isoformat()
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        return {"completed": False}
    manifest.update(completed=True, n_rows=len(rows), finished=datetime.now(UTC).isoformat())
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return {"completed": True}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 1 runner of spec 20.6 (f)")
    ap.add_argument("--out", required=True, help="new output directory (never overwritten)")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    ap.add_argument("--final-test", action="store_true", help="open 9000-9099 (needs --frozen, tag r1-frozen)")
    ap.add_argument("--frozen", default=None, help="frozen record json")
    ap.add_argument("--thresholds", default=str(THRESHOLDS))
    ap.add_argument("--selection", default=str(SELECTION))
    a = ap.parse_args(argv)
    try:
        res = run_test(a.out, a.seeds, a.modes, a.arms, a.final_test, a.frozen, a.thresholds, a.selection)
    except Exception:  # noqa: BLE001
        print(traceback.format_exc(), file=sys.stderr)
        print(json.dumps({"completed": False}))
        return 1
    print(json.dumps(res))
    return 0 if res["completed"] else 1


if __name__ == "__main__":
    sys.exit(main())
