"""One run on the closed test seeds 9000-9099 for S-G1 and S-G3 (spec 20.10, A-89, A-92). Post hoc and descriptive.

Arms (four, nothing else): DecOppPaced = DecOpportunisticPaced(2, 2); Lyapunov (A-92) with the V of the selection file;
MAPPO-GRU (A-89, results/r1_ext_train_2026-12-15/mappo_gru_seed{0,1,2}); PD-ES-MAPPO-GRU
(results/f2_runs_2026-12-02/fast_loop_gru_seed{0,1,2}). The two learned arms run without a slow loop, as arms 3 and 4 of
scripts/r1_baselines.py (per checkpoint, one continuous run per (arm, mode, checkpoint), fresh env and learner; the
recurrent learners reset their hidden state whenever env.t == 0). Modes nominal, O1, O2, O3. The stored Phase 1 rows
of M2 + M3' (results/r1_test_phase1_2026-12-14) are NOT re-run; `analyse` pairs by seed.

  1. commit everything (code review and full tests done, clean tracked tree)      -- a commit after step 2 voids the record
  2. python scripts/r1_ext_test.py freeze --out results/r1_ext_frozen_<date>/frozen.json --v-selection <selection.json>
  3. git tag r1-ext-frozen on HEAD
  4. python scripts/r1_ext_test.py check --frozen results/r1_ext_frozen_<date>/frozen.json
  5. HUMAN approval of the opening
  6. python scripts/r1_ext_test.py run --final-test --frozen <frozen.json> --out results/r1_ext_test_<date>
  7. python scripts/r1_ext_test.py analyse ...
     python scripts/r1_ext_test.py analyse --run results/r1_ext_test_<date> --out results/r1_ext_analysis_<date>

Without --final-test `run` accepts only seeds 1000-1099 and 2000-2099 (smoke, not evidence). Seeds 5000-8099 are always
refused. --final-test runs exactly 9000..9099 and needs, all checked BEFORE the once-only marker: tag r1-ext-frozen =
HEAD, a clean tracked tree, a record whose commit and sha256 values match, a passed `check` for this record, no earlier
marker, a new output directory, and a probe: every (arm, mode, checkpoint) is built and run for one episode on seed 1000
(rows discarded), window_n_E must agree across arms, a probe file must be writable where the output goes, and the disk must
have MIN_FREE_BYTES free. The marker (MARKER, outside the output folder) is written just before the first test episode with
voided true; the manifest too. Both turn to false only on completion. KeyboardInterrupt, SIGTERM (turned into SystemExit)
and any exception are recorded and re-raised or reported; a hard kill leaves voided true. The opening is then used up.
Reporting: pooled OOD ws and success_E keep all episodes; the window metric drops episodes with an empty window.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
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

A_IDS = ["A-89", "A-92"]
TAG = "r1-ext-frozen"
ARMS = ("DecOppPaced", "Lyapunov", "MAPPO-GRU", "PD-ES-MAPPO-GRU")
GRU_ARMS = ("MAPPO-GRU", "PD-ES-MAPPO-GRU")
MODES = rt.rb.MODES
TEST_SEEDS = list(range(9000, 9100))
CHECK_SEEDS = list(range(2000, 2010))
CLOSED = range(5000, 8100)
SMOKE = ((1000, 1099), (2000, 2099))
MIN_FREE_BYTES = 500 * 2**20
PROBE_SEED = 1000
V_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)  # A-92
M3 = "M2+M3'"
CHECKPOINTS = {
    "MAPPO-GRU": tuple(f"results/r1_ext_train_2026-12-15/mappo_gru_seed{i}" for i in range(3)),
    "PD-ES-MAPPO-GRU": tuple(f"results/f2_runs_2026-12-02/fast_loop_gru_seed{i}" for i in range(3)),
}
PHASE1 = ROOT / "results/r1_test_phase1_2026-12-14/per_episode.csv"
STORED_VAL = ROOT / "results/r1_supp_compare_2026-12-15/per_episode.csv"
MARKER = ROOT / "results" / "R1_EXT_TEST_OPENED.json"  # fixed place, outside any output folder
LABEL_TEST = "post hoc, descriptive; seeds already opened for Phase 1 and Phase 2"
POOLING_NOTE = ("Pooled OOD ws and success_E keep all episodes (3 modes x 100 seeds, none dropped); the window metric "
                "window_success_E drops episodes with an empty window (n_dropped in each comparison), as in "
                "scripts/r1_supplement.py.")
LABEL_SMOKE = "smoke run on calibration or validation seeds, not evidence"
_COLS = tuple(rt.COLUMNS[4:])
_CK_COUNT = {"DecOppPaced": 1, "Lyapunov": 1, "MAPPO-GRU": 3, "PD-ES-MAPPO-GRU": 3}
_SRC = ("agents/common.py", "agents/factory.py", "agents/mappo.py", "agents/mappo_gru.py", "agents/recurrent.py",
        "agents/residual_m2.py", "baselines/lyapunov.py", "baselines/policies.py", "config.py", "control/arbiter.py",
        "control/m4.py", "control/two_timescale.py", "env/lin_env.py", "eval/metrics.py")
FILES = (*(f"{c}/final.pt" for a in GRU_ARMS for c in CHECKPOINTS[a]),
         *(f"{c}/manifest.json" for a in GRU_ARMS for c in CHECKPOINTS[a]),
         *(f"{c}/final.pt" for c in rt.M3_RUNS),
         "configs/lin2025_v3_3.yaml", "configs/train_mappo_gru.yaml",
         "results/f3_reselect_2026-12-02/heuristic/selection_heuristic.json",
         "results/r1_thresholds_2026-12-14/thresholds.json", "results/r1_select_rule_2026-12-14/selection.json",
         *(f"results/f2_eval_2026-12-02/eval_fast_loop_gru_seed{i}.json" for i in range(3)),
         "results/r1_ext_lyapunov_2026-12-15/per_episode.csv", "results/r1_ext_lyapunov_2026-12-15/selection.json",
         "results/r1_test_phase1_2026-12-14/per_episode.csv", "results/r1_supp_compare_2026-12-15/per_episode.csv",
         *(f"src/uavmec/{s}" for s in _SRC),
         *(f"scripts/{s}.py" for s in ("r1_ext_test", "r1_test", "r1_baselines", "r1_analyse", "f3_test", "f3_analyse",
                                       "f3_reselect", "e2_tune", "e3_test")))


def _git(args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _clean(git) -> None:
    if git(["status", "--porcelain", "--untracked-files=no"]).strip():
        raise ValueError("tracked files are modified")


# ------------------------------------------------------------------------------------------------ guards
def check_seeds(seeds, final_test=False, git=None) -> None:
    """Smoke: unique, ascending, inside 1000-1099 or 2000-2099. Final: exactly 9000..9099, tag r1-ext-frozen = HEAD,
    clean tracked tree. 5000-8099 are refused in both cases."""
    seeds, git = [int(s) for s in seeds], git or _git
    if not seeds:
        raise ValueError("no seeds")
    if len(set(seeds)) != len(seeds) or seeds != sorted(seeds):
        raise ValueError("seeds must be unique and strictly ascending")
    if any(s in CLOSED for s in seeds):
        raise ValueError("seeds in 5000-8099 are closed permanently (spec 20.1)")
    if not final_test:
        if not all(any(lo <= s <= hi for lo, hi in SMOKE) for s in seeds):
            raise ValueError("without --final-test only seeds 1000-1099 and 2000-2099 are allowed")
        return
    if seeds != TEST_SEEDS:
        raise ValueError("--final-test needs exactly the 100 seeds 9000..9099")
    try:
        tag = git(["rev-parse", f"{TAG}^{{commit}}"]).strip()
    except Exception as e:
        raise ValueError(f"--final-test needs git tag {TAG}, which does not exist") from e
    if git(["rev-parse", "HEAD"]).strip() != tag:
        raise ValueError(f"HEAD is not the {TAG} commit")
    _clean(git)


def read_v(path) -> float:
    """V of the selection file (spec 20.10 S-G3): key "V", "selected_V" or choice.V; must be a value of the A-92 grid."""
    d = json.loads(Path(path).read_text())
    v = None
    if isinstance(d, dict):
        v = d.get("V", d.get("selected_V"))
        if v is None and isinstance(d.get("choice"), dict):
            v = d["choice"].get("V")
    if isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) not in V_GRID:
        raise ValueError(f"{path}: no V of the grid {V_GRID} found (keys V, selected_V or choice.V)")
    return float(v)


# ------------------------------------------------------------------------------------------------ record
def _expected(v_selection, git, root, files) -> dict:
    root = Path(root)
    miss = [f for f in files if not (root / f).is_file()]
    if miss:
        raise FileNotFoundError(f"missing input files: {miss}")
    vs = Path(v_selection)
    rel = str(vs.relative_to(root)) if vs.is_absolute() and vs.is_relative_to(root) else str(vs)
    return {"git_commit": git(["rev-parse", "HEAD"]).strip(), "A_ids": A_IDS, "arms": list(ARMS), "modes": list(MODES),
            "test_seeds": [TEST_SEEDS[0], TEST_SEEDS[-1]], "V": read_v(root / rel), "v_selection": rel,
            "v_selection_sha256": _sha(root / rel), "files_sha256": {f: _sha(root / f) for f in files}}


def build_record(out, v_selection, git=None, root=ROOT, files=FILES) -> dict:
    out, git = Path(out), git or _git
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    _clean(git)
    rec = {**_expected(v_selection, git, root, files), "timestamp": datetime.now(UTC).isoformat()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2, sort_keys=True))
    return rec


def verify_record(path, git=None, root=ROOT, files=FILES) -> dict:
    rec = json.loads(Path(path).read_text())
    if not isinstance(rec, dict) or not isinstance(rec.get("v_selection"), str):
        raise TypeError("frozen record is not a record of this script")
    want = _expected(rec["v_selection"], git or _git, root, files)
    for k, v in want.items():
        if k == "files_sha256":
            got = rec.get(k) or {}
            for f in files:
                if got.get(f) != v[f]:
                    raise ValueError(f"frozen record: sha256 of {f} does not match")
            if set(got) != set(v):
                raise ValueError("frozen record: file list differs")
        elif rec.get(k) != v:
            raise ValueError(f"frozen record: {k} does not match")
    return rec


# ------------------------------------------------------------------------------------------------ rows and runners
def lyapunov_rows(v, mode, seeds) -> list:
    """Per-episode rows of the Lyapunov baseline (A-92); one fresh policy and env per call, as f3_test._heuristic_rows."""
    from e3_test import _episode_metrics

    from uavmec.baselines.lyapunov import LyapunovEnergyQueue

    f3 = rt.rb.f3
    pol, env, rows = LyapunovEnergyQueue(float(v)), f3.guard_test_env(f3.make_env(mode), mode), []
    for s in seeds:
        obs, info = env.reset(seed=s)
        win, rng, outs = info.get("ood"), np.random.default_rng(s), []
        while True:
            obs, _r, _t, tr, inf = env.step(pol.act(env, obs, rng))
            outs.append(inf["outcomes"])
            if tr:
                break
        rows.append({"seed": s, "violations": 0, "reserved_violations": 0,
                     **_episode_metrics(outs, win, env.cfg.class_weights)})
    return rows


def learned_rows(mode, seeds, ck) -> list:
    """One recurrent checkpoint, no slow loop (arms 3 and 4 of r1_baselines); the learner resets its GRU state at env.t == 0."""
    return rt.rb._learned_rows(mode, seeds, ck)


def make_runner(v):
    def run(arm, mode, seeds, ck):
        if arm == "DecOppPaced":
            return rt.rb.f3.run_reference("DecOppPaced", mode, seeds)
        if arm == "Lyapunov":
            return lyapunov_rows(v, mode, seeds)
        if arm in GRU_ARMS:
            return learned_rows(mode, seeds, ck)
        raise ValueError(f"unknown arm {arm!r}")

    return run


def plan(arms, modes, cks=None) -> list:
    """Jobs (arm, mode, checkpoint) in arm, mode, checkpoint order; '-' where the arm has no checkpoint."""
    cks = CHECKPOINTS if cks is None else cks
    return [(a, m, c) for a in arms for m in modes for c in (cks.get(a) or ("-",))]


def _preflight(arms, root=ROOT) -> None:
    miss = [str(Path(root) / c / "final.pt") for a in arms if a in CHECKPOINTS for c in CHECKPOINTS[a]
            if not (Path(root) / c / "final.pt").is_file()]
    if miss:
        raise FileNotFoundError(f"missing checkpoint final.pt: {miss}")
    rt.rb._check_config()


def preflight_final(runner, out, marker, arms=ARMS, modes=MODES) -> dict:
    """Everything the opening needs, exercised before the marker and the output folder exist. Imports, every
    (arm, mode, checkpoint) built and run for ONE episode on seed 1000 through the same runner (rows discarded, nothing
    printed), window_n_E equal across arms, probe files writable where the output and the marker go, free disk space.
    Any failure raises; nothing persistent is written."""
    import e2_tune  # noqa: F401
    import e3_test  # noqa: F401
    import f3_reselect  # noqa: F401
    import torch  # noqa: F401

    from uavmec.agents.factory import make_learner  # noqa: F401
    from uavmec.baselines.lyapunov import LyapunovEnergyQueue  # noqa: F401
    win = {}
    for arm, mode, ck in plan(arms, modes):
        rows = runner(arm, mode, [PROBE_SEED], ck)
        if len(rows) != 1 or int(rows[0]["seed"]) != PROBE_SEED:
            raise ValueError(f"probe {arm}/{mode}/{ck}: expected one row for seed {PROBE_SEED}")
        r = rt.normalise(rows[0], arm, mode, ck)
        if not np.isfinite(r["ws"]) or np.isnan(r["window_n_E"]):
            raise ValueError(f"probe {arm}/{mode}/{ck}: ws or window_n_E is not finite")
        win.setdefault(mode, set()).add(int(r["window_n_E"]))
    bad = {m: sorted(v) for m, v in win.items() if len(v) != 1}
    if bad:
        raise ValueError(f"probe: window_n_E differs across arms: {bad}")
    for d in (Path(out).parent, Path(marker).parent):
        d.mkdir(parents=True, exist_ok=True)
        probe = d / f".probe_{datetime.now(UTC).strftime('%H%M%S%f')}"
        probe.write_text("probe")
        probe.unlink()
    free = shutil.disk_usage(Path(out).parent).free
    if free < MIN_FREE_BYTES:
        raise OSError(f"disk: only {free} bytes free where the output goes, need {MIN_FREE_BYTES}")
    return {"window_n_E_seed_1000": {m: next(iter(v)) for m, v in win.items()}, "free_bytes": free}


def _term(signum, _frame):
    raise SystemExit(128 + signum)


# ------------------------------------------------------------------------------------------------ check
def check_path(frozen) -> Path:
    frozen = Path(frozen)
    return frozen.with_name(frozen.name + ".check.json")


LYAP_STORED = "results/r1_ext_lyapunov_2026-12-15"
F2_EVAL = "results/f2_eval_2026-12-02"
NOT_REPRODUCED = {"MAPPO-GRU": "no stored rows exist (trained after the validation runs); not reproduced by the check"}


def default_references(root=ROOT, seeds=CHECK_SEEDS) -> list:
    """Stored per-episode rows on 2000-2009 for the arms other than M2 and M2+M3'. Only fields with the same definition:
    DecOppPaced (r1_supp_compare, all modes, all columns); Lyapunov(V=0.01) (r1_ext_lyapunov, nominal only, selected V
    only, all columns); PD-ES-MAPPO-GRU (f2_eval eval_fast_loop_gru_seed*.json, nominal, ws, success_E and violations
    only, because the stored episodes hold no window columns)."""
    root, seeds = Path(root), list(seeds)
    full = tuple(_COLS)
    sv = pd.read_csv(root / "results/r1_supp_compare_2026-12-15/per_episode.csv")
    paced = sv[(sv["arm"] == "DecOppPaced") & sv["seed"].isin(seeds)]
    v = json.loads((root / LYAP_STORED / "selection.json").read_text())["V"]
    ly = pd.read_csv(root / LYAP_STORED / "per_episode.csv")
    ly = ly[(ly["arm"] == f"Lyapunov(V={v})") & (ly["mode"] == "nominal") & ly["seed"].isin(seeds)].copy()
    ly["arm"] = "Lyapunov"
    pdrows = []
    for i in range(3):
        e = json.loads((root / F2_EVAL / f"eval_fast_loop_gru_seed{i}.json").read_text())
        pdrows += [{"arm": "PD-ES-MAPPO-GRU", "mode": "nominal", "checkpoint": e["run"], "seed": r["seed"],
                    "ws": r["ws"], "success_E": r["success_E"], "violations": r["violations"]}
                   for r in e["episodes"] if r["seed"] in seeds]
    return [{"name": "DecOppPaced", "stored": paced, "fields": full, "note": "all modes, all columns", "V": None},
            {"name": "Lyapunov", "stored": ly, "fields": full, "note": f"nominal only, V={v} only", "V": float(v)},
            {"name": "PD-ES-MAPPO-GRU", "stored": pd.DataFrame(pdrows), "fields": ("ws", "success_E", "violations"),
             "note": "nominal; stored episodes hold ws, success_E, violations only (no window columns, no cap or gamma "
                     "counters): only these are compared", "V": None}]


def _check_runner(lyap_v=None):
    idx = rt.load_selection(rt.SELECTION)

    def run(arm, mode, seeds, ck):
        if arm == "M2":
            return rt.rb.default_runner("M2", mode, seeds, None)
        if arm == "DecOppPaced":
            return rt.rb.f3.run_reference("DecOppPaced", mode, seeds)
        if arm == "Lyapunov":
            return lyapunov_rows(lyap_v, mode, seeds)
        if arm == "PD-ES-MAPPO-GRU":
            return learned_rows(mode, seeds, ck)
        return rt._residual_rows(M3, mode, seeds, ck, rt.THRESHOLDS, idx, ROOT)

    return run


def run_check(frozen, git=None, root=ROOT, files=FILES, runner=None, stored=STORED_VAL, m3_checkpoints=rt.M3_RUNS,
              seeds=CHECK_SEEDS, references=None) -> dict:
    """M2 and M2+M3' on validation seeds 2000-2009 must equal the stored validation rows exactly (every mode, every M3'
    checkpoint, every column); any difference stops. A passed check is written next to the record."""
    git = git or _git
    verify_record(frozen, git, root, files)
    check_path(frozen).unlink(missing_ok=True)  # a failed re-check must not leave an older pass behind
    seeds = [int(s) for s in seeds]
    if seeds != CHECK_SEEDS:
        raise ValueError("the check runs on seeds 2000-2009 only")
    check_seeds(seeds, False, git)
    if references is None:
        references = default_references(root, seeds)
    if runner is None:
        lv = next((r["V"] for r in references if r["name"] == "Lyapunov"), None)
        runner = _check_runner(lv)
    rows = []
    for mode in MODES:
        rows += [rt.normalise(r, "M2", mode, "-") for r in runner("M2", mode, seeds, "-")]
        for ck in m3_checkpoints:
            rows += [rt.normalise(r, M3, mode, ck) for r in runner(M3, mode, seeds, ck)]
    new = pd.DataFrame(rows, columns=list(rt.COLUMNS))
    old = pd.read_csv(stored)
    old = old[old["arm"].isin(["M2", M3]) & old["seed"].isin(seeds) & old["mode"].isin(MODES)]
    key = ["arm", "mode", "checkpoint", "seed"]
    bad = _differences(new, old, key)
    if bad:
        raise ValueError(f"check: {len(bad)} mismatch(es) against {stored}: {bad[:5]}")
    ref_out = {}
    for ref in references:
        st = ref["stored"]
        if st.empty:
            raise ValueError(f"check: no stored rows for {ref['name']}")
        got = []
        for mode, ck in st[["mode", "checkpoint"]].drop_duplicates().itertuples(index=False):
            got += [rt.normalise(r, ref["name"], mode, ck) for r in runner(ref["name"], mode, seeds, ck)]
        cols = list(ref["fields"])
        new_r = pd.DataFrame(got, columns=list(rt.COLUMNS))
        bad = _differences(new_r[[*key, *cols]], st[[*key, *cols]], key, cols)
        if bad:
            raise ValueError(f"check: {len(bad)} mismatch(es) against the stored {ref['name']} rows: {bad[:5]}")
        ref_out[ref["name"]] = {"n_rows": len(new_r), "fields": cols, "note": ref.get("note")}
    res = {"passed": True, "n_rows": len(new), "references": ref_out, "not_reproduced": dict(NOT_REPRODUCED), "seeds": [seeds[0], seeds[-1]], "frozen_sha256": _sha(frozen),
           "git_commit": git(["rev-parse", "HEAD"]).strip(), "stored": str(stored), "stored_sha256": _sha(stored),
           "timestamp": datetime.now(UTC).isoformat()}
    check_path(frozen).write_text(json.dumps(res, indent=2))
    return res


def _differences(new, old, key, cols=_COLS) -> list:
    a = new.astype({"seed": int}).set_index(key).sort_index()
    b = old.astype({"seed": int}).set_index(key).sort_index()
    if a.index.duplicated().any() or b.index.duplicated().any():
        return ["duplicate keys"]
    if not a.index.equals(b.index):
        return [f"row sets differ ({len(a)} produced, {len(b)} stored)"]
    bad = []
    for c in cols:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        ne = ~((x == y) | (np.isnan(x) & np.isnan(y)))
        bad += [(*a.index[i], c) for i in np.flatnonzero(ne)]
    return bad


def check_passed(frozen, git=None, root=ROOT, files=FILES) -> dict:
    git = git or _git
    verify_record(frozen, git, root, files)
    p = check_path(frozen)
    if not p.is_file():
        raise ValueError(f"no passed check for this record ({p} is missing); run `check` first")
    d = json.loads(p.read_text())
    if d.get("passed") is not True:
        raise ValueError("the stored check did not pass")
    if d.get("frozen_sha256") != _sha(frozen):
        raise ValueError("the stored check belongs to another record (sha256 differs)")
    if d.get("git_commit") != git(["rev-parse", "HEAD"]).strip():
        raise ValueError("the stored check was made at another commit")
    return d


# ------------------------------------------------------------------------------------------------ run
def _atomic_write(path, text) -> None:
    """Write a temp file next to `path`, then os.replace: the file holds either the old or the new content."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _save(out, manifest) -> None:
    _atomic_write(Path(out) / "manifest.json", json.dumps(manifest, indent=2))


def _void_marker(marker, error) -> None:
    """Mark the marker voided, as far as it can still be written."""
    try:
        d = json.loads(Path(marker).read_text())
    except Exception:  # noqa: BLE001
        d = {}
    _atomic_write(marker, json.dumps({**d, "voided": True, "completed": False, "error": error}, indent=2))


def run(out, seeds, modes=MODES, arms=ARMS, final_test=False, frozen=None, runner=None, git=None, root=ROOT,
        files=FILES, marker=None, v=None) -> dict:
    import torch

    out, seeds, modes, arms = Path(out), [int(s) for s in seeds], list(modes), list(arms)
    git, root, marker = git or _git, Path(root), Path(marker or MARKER)
    check_seeds(seeds, final_test, git)
    if not arms or not modes or any(a not in ARMS for a in arms) or any(m not in MODES for m in modes):
        raise ValueError(f"arms must be a subset of {ARMS} and modes a subset of {MODES}")
    rec = chk = None
    if final_test:
        if arms != list(ARMS) or modes != list(MODES):
            raise ValueError("--final-test runs all four arms and all four modes")
        if frozen is None:
            raise ValueError("--final-test needs --frozen")
        rec = verify_record(frozen, git, root, files)
        chk = check_passed(frozen, git, root, files)
        v = rec["V"]
        if marker.exists():
            raise FileExistsError(f"the test seeds were already opened (marker {marker} exists)")
    elif v is None or float(v) not in V_GRID:
        raise ValueError(f"smoke needs --v from the grid {V_GRID}")
    if out.exists():
        raise FileExistsError(f"output directory exists: {out}")
    if runner is None:
        _preflight(arms, root)
        runner = make_runner(v)
    probe = preflight_final(runner, out, marker, arms, modes) if final_test else None
    jobs = plan(arms, modes)
    manifest = {"label": LABEL_TEST if final_test else LABEL_SMOKE, "A_ids": A_IDS, "final_test": bool(final_test),
                "git_commit": git(["rev-parse", "HEAD"]).strip(),
                "git_status_porcelain": git(["status", "--porcelain"]).splitlines(), "seeds": [seeds[0], seeds[-1]],
                "n_seeds": len(seeds), "modes": modes, "arms": arms, "V": v, "n_jobs": len(jobs),
                "checkpoints": {a: list(CHECKPOINTS[a]) for a in arms if a in CHECKPOINTS}, "llm_client": "none",
                "record_sha256": _sha(frozen) if frozen else None, "check": chk, "script_sha256": _sha(Path(__file__)),
                "files_sha256": rec["files_sha256"] if rec else None,
                "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__},
                "probe": probe, "timestamp": datetime.now(UTC).isoformat(), "completed": False, "voided": bool(final_test),
                "n_rows": 0}
    out.mkdir(parents=True)
    _save(out, manifest)
    if final_test:  # last step before the first episode; "x" fails if another process got there first
        marker.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(marker, "x") as f:
                json.dump({"git_commit": manifest["git_commit"], "timestamp": manifest["timestamp"], "out": str(out.resolve()),
                           "record_sha256": manifest["record_sha256"], "script_sha256": manifest["script_sha256"],
                           "voided": True, "completed": False}, f, indent=2)  # voided until the run completes
        except OSError as e:
            raise FileExistsError(f"cannot open the once-only marker {marker} ({e}); no test episode was run; the "
                                  f"output folder {out} is left over and unused") from e
    old = None
    if final_test:
        try:
            old = signal.signal(signal.SIGTERM, _term)
        except ValueError:  # not the main thread
            old = None
    rows = []
    try:
        for arm, mode, ck in jobs:
            rows += [rt.normalise(r, arm, mode, ck) for r in runner(arm, mode, seeds, ck)]
            pd.DataFrame(rows, columns=list(rt.COLUMNS)).to_csv(out / "per_episode.csv", index=False)
            print(f"[r1-ext] {arm} {mode} {ck}: {len(rows)} rows", flush=True)
        # completion: each file atomic; any error or signal in here voids both files (the SIGTERM handler stays active)
        finished = datetime.now(UTC).isoformat()
        manifest.update(completed=True, voided=False, n_rows=len(rows), finished=finished)
        _save(out, manifest)
        if final_test:
            d = json.loads(marker.read_text())
            _atomic_write(marker, json.dumps({**d, "voided": False, "completed": True, "finished": finished}, indent=2))
    except BaseException as e:
        err = f"{type(e).__name__}: {e}"
        for write in (lambda: (out / "errors.txt").write_text(traceback.format_exc()),
                      lambda: _save(out, {**manifest, "completed": False, "voided": bool(final_test),
                                          "n_rows": len(rows), "finished": datetime.now(UTC).isoformat()}),
                      lambda: _void_marker(marker, err) if final_test else None):
            try:
                write()
            except BaseException:  # noqa: BLE001, S110 (record as much as can still be written)
                pass
        if not isinstance(e, Exception):
            raise
        return {"completed": False}
    finally:
        if old is not None:
            signal.signal(signal.SIGTERM, old)
    return {"completed": True}


# ------------------------------------------------------------------------------------------------ analysis
def sg1_reading(comps) -> dict:
    """Registered reading of S-G1 (spec 20.10): only if, against BOTH GRU arms, the nominal WS and the nominal Emergency
    differences (M2+M3' minus arm) have a CI lower bound strictly above 0."""
    per = {a: {"ws_nominal_ci_lo": float(comps[a]["ws_nominal"]["ci_lo"]),
               "success_E_nominal_ci_lo": float(comps[a]["success_E_nominal"]["ci_lo"])} for a in GRU_ARMS}
    for d in per.values():
        d["holds"] = bool(d["ws_nominal_ci_lo"] > 0 and d["success_E_nominal_ci_lo"] > 0)
    holds = all(d["holds"] for d in per.values())
    text = ("The advantage of M2 + M3' is not explained by the recurrent network or the longer training "
            "(post hoc, descriptive). It does not say which part of M3' causes the advantage (S-G4)."
            if holds else
            "The registered sentence is NOT written: against at least one GRU arm the nominal WS or the nominal "
            "Emergency difference has a CI lower bound that is not above 0.")
    return {"reading_holds": holds, "per_arm": per, "text": text}


def _check_marker(marker, run_dir, man) -> None:
    """The once-only marker must say: completed, not voided, this run folder, the manifest's record sha256."""
    try:
        mk = json.loads(marker.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"cannot read the opening marker {marker}: {e}") from e
    if not isinstance(mk, dict) or mk.get("completed") is not True or mk.get("voided") is not False:
        raise ValueError(f"the opening marker {marker} is not completed and unvoided: the run counts as voided, "
                         "whatever its manifest says; no analysis")
    if not mk.get("out") or Path(mk["out"]) != Path(run_dir).resolve():  # stored absolute by run()
        raise ValueError("the opening marker names another run folder")
    if not mk.get("record_sha256") or mk["record_sha256"] != man.get("record_sha256"):
        raise ValueError("the opening marker names another record (sha256 differs from the manifest)")


def _complete(df, arms, what) -> None:
    """Every arm and mode present, with the expected number of checkpoints, each with exactly seeds 9000..9099 and finite ws."""
    for arm in arms:
        for mode in MODES:
            sub = df[(df["arm"] == arm) & (df["mode"] == mode)]
            cks = sorted(sub["checkpoint"].unique())
            if len(cks) != _CK_COUNT.get(arm, 3):
                raise ValueError(f"{what} is partial: {arm}/{mode} has {len(cks)} checkpoints")
            for ck in cks:
                if sorted(sub[sub["checkpoint"] == ck]["seed"].tolist()) != TEST_SEEDS:
                    raise ValueError(f"{what} is partial: {arm}/{mode}/{ck} does not have exactly seeds 9000..9099")
            if sub["ws"].isna().any() or sub["window_n_E"].isna().any():
                raise ValueError(f"{what} is partial: missing ws or window_n_E in {arm}/{mode}")


def _means(per) -> dict:
    out = {}
    for arm, a in per.groupby("arm", sort=False):
        out[str(arm)] = {}
        for mode, m in a.groupby("mode", sort=False):
            seed = m.groupby("seed")[["ws", "success_E", "window_success_E"]].mean()
            out[str(arm)][str(mode)] = {c: (None if seed[c].dropna().empty else float(seed[c].mean()))
                                        for c in seed.columns}
    return out


def analyse_run(run_dir, out, phase1=PHASE1, marker=None) -> dict:
    run_dir, out = Path(run_dir), Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    man = json.loads((run_dir / "manifest.json").read_text())
    if not man.get("final_test"):
        raise ValueError("the run is a smoke run, not a final run")
    if man.get("completed") is not True or man.get("voided") is not False:
        raise ValueError("the run is not complete (partial or voided); no analysis")
    _check_marker(Path(marker or MARKER), run_dir, man)
    new = pd.read_csv(run_dir / "per_episode.csv")
    _complete(new, ARMS, "the run")
    p1 = pd.read_csv(phase1)
    p1 = p1[p1["arm"] == M3]
    _complete(p1, [M3], "Phase 1 (M2+M3')")
    per = pd.concat([p1, new], ignore_index=True)
    specs = {"ws_nominal": ("ws", ra.NOMINAL, False), "ws_ood": ("ws", ra.OOD, False),
             "success_E_nominal": ("success_E", ra.NOMINAL, False), "success_E_ood": ("success_E", ra.OOD, False),
             "window_success_E_ood": ("window_success_E", ra.OOD, None)}
    comps = {arm: {k: ra._diff(per, M3, arm, m, modes, drop) for k, (m, modes, drop) in specs.items()} for arm in ARMS}
    rep = {"label": LABEL_TEST, "difference": "M2+M3' minus arm, paired by seed, 95% percentile bootstrap, 10 000 "
           "resamples, RNG seed 0 (A-71)", "n_comparisons": sum(len(c) for c in comps.values()), "comparisons": comps,
           "sg1": sg1_reading(comps), "pooling_note": POOLING_NOTE, "means": _means(per), "V": man.get("V"), "run_git_commit": man.get("git_commit"),
           "run_manifest_sha256": _sha(run_dir / "manifest.json"), "run_per_episode_sha256": _sha(run_dir / "per_episode.csv"),
           "phase1_sha256": _sha(phase1)}
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(rep, indent=2, default=float))
    return rep


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="S-G1 and S-G3 run on 9000-9099 (spec 20.10)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze", help="write the frozen record (no tag is created)")
    f.add_argument("--out", required=True)
    f.add_argument("--v-selection", required=True, help="selection.json with the chosen V")
    c = sub.add_parser("check", help="reproduce stored M2 and M2+M3' rows on 2000-2009")
    c.add_argument("--frozen", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--final-test", action="store_true")
    r.add_argument("--frozen", default=None)
    r.add_argument("--seeds", type=int, nargs="+", default=None, help="smoke seeds (1000-1099 or 2000-2099)")
    r.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    r.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    r.add_argument("--v", type=float, default=0.01, help="smoke only; the final run takes V from the record")
    a_ = sub.add_parser("analyse")
    a_.add_argument("--run", required=True)
    a_.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "freeze":
            rec = build_record(a.out, a.v_selection)
            print(f"wrote {a.out} (commit {rec['git_commit']}, V {rec['V']}, sha256 {_sha(a.out)})")
        elif a.cmd == "check":
            print(json.dumps(run_check(a.frozen)))
        elif a.cmd == "run":
            if a.final_test and a.seeds is not None:
                raise ValueError("--seeds cannot be combined with --final-test (always 9000..9099)")
            seeds = TEST_SEEDS if a.final_test else (a.seeds or [1000, 1001])
            res = run(a.out, seeds, a.modes, a.arms, a.final_test, a.frozen, v=a.v)
            print(json.dumps(res))
            return 0 if res["completed"] else 1
        else:
            rep = analyse_run(a.run, a.out)
            print(rep["sg1"]["text"])
    except Exception:  # noqa: BLE001
        print(traceback.format_exc(), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
