"""Confirmation of the unbounded residual M2 + M3'-U on unused seeds 9100-9199 (spec 20.11, A-95 to A-98).

Seven arms (table of 20.11), four modes (nominal, O1, O2, O3), 100 episodes per mode, one run, opened once:
  1 M2 | 2 M2+M3' | 3 M2+M3'-U (main method, results/r1_ext_train_2026-12-15/unbounded_seed{0,1,2}) | 4 DecOppPaced |
  5 Lyapunov (V = 0.01) | 6 MAPPO-GRU | 7 PD-ES-MAPPO-GRU.  No slow loop, no LLM, no network, no training.

Steps (after the HUMAN approved each one; every long command goes through scripts/run_cool.sh):
  1. commit everything (tests and review done, clean tracked tree)
  2. scripts/run_cool.sh --log <log> [--allow-battery] -- venv/bin/python scripts/r1_u_test.py dryrun --out <D> --workers 4
     Seeds 2000-2099 through exactly the code path of the final run. Arms 1-5 must equal the stored rows exactly, arm 7 in
     the stored fields of results/f2_eval_2026-12-02, otherwise the dry run fails. The rows of arm 6 are written to a
     folder named DO_NOT_INSPECT_BEFORE_THE_OPENING_mappo_gru, are not printed and are in no summary.
  3. python scripts/r1_u_test.py freeze --out <F> --dryrun <D> [--cool-log <log>]   (clean tracked tree; commit unchanged)
  4. git tag r1u-frozen on HEAD (the tag is made by hand, never by this script)
  5. HUMAN approval of the opening
  6. scripts/run_cool.sh --log <log2> [--allow-battery] -- venv/bin/python scripts/r1_u_test.py run --final-test --frozen <F> --out <O>
  7. python scripts/r1_u_test.py analyse --run <O> --out <A>

`run --final-test` needs, all checked BEFORE the once-only marker (results/R1U_TEST_OPENED.json): tag r1u-frozen = HEAD, a
clean tracked tree, a record whose commit, files and dry-run files match, no earlier marker, a new output folder, and a
probe (every job built and run for one episode on seed 1000 in this process, rows discarded). The marker and the manifest
are written with voided true just before the first test episode and turn false only on completion (each file written
atomically). KeyboardInterrupt, SIGTERM (turned into SystemExit) and every exception are recorded and re-raised; a hard
kill leaves voided true. The opening is then used up. Seeds 5000-9099 are always refused, 9100-9199 only in
`run --final-test` (the child processes check the seeds again).
Jobs run in spawned worker processes (one thread each); the rows are the same, and in the same order, as in a serial run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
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

import f3_analyse as f3a
import r1_analyse as ra
import r1_ext_val as ev
import r1_test as rt

A_IDS = ["A-95", "A-96", "A-97", "A-98"]
TAG = "r1u-frozen"
M2, M3, M3U, PACED, LYAP, MGRU, PDGRU = ("M2", "M2+M3'", "M2+M3'-U", "DecOppPaced", "Lyapunov", "MAPPO-GRU",
                                         "PD-ES-MAPPO-GRU")
ARMS = (M2, M3, M3U, PACED, LYAP, MGRU, PDGRU)  # table order of 20.11
MODES = ("nominal", "O1", "O2", "O3")
OOD = ("O1", "O2", "O3")
TEST_SEEDS = list(range(9100, 9200))
DRY_SEEDS = list(range(2000, 2100))
PROBE_SEED = 1000
V = 0.01  # F-38
WORKERS = 4
CORES = "12-19"
CLOSED = range(5000, 9100)  # 5000-8099 closed, 9000-9099 opened by 20.10 (not run); 9100-9199 only in the final run
MIN_FREE_BYTES = 500 * 2**20
MARKER = ROOT / "results" / "R1U_TEST_OPENED.json"  # fixed place, outside any output folder
ARM6_DIR = "DO_NOT_INSPECT_BEFORE_THE_OPENING_mappo_gru"
THRESHOLDS = {"pause_c": 75, "resume_c": 65, "battery_pause_pct": 10, "min_ram_mb": 300, "dryrun_max_c": 85,
              "target_c": 90}
LABEL = "confirmation on unused seeds 9100-9199 (spec 20.11)"
LABEL_DRY = "dry run on validation seeds 2000-2099, not a result"
POOLING_NOTE = ("Pooled OOD ws and success_E keep all episodes (3 modes x 100 seeds, none dropped); the window metric "
                "window_success_E drops episodes with an empty window (n_dropped in each comparison), as in "
                "scripts/r1_supplement.py. The whole-seed intervals resample the 100 seeds and keep the 3 modes of a seed "
                "together; their mean is the pooled mean. Seeds without any valid pair (empty window in every mode) are not resampled.")
LIMITATION = "The bootstrap covers episodes, not training seeds (n = 3 per learned arm): a stated limitation."
CLOSING = "No second run, no other variant and no change of threshold after the opening."
GATE_COUNTERS = ("violations", "cap_violations", "reserved_violations")  # 20.11: energy cap, battery, reserved
REPORTED_COUNTERS = ("gamma_violations",)  # reported, not part of the gate
SHIELD_KEYS = ("n_actions", "n_shield_changed", "n_above_cap")
TOL = 1e-9  # A-71
H_U1_WS, H_U2_WS, EMERGENCY_FLOOR = 0.025, 0.010, -0.010
_COLS = list(rt.COLUMNS)
_VALUE_COLS = list(rt.COLUMNS[4:])
_CK = {M2: ("-",), M3: tuple(rt.M3_RUNS), LYAP: ("-",), PACED: ("-",),
       M3U: tuple(f"results/r1_ext_train_2026-12-15/unbounded_seed{i}" for i in range(3)),
       MGRU: tuple(f"results/r1_ext_train_2026-12-15/mappo_gru_seed{i}" for i in range(3)),
       PDGRU: tuple(f"results/f2_runs_2026-12-02/fast_loop_gru_seed{i}" for i in range(3))}
CHECKPOINTS = {a: c for a, c in _CK.items() if c != ("-",)}
# arms and modes whose rows must equal stored rows in the dry run (spec 20.11 order (iii)); arm 6 has none
COMPARE_SCOPE = {M2: MODES, M3: MODES, M3U: MODES, PACED: MODES, LYAP: ("nominal",), PDGRU: ("nominal",)}
PD_FIELDS = ("ws", "success_E", "violations")  # the stored fields of results/f2_eval_2026-12-02
SUPP = "results/r1_supp_compare_2026-12-15/per_episode.csv"
ABL = "results/r1_ext_ablation_2026-12-15/per_episode.csv"
LYAP_DIR = "results/r1_ext_lyapunov_2026-12-15"
F2_EVAL = "results/f2_eval_2026-12-02"
_SRC = tuple(sorted(str(q.relative_to(ROOT / "src" / "uavmec")) for q in (ROOT / "src" / "uavmec").rglob("*.py")))
_GROUPS = (rt.M3_RUNS, _CK[M3U], _CK[MGRU], _CK[PDGRU])
FILES = (*(f"{c}/{n}" for g in _GROUPS for c in g for n in ("final.pt", "manifest.json")),
         "configs/lin2025_v3_3.yaml", "configs/train_mappo_gru.yaml",
         "results/f3_reselect_2026-12-02/heuristic/selection_heuristic.json",
         "results/r1_thresholds_2026-12-14/thresholds.json", "results/r1_select_rule_2026-12-14/selection.json",
         *(f"{F2_EVAL}/eval_fast_loop_gru_seed{i}.json" for i in range(3)),
         f"{LYAP_DIR}/per_episode.csv", f"{LYAP_DIR}/selection.json", SUPP, ABL,
         *(f"src/uavmec/{s}" for s in _SRC),
         *(f"scripts/{s}" for s in ("r1_u_test.py", "run_cool.sh", "r1_ext_val.py", "r1_test.py", "r1_baselines.py",
                                    "r1_analyse.py", "f3_test.py", "f3_analyse.py", "f3_reselect.py", "e2_tune.py",
                                    "e3_test.py")))


class ReproductionError(RuntimeError):
    """A re-run row differs from the stored row it must reproduce exactly (dry run)."""


def _git(args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _clean(git) -> None:
    if git(["status", "--porcelain", "--untracked-files=no"]).strip():
        raise ValueError("tracked files are modified")


def _atomic_write(path, text) -> None:
    """Write a temp file next to `path`, then os.replace: the file holds either the old or the new content."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _term(signum, _frame):
    raise SystemExit(128 + signum)


# ------------------------------------------------------------------------------------------------ plan and seeds
def plan(arms=ARMS, modes=MODES) -> list:
    """Jobs (arm, mode, checkpoint) in table order, then mode, then checkpoint; '-' where the arm has no checkpoint."""
    return [(a, m, c) for a in arms for m in modes for c in _CK[a]]


def check_seed_range(seeds, kind) -> list:
    """The range rule, also used inside the child processes. kinds: dryrun (2000-2099), probe (exactly 1000),
    final (exactly 9100..9199). 5000-9099 are refused in every kind."""
    s = [int(x) for x in seeds]
    if not s:
        raise ValueError("no seeds")
    if len(set(s)) != len(s) or s != sorted(s):
        raise ValueError("seeds must be unique and strictly ascending")
    if any(x in CLOSED for x in s):
        raise ValueError("seeds in 5000-9099 are closed permanently (spec 20.1, 20.10)")
    if kind == "dryrun":
        if not all(DRY_SEEDS[0] <= x <= DRY_SEEDS[-1] for x in s):
            raise ValueError("the dry run uses seeds 2000-2099 only")
    elif kind == "probe":
        if s != [PROBE_SEED]:
            raise ValueError(f"the probe uses seed {PROBE_SEED} only")
    elif kind == "final":
        if s != TEST_SEEDS:
            raise ValueError("--final-test needs exactly the 100 seeds 9100..9199")
    else:
        raise ValueError(f"unknown seed kind {kind!r}")
    return s


def check_seeds(seeds, kind, git=None) -> list:
    """Range rule; for `final` also tag r1u-frozen = HEAD and a clean tracked tree."""
    s = check_seed_range(seeds, kind)
    if kind == "final":
        git = git or _git
        try:
            tag = git(["rev-parse", f"{TAG}^{{commit}}"]).strip()
        except Exception as e:
            raise ValueError(f"--final-test needs git tag {TAG}, which does not exist") from e
        if git(["rev-parse", "HEAD"]).strip() != tag:
            raise ValueError(f"HEAD is not the {TAG} commit")
        _clean(git)
    return s


# ------------------------------------------------------------------------------------------------ one job
def _frame(rows, arm, mode, ck) -> pd.DataFrame:
    return pd.DataFrame([rt.normalise(r, arm, mode, ck) for r in rows], columns=_COLS)


def _counted_rows(arm, mode, seeds, ck):
    """Arms 2 and 3 through the ablation class, so that the shield counters exist; no slow loop, default directive.
    Arm 2 is the stored M3' checkpoint with all components active (as results/r1_shield_count_2026-12-15/count.py);
    arm 3 is its own manifest's learner. Returns (frame, counters)."""
    from uavmec.agents import residual_m2 as r
    from uavmec.control import m4

    f3 = rt.rb.f3
    env = f3.guard_test_env(f3.make_env(mode), mode)
    if arm == M3:
        lrn = ev._build_learner("fix_m", ck, env)
        lrn.set_active([True, True, True])
    else:
        lrn = ev._build_learner("unbounded", ck, env)
    pol = lrn.policy
    pol.n_actions = pol.n_shield_changed = pol.n_above_cap = 0  # counters reset per job
    trig, rule = m4.HybridTrigger(1e9, 1e9, 1e9, inert=("u", "v", "k")), r.rule_from_config(0)
    rows, _slots = r.run_m4v2_episodes(env, lrn, list(seeds), trig, rule, rule)
    ev.check_no_slow_loop(rows, arm)
    cnt = {"arm": arm, "mode": mode, "checkpoint": ck, "n_actions": int(pol.n_actions),
           "n_shield_changed": int(pol.n_shield_changed), "n_above_cap": int(pol.n_above_cap)}
    return _frame(rows, arm, mode, ck), cnt


def _check_final_guard(guard) -> None:
    """A final-kind job runs only while the once-only marker exists, names this run folder, is voided and not
    completed (it is written by `run` before the first test episode)."""
    if not isinstance(guard, dict) or not guard.get("marker") or not guard.get("out"):
        raise ValueError("kind 'final' needs the marker guard")
    try:
        mk = json.loads(Path(guard["marker"]).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"kind 'final': cannot read the once-only marker: {e}") from e
    if not isinstance(mk, dict) or mk.get("voided") is not True or mk.get("completed") is not False:
        raise ValueError("kind 'final': the marker is not in the voided, not-completed state of a running opening")
    if not mk.get("out") or Path(mk["out"]) != Path(guard["out"]):
        raise ValueError("kind 'final': the marker names another run folder")


def _run_job(arm, mode, ck, seeds, kind, fail_arm=None, guard=None):
    """One independent job: (per-episode frame, counters or None). Used in-process and in the worker processes."""
    seeds = check_seed_range(seeds, kind)  # the seed guard also holds in a child process
    if kind == "final":
        _check_final_guard(guard)  # before anything else: the child checks the opening itself
    if fail_arm is not None and arm == fail_arm:
        raise RuntimeError(f"injected failure in arm {arm!r}")
    if arm in (M3, M3U):
        return _counted_rows(arm, mode, seeds, ck)
    if arm == M2:
        return _frame(rt.rb.default_runner("M2", mode, seeds, None), arm, mode, "-"), None
    if arm == PACED:
        return _frame(rt.rb.f3.run_reference(PACED, mode, seeds), arm, mode, "-"), None
    if arm == LYAP:
        df = ev._lyap_rows(V, mode, seeds)
        df["arm"] = LYAP
        return df, None
    if arm in (MGRU, PDGRU):
        return _frame(rt.rb._learned_rows(mode, seeds, ck), arm, mode, ck), None
    raise ValueError(f"unknown arm {arm!r}")


def _worker(idx, arm, mode, ck, seeds, kind, fail_arm, guard=None):
    """Entry point of a child process (the module is imported there by name, scripts/ is on the inherited sys.path)."""
    df, cnt = _run_job(arm, mode, ck, seeds, kind, fail_arm, guard)
    return idx, df, cnt


def _register_module() -> None:
    """Tests load this file by path without registering it; spawn pickles functions by module name, so register it."""
    if __name__ not in sys.modules:
        import types

        me = types.ModuleType(__name__)
        me.__dict__.update(globals())
        sys.modules[__name__] = me


def execute(jobs, seeds, kind, workers, on_done, runner=None, fail_arm=None, guard=None) -> None:
    """Run all jobs and call on_done(job index, frame, counters) in this process for every finished job (completion
    order). Any failure terminates the children, cancels the pending jobs and is re-raised. `runner` (tests) is called
    in-process, serially, as runner(arm, mode, seeds, ck)."""
    seeds = check_seed_range(seeds, kind)
    if runner is not None or int(workers) <= 1:
        for i, (arm, mode, ck) in enumerate(jobs):
            df, cnt = runner(arm, mode, seeds, ck) if runner is not None else _run_job(arm, mode, ck, seeds, kind,
                                                                                        fail_arm, guard)
            on_done(i, df, cnt)
        return
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    _register_module()
    with ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn"), initializer=ev._worker_init) as ex:
        try:
            futs = [ex.submit(_worker, i, *jobs[i], seeds, kind, fail_arm, guard) for i in range(len(jobs))]
            for f in as_completed(futs):
                on_done(*f.result())
        except BaseException:
            for p in list(getattr(ex, "_processes", {}).values()):
                try:
                    p.terminate()
                except Exception:  # noqa: BLE001, S110
                    pass
            ex.shutdown(wait=True, cancel_futures=True)
            raise


def _save_job(folder, idx, df, cnt=None) -> None:
    arm, mode, ck = df["arm"].iloc[0], df["mode"].iloc[0], df["checkpoint"].iloc[0]
    name = re.sub(r"[^A-Za-z0-9_.=-]+", "_", f"{idx:03d}_{arm}_{mode}_{Path(str(ck)).name}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / f"{name}.csv", index=False)
    if cnt is not None:
        (folder / f"{name}.json").write_text(json.dumps(cnt))


def _counters_frame(parts) -> pd.DataFrame:
    return pd.DataFrame([c for c in parts if c is not None], columns=["arm", "mode", "checkpoint", *SHIELD_KEYS])


# ------------------------------------------------------------------------------------------------ stored rows
def stored_references(root=ROOT) -> dict:
    """{arm: {"stored": frame, "fields": columns}} of the stored rows each dry-run arm must reproduce."""
    root = Path(root)
    sc, ab = pd.read_csv(root / SUPP), pd.read_csv(root / ABL)
    ly = pd.read_csv(root / LYAP_DIR / "per_episode.csv")
    sel = json.loads((root / LYAP_DIR / "selection.json").read_text())
    if float(sel["V"]) != V:
        raise ValueError(f"the stored Lyapunov selection has V = {sel['V']}, not {V}")
    ly = ly[(ly["arm"] == f"Lyapunov(V={V:g})") & (ly["mode"] == "nominal")].copy()
    ly["arm"] = LYAP
    unb = ab[ab["arm"] == "unbounded"].copy()
    unb["arm"] = M3U
    pd_rows = []
    for i in range(3):
        e = json.loads((root / F2_EVAL / f"eval_fast_loop_gru_seed{i}.json").read_text())
        pd_rows += [{"arm": PDGRU, "mode": "nominal", "checkpoint": e["run"], "seed": r["seed"], "ws": r["ws"],
                     "success_E": r["success_E"], "violations": r["violations"]} for r in e["episodes"]]
    full = tuple(_VALUE_COLS)
    return {M2: {"stored": sc[sc["arm"] == M2], "fields": full}, M3: {"stored": sc[sc["arm"] == M3], "fields": full},
            M3U: {"stored": unb, "fields": full}, PACED: {"stored": sc[sc["arm"] == PACED], "fields": full},
            LYAP: {"stored": ly, "fields": full}, PDGRU: {"stored": pd.DataFrame(pd_rows), "fields": PD_FIELDS}}


def _compare_job(df, arm, mode, ck, refs, full) -> int:
    """Rows of this job that equal stored rows exactly (NaN = NaN); 0 where the arm has no stored rows. Raises
    ReproductionError on any difference, a missing stored row, or no stored rows where the scope needs them."""
    in_scope = mode in COMPARE_SCOPE.get(arm, ())
    ref = refs.get(arm)
    sub = None
    if ref is not None:
        st = ref["stored"]
        sub = st[(st["mode"] == mode) & (st["checkpoint"] == ck)]
    if sub is None or sub.empty:
        if in_scope:
            raise ReproductionError(f"no stored rows for {arm}/{mode}/{ck}")
        return 0
    cols = list(ref["fields"])
    a, b = df.set_index("seed")[cols], sub.set_index("seed")[cols]
    if a.index.has_duplicates or b.index.has_duplicates:
        raise ReproductionError(f"duplicate seeds in {arm}/{mode}/{ck}")
    missing = a.index.difference(b.index)
    if len(missing):
        raise ReproductionError(f"{arm}/{mode}/{ck}: seed {missing[0]} is not in the stored rows")
    if full and len(b) != len(a):
        raise ReproductionError(f"{arm}/{mode}/{ck}: {len(a)} rows produced, {len(b)} stored")
    b = b.loc[a.index]
    x, y = a.to_numpy(float), b.to_numpy(float)
    same = (x == y) | (np.isnan(x) & np.isnan(y))
    if not same.all():
        i, j = np.argwhere(~same)[0]
        raise ReproductionError(f"{arm}/{mode}/{ck} seed {a.index[i]} column {cols[j]}: {x[i, j]!r} differs from "
                                f"stored {y[i, j]!r}")
    return len(a)


# ------------------------------------------------------------------------------------------------ preflight
def _preflight_files(arms=ARMS, root=ROOT) -> None:
    """Config, M2 selection and every checkpoint, before any output exists."""
    rt.rb._check_config()
    rt.rb._check_m2_selection()
    miss = [str(Path(root) / c / "final.pt") for a in arms for c in CHECKPOINTS.get(a, ())
            if not (Path(root) / c / "final.pt").is_file()]
    if miss:
        raise FileNotFoundError(f"missing checkpoint final.pt: {miss}")
    if M3U in arms:
        ev.check_trained("unbounded")  # three runs at episode 50 000


def preflight_final(runner, out, marker, workers=WORKERS, arms=ARMS, modes=MODES, fail_arm=None) -> dict:
    """Every job built and run for ONE episode on seed 1000 through the same `execute` (the process pool with the recorded
    number of workers: spawn, pickling, worker initialisation), rows discarded, nothing printed. window_n_E equal across
    arms, counters present for arms 2 and 3, probe files writable where the output and the marker go, free disk space.
    Any failure raises; nothing persistent is written."""
    jobs, got = plan(arms, modes), {}
    execute(jobs, [PROBE_SEED], "probe", workers, lambda i, df, cnt: got.__setitem__(i, (df, cnt)), runner, fail_arm)
    win = {}
    for i, (arm, mode, ck) in enumerate(jobs):
        df, cnt = got[i]
        if len(df) != 1 or int(df["seed"].iloc[0]) != PROBE_SEED:
            raise ValueError(f"probe {arm}/{mode}/{ck}: expected one row for seed {PROBE_SEED}")
        r = df.iloc[0]
        if not np.isfinite(r["ws"]) or np.isnan(r["window_n_E"]):
            raise ValueError(f"probe {arm}/{mode}/{ck}: ws or window_n_E is not finite")
        if arm in (M3, M3U) and (cnt is None or any(k not in cnt for k in SHIELD_KEYS)):
            raise ValueError(f"probe {arm}/{mode}/{ck}: no shield counters")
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
    return {"window_n_E_seed_1000": {m: next(iter(v)) for m, v in win.items()}, "free_bytes": free,
            "workers": int(workers)}


# ------------------------------------------------------------------------------------------------ dry run
def dryrun(out, seeds=DRY_SEEDS, workers=WORKERS, runner=None, references=None, root=ROOT, arms=ARMS,
           modes=MODES, git=None, files=FILES) -> dict:
    """Seeds 2000-2099 through the code path of the final run (`execute`, one-per-job rows). Arms 1-5 equal the stored
    rows, arm 7 the stored fields; arm 6 goes to ARM6_DIR and appears in no summary and no output of this function."""
    out, arms, modes, workers = Path(out).resolve(), tuple(arms), tuple(modes), int(workers)
    git, root = git or _git, Path(root)
    seeds = check_seed_range(seeds, "dryrun")
    if workers < 1 or any(a not in ARMS for a in arms) or any(m not in MODES for m in modes) or not arms or not modes:
        raise ValueError("bad workers, arms or modes")
    if out.exists():
        raise FileExistsError(f"output directory exists: {out}")
    if runner is None:
        _preflight_files(arms, root)
    if references is None:
        references = stored_references(root)
    full = seeds == DRY_SEEDS
    jobs = plan(arms, modes)
    miss = [f for f in files if not (root / f).is_file()]
    if miss:
        raise FileNotFoundError(f"missing input files: {miss}")
    man = {"label": LABEL_DRY, "llm_client": "none", "git_commit": git(["rev-parse", "HEAD"]).strip(),
           "git_clean": not git(["status", "--porcelain", "--untracked-files=no"]).strip(),
           "git_status_porcelain": git(["status", "--porcelain"]).splitlines(),
           "files_sha256": {f: _sha(root / f) for f in files}, "script_sha256": _sha(Path(__file__)),
           "seeds": list(seeds), "n_seeds": len(seeds), "modes": list(modes), "arms": list(arms),
           "n_jobs": len(jobs), "workers": workers, "cores": CORES, "full_dryrun": bool(full and arms == ARMS
                                                                                         and modes == MODES),
           "arm6_dir": ARM6_DIR if MGRU in arms else None, "timestamp": datetime.now(UTC).isoformat(),
           "completed": False, "failed": False, "reproduction_passed": False, "error": None}
    out.mkdir(parents=True)
    _atomic_write(out / "manifest.json", json.dumps(man, indent=2))
    results, repro = {}, {}
    old = None
    try:
        old = signal.signal(signal.SIGTERM, _term)
    except ValueError:  # not the main thread
        old = None

    def on_done(i, df, cnt):
        arm, mode, ck = jobs[i]
        n = 0 if arm == MGRU else _compare_job(df, arm, mode, ck, references, full)
        if arm != MGRU and n:
            r = repro.setdefault(arm, {"jobs_compared": 0, "rows": 0, "modes": []})
            r["jobs_compared"] += 1
            r["rows"] += n
            r["modes"] = sorted({*r["modes"], mode}, key=MODES.index)
            r["fields"] = list(references[arm]["fields"])
        _save_job(out / ARM6_DIR / "jobs" if arm == MGRU else out / "jobs", i, df, cnt)
        results[i] = (df, cnt)
        print(f"[r1u-dry] job {i + 1}/{len(jobs)} done", flush=True)

    try:
        execute(jobs, seeds, "dryrun", workers, on_done, runner)
        ordered = [results[i] for i in range(len(jobs))]
        frames = [d for (d, _c), j in zip(ordered, jobs, strict=True) if j[0] != MGRU]
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(out / "per_episode.csv", index=False)
        arm6 = [d for (d, _c), j in zip(ordered, jobs, strict=True) if j[0] == MGRU]
        if arm6:
            (out / ARM6_DIR).mkdir(exist_ok=True)
            pd.concat(arm6, ignore_index=True).to_csv(out / ARM6_DIR / "mappo_gru_rows.csv", index=False)
        _counters_frame([c for _d, c in ordered]).to_csv(out / "counters.csv", index=False)
        if man["full_dryrun"]:
            for arm, scope in COMPARE_SCOPE.items():
                if set(repro.get(arm, {}).get("modes", [])) != set(scope):
                    raise ReproductionError(f"{arm}: modes {sorted(repro.get(arm, {}).get('modes', []))} compared, "
                                            f"{sorted(scope)} expected")
        man.update(completed=True, reproduction_passed=True, reproduction=repro,
                   versions=ev_versions(), finished=datetime.now(UTC).isoformat())
        _atomic_write(out / "manifest.json", json.dumps(man, indent=2))
    except BaseException as e:
        man.update(completed=False, failed=True, reproduction_passed=False, error=f"{type(e).__name__}: {e}",
                   finished=datetime.now(UTC).isoformat())
        try:
            _atomic_write(out / "manifest.json", json.dumps(man, indent=2))
            (out / "errors.txt").write_text(traceback.format_exc())
        except BaseException:  # noqa: BLE001, S110
            pass
        raise
    finally:
        if old is not None:
            signal.signal(signal.SIGTERM, old)
    return {"completed": True, "reproduction": repro, "full_dryrun": man["full_dryrun"]}


def ev_versions() -> dict:
    import torch

    return {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__}


# ------------------------------------------------------------------------------------------------ record
def _validate_dryrun(d, git, root, files) -> dict:
    d = Path(d)
    man = json.loads((d / "manifest.json").read_text())
    why = None
    if man.get("completed") is not True or man.get("failed") is not False:
        why = "is incomplete or failed"
    elif man.get("reproduction_passed") is not True:
        why = "did not reproduce the stored rows"
    elif man.get("full_dryrun") is not True or man.get("seeds") != DRY_SEEDS:
        why = "is not a full dry run on seeds 2000-2099"
    elif man.get("script_sha256") != _sha(Path(__file__)):
        why = "was made with another version of this script"
    elif man.get("arms") != list(ARMS) or man.get("modes") != list(MODES) or man.get("n_jobs") != len(plan()):
        why = "has other arms, modes or jobs"
    elif man.get("workers") not in (2, WORKERS):
        why = "used a number of workers other than 4 or 2"
    elif man.get("arm6_dir") != ARM6_DIR or not (d / ARM6_DIR / "mappo_gru_rows.csv").is_file():
        why = "has no arm 6 rows file"
    elif not (d / "per_episode.csv").is_file() or len(pd.read_csv(d / "per_episode.csv")) != (len(plan()) - 12) * 100:
        why = "has no complete per_episode.csv"
    if why:
        raise ValueError(f"the dry run {why}")
    head = git(["rev-parse", "HEAD"]).strip()
    if man.get("git_clean") is not True:
        raise ValueError("the dry run was made with a modified tracked tree")
    if man.get("git_commit") != head:
        raise ValueError(f"the dry run was made at another commit: git_commit {man.get('git_commit')} is not HEAD {head}")
    hashes = man.get("files_sha256") or {}
    for f in files:
        if hashes.get(f) != _sha(Path(root) / f):
            raise ValueError(f"the dry run was made with another version of {f}")
    if set(hashes) != set(files):
        raise ValueError("the dry run hashed another list of files")
    return man


def _arg_after(tokens, flag):
    return tokens[tokens.index(flag) + 1] if flag in tokens and tokens.index(flag) + 1 < len(tokens) else None


def _check_cool_log(path, dryrun_dir, workers) -> float:
    """The log of run_cool.sh for THIS dry run: exactly one START (command names this folder and the recorded number of
    workers, pause_c 75, resume_c 65, cpus 12-19) and exactly one END (exit_code 0, max_temp_c <= 85)."""
    lines = Path(path).read_text().splitlines()
    starts, ends = [ln for ln in lines if " START " in ln], [ln for ln in lines if " END " in ln]
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError(f"cool log {path}: need exactly one START and one END, found {len(starts)} and {len(ends)}")
    st = starts[0]
    for need in ("pause_c=75", "resume_c=65", "cpus=12-19"):
        if not re.search(rf"(?<!\S){re.escape(need)}(?!\S)", st):
            raise ValueError(f"cool log {path}: the START line lacks {need}")
    if " cmd=" not in st:
        raise ValueError(f"cool log {path}: the START line has no command")
    tokens = st.split(" cmd=", 1)[1].split()
    if "dryrun" not in tokens or not any(t.endswith("r1_u_test.py") for t in tokens):
        raise ValueError(f"cool log {path}: the command is not a dryrun of r1_u_test.py")
    folder, want = _arg_after(tokens, "--out"), Path(dryrun_dir).resolve()
    if folder is None or want not in {Path(folder).resolve(), (ROOT / folder).resolve()}:
        raise ValueError(f"cool log {path}: the command does not name the dry-run folder {want}")
    w = _arg_after(tokens, "--workers")
    if int(w if w is not None else WORKERS) != int(workers):
        raise ValueError(f"cool log {path}: the command used {w} workers, the dry run recorded {workers}")
    m = re.search(r"exit_code=(\d+)\s+max_temp_c=([0-9.]+)", ends[0])
    if not m or int(m.group(1)) != 0:
        raise ValueError(f"cool log {path}: the END line does not show exit_code 0")
    mx = float(m.group(2))
    if mx > THRESHOLDS["dryrun_max_c"]:
        raise ValueError(f"the dry run reached {mx} C, above the {THRESHOLDS['dryrun_max_c']} C limit of 20.11; "
                         "reduce the workers to 2 and repeat the dry run")
    return mx


def _dryrun_block(d, git, root, files, cool_log) -> dict:
    if cool_log is None:
        raise ValueError("the cool log of the dry run (run_cool.sh --log) is required: freeze --cool-log")
    d = Path(d).resolve()
    man = _validate_dryrun(d, git, root, files)
    mx = _check_cool_log(cool_log, d, man["workers"])
    return {"dir": str(d), "workers": man["workers"], "manifest_sha256": _sha(d / "manifest.json"),
            "per_episode_sha256": _sha(d / "per_episode.csv"),
            "arm6_rows_sha256": _sha(d / ARM6_DIR / "mappo_gru_rows.csv"), "cool_log": str(Path(cool_log).resolve()),
            "cool_log_sha256": _sha(cool_log), "max_temp_c": mx}


def _expected(dryrun_dir, git, root, files, cool_log) -> dict:
    root = Path(root)
    miss = [f for f in files if not (root / f).is_file()]
    if miss:
        raise FileNotFoundError(f"missing input files: {miss}")
    blk = _dryrun_block(dryrun_dir, git, root, files, cool_log)
    return {"git_commit": git(["rev-parse", "HEAD"]).strip(), "A_ids": A_IDS, "arms": list(ARMS), "modes": list(MODES),
            "test_seeds": [TEST_SEEDS[0], TEST_SEEDS[-1]], "V": V, "workers": blk["workers"], "cores": CORES,
            "thresholds": THRESHOLDS, "files_sha256": {f: _sha(root / f) for f in files}, "dryrun": blk}


def build_record(out, dryrun_dir, git=None, root=ROOT, files=FILES, cool_log=None) -> dict:
    out, git = Path(out), git or _git
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    _clean(git)
    rec = {**_expected(dryrun_dir, git, root, files, cool_log), "timestamp": datetime.now(UTC).isoformat()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2, sort_keys=True))
    return rec


def verify_record(path, git=None, root=ROOT, files=FILES) -> dict:
    rec = json.loads(Path(path).read_text())
    if not isinstance(rec, dict) or not isinstance(rec.get("dryrun"), dict) or "dir" not in rec["dryrun"]:
        raise TypeError("frozen record is not a record of this script")
    want = _expected(rec["dryrun"]["dir"], git or _git, root, files, rec["dryrun"].get("cool_log"))
    for k, v in want.items():
        if k == "files_sha256":
            got = rec.get(k) or {}
            for f in files:
                if got.get(f) != v[f]:
                    raise ValueError(f"frozen record: sha256 of {f} does not match")
            if set(got) != set(v):
                raise ValueError("frozen record: file list differs")
        elif k == "dryrun":
            if rec.get(k) != v:
                raise ValueError("frozen record: the dry run files changed after the freeze (dryrun block differs)")
        elif rec.get(k) != v:
            raise ValueError(f"frozen record: {k} does not match")
    return rec


# ------------------------------------------------------------------------------------------------ run
def _save(out, manifest) -> None:
    _atomic_write(Path(out) / "manifest.json", json.dumps(manifest, indent=2))


def _void_marker(marker, error) -> None:
    """Mark the marker voided, as far as it can still be written."""
    try:
        d = json.loads(Path(marker).read_text())
    except Exception:  # noqa: BLE001
        d = {}
    _atomic_write(marker, json.dumps({**d, "voided": True, "completed": False, "error": error}, indent=2))


def run(out, seeds, final_test=False, frozen=None, runner=None, git=None, root=ROOT, files=FILES, marker=None,
        _fail_arm=None) -> dict:
    """The one run on 9100-9199. Everything that can be checked is checked before the marker exists."""
    git, root, marker = git or _git, Path(root), Path(marker or MARKER)
    if not final_test:
        raise ValueError("only `run --final-test` exists: seeds 9100-9199 are the only seeds this command runs")
    seeds = check_seeds(seeds, "final", git)
    if frozen is None:
        raise ValueError("--final-test needs --frozen")
    out = Path(out).resolve()
    rec = verify_record(frozen, git, root, files)
    if marker.exists():
        raise FileExistsError(f"the test seeds were already opened (marker {marker} exists)")
    if out.exists():
        raise FileExistsError(f"output directory exists: {out}")
    if runner is None:
        _preflight_files(ARMS, root)
    jobs, workers = plan(), int(rec["workers"])
    probe = preflight_final(runner, out, marker, workers, fail_arm=_fail_arm)  # the pool, before the marker
    import torch

    manifest = {"label": LABEL, "A_ids": A_IDS, "final_test": True, "git_commit": git(["rev-parse", "HEAD"]).strip(),
                "git_status_porcelain": git(["status", "--porcelain"]).splitlines(), "seeds": list(seeds),
                "n_seeds": len(seeds), "modes": list(MODES), "arms": list(ARMS), "V": V, "n_jobs": len(jobs),
                "workers": workers, "cores": CORES, "out": str(out), "llm_client": "none",
                "checkpoints": {a: list(c) for a, c in CHECKPOINTS.items()}, "record_sha256": _sha(frozen),
                "script_sha256": _sha(Path(__file__)), "files_sha256": rec["files_sha256"],
                "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__},
                "probe": probe, "timestamp": datetime.now(UTC).isoformat(), "completed": False, "voided": True,
                "n_rows": 0}
    out.mkdir(parents=True)
    _save(out, manifest)
    marker.parent.mkdir(parents=True, exist_ok=True)  # last step before the first episode; "x" fails if taken
    try:
        with open(marker, "x") as f:
            json.dump({"git_commit": manifest["git_commit"], "timestamp": manifest["timestamp"], "out": str(out),
                       "record_sha256": manifest["record_sha256"], "script_sha256": manifest["script_sha256"],
                       "voided": True, "completed": False}, f, indent=2)  # voided until the run completes
    except OSError as e:
        raise FileExistsError(f"cannot open the once-only marker {marker} ({e}); no test episode was run; the "
                              f"output folder {out} is left over and unused") from e
    try:
        old = signal.signal(signal.SIGTERM, _term)
    except ValueError:  # not the main thread
        old = None
    results = {}

    def on_done(i, df, cnt):
        _save_job(out / "jobs", i, df, cnt)
        results[i] = (df, cnt)
        print(f"[r1u] job {i + 1}/{len(jobs)} done", flush=True)

    try:
        execute(jobs, seeds, "final", workers, on_done, runner, _fail_arm,
                guard={"marker": str(marker), "out": str(out)})
        ordered = [results[i] for i in range(len(jobs))]
        per = pd.concat([d for d, _c in ordered], ignore_index=True)
        per.to_csv(out / "per_episode.csv", index=False)
        _counters_frame([c for _d, c in ordered]).to_csv(out / "counters.csv", index=False)
        # completion: each file atomic; any error or signal in here voids both files (the SIGTERM handler stays active)
        finished = datetime.now(UTC).isoformat()
        manifest.update(completed=True, voided=False, n_rows=len(per), finished=finished)
        _save(out, manifest)
        d = json.loads(marker.read_text())
        _atomic_write(marker, json.dumps({**d, "voided": False, "completed": True, "finished": finished}, indent=2))
    except BaseException as e:
        err = f"{type(e).__name__}: {e}"
        for write in (lambda: (out / "errors.txt").write_text(traceback.format_exc()),
                      lambda: _save(out, {**manifest, "completed": False, "voided": True, "n_rows": len(results) * 100,
                                          "finished": datetime.now(UTC).isoformat()}),
                      lambda: _void_marker(marker, err)):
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
def evaluate(stats, gate_ok) -> dict:
    """H-U1 to H-U3 in fixed order (spec 20.11). `stats` holds {mean, ci_lo, ci_hi, n} for u1_ws, u1_e (arm 3 minus 1),
    u2_ws, u2_e (3 minus 2), u3_ws, u3_e (3 minus 4). The Emergency condition of H-U1 and H-U2 is the mean only
    (>= -1.0 pp, tolerance 1e-9); its interval is reported and is no condition. `claimed` needs all earlier hypotheses
    to pass and the safety gate to hold."""
    def ws_rule(s, thr):
        return bool(s["mean"] >= thr - TOL and s["ci_lo"] > 0)

    def e_rule(s):
        return bool(s["mean"] >= EMERGENCY_FLOOR - TOL)

    h1w, h1e = ws_rule(stats["u1_ws"], H_U1_WS), e_rule(stats["u1_e"])
    h2w, h2e = ws_rule(stats["u2_ws"], H_U2_WS), e_rule(stats["u2_e"])
    h3w, h3e = bool(stats["u3_ws"]["ci_lo"] > 0), bool(stats["u3_e"]["ci_lo"] > 0)
    passes = [h1w and h1e, h2w and h2e, h3w and h3e]
    claimed, ok = [], bool(gate_ok)
    for p in passes:
        ok = ok and p
        claimed.append(ok)
    return {"order": ["H-U1", "H-U2", "H-U3"],
            "H-U1": {"against": M2, "passes": passes[0], "claimed": claimed[0], "ws": stats["u1_ws"],
                     "emergency": stats["u1_e"], "ws_ok": h1w, "emergency_ok": h1e, "ws_threshold": H_U1_WS,
                     "emergency_floor": EMERGENCY_FLOOR, "rule": "WS diff >= +2.5 pp and CI lower bound > 0; "
                     "Emergency diff mean >= -1.0 pp (interval reported only)"},
            "H-U2": {"against": M3, "passes": passes[1], "claimed": claimed[1], "ws": stats["u2_ws"],
                     "emergency": stats["u2_e"], "ws_ok": h2w, "emergency_ok": h2e, "ws_threshold": H_U2_WS,
                     "emergency_floor": EMERGENCY_FLOOR, "rule": "WS diff >= +1.0 pp and CI lower bound > 0; "
                     "Emergency diff mean >= -1.0 pp (interval reported only)"},
            "H-U3": {"against": PACED, "passes": passes[2], "claimed": claimed[2], "ws": stats["u3_ws"],
                     "emergency": stats["u3_e"], "ws_ok": h3w, "emergency_ok": h3e,
                     "rule": "CI lower bound > 0 for the WS and for the Emergency difference"}}


def consequences(hyp, gate_ok) -> list:
    """The consequences fixed in 20.11, as sentences."""
    out = []
    if not gate_ok:
        out.append("The safety gate failed: the arm is reported as unsafe and no hypothesis is claimed.")
    else:
        c1, c2, c3 = (hyp[h]["claimed"] for h in hyp["order"])
        if c1 and c2:
            out.append("H-U1 and H-U2 pass: M2 + M3'-U is the main method of the paper and M3' is reported as its "
                       "bounded version.")
        else:
            out.append("H-U1 or H-U2 fails: M3' stays the main method and F-40 is reported as not confirmed.")
        if c3:
            out.append("H-U3 passes: M2 + M3'-U has a higher WS and a higher Emergency success than DecOppPaced.")
        else:
            out.append("H-U3 is not claimed (it fails or an earlier hypothesis failed): no claim of a higher WS than "
                       "DecOppPaced is made.")
    out.append(CLOSING)
    return out


def safety_gate(per) -> dict:
    """Energy-cap, battery and reserved-subcarrier counters (violations, cap_violations, reserved_violations) of arms 2
    and 3, all modes: zero. A NaN gate counter or a missing mode is an error. gamma_violations is only reported."""
    totals, gamma, unsafe = {}, {}, []
    for arm in (M3, M3U):
        sub = per[per["arm"] == arm]
        totals[arm], gamma[arm] = {}, {}
        for mode in MODES:
            m = sub[sub["mode"] == mode]
            if m.empty:
                raise ValueError(f"safety gate: no rows for {arm}/{mode}")
            if m[list(GATE_COUNTERS)].isna().any().any():
                raise ValueError(f"safety gate: NaN in a violation counter of {arm}/{mode}")
            totals[arm][mode] = {c: int(m[c].sum()) for c in GATE_COUNTERS}
            g = m["gamma_violations"]
            gamma[arm][mode] = None if g.isna().any() else float(g.sum())
        if any(v for mode in totals[arm].values() for v in mode.values()):
            unsafe.append(arm)
    return {"ok": not unsafe, "counters": list(GATE_COUNTERS), "totals": totals, "unsafe_arms": unsafe,
            "gamma_reported": gamma, "gamma_note": "gamma_violations is reported and is not part of the gate"}


def seed_bootstrap(per, a, b, metric, modes, drop=None) -> dict:
    """Paired difference a - b, 95% percentile bootstrap that resamples whole seeds (all modes of a seed together),
    10 000 resamples, RNG seed 0. Its mean is the pooled mean. Pairs with an empty window are dropped for the window
    metric (or if drop is true)."""
    drop = metric == "window_success_E" if drop is None else drop
    cols, oks = [], []
    for mode in modes:
        va, na = f3a._arm_mode_series(per, a, mode, metric)
        vb, _nb = f3a._arm_mode_series(per, b, mode, metric)
        if not va.index.equals(vb.index):
            raise ValueError(f"seed sets differ between {a} and {b} in mode {mode!r}")
        cols.append(va.to_numpy(float) - vb.to_numpy(float))
        oks.append((na.to_numpy() > 0) if drop else np.ones(len(va), dtype=bool))
    d, ok = np.stack(cols, axis=1), np.stack(oks, axis=1)
    ok = ok & np.isfinite(d)
    d = np.where(ok, d, 0.0)
    n = d.shape[0]
    num, den = d.sum(axis=1), ok.sum(axis=1).astype(float)
    keep = den > 0  # seeds without any valid pair (empty window in every mode) are not resampled
    num_k, den_k = num[keep], den[keep]
    n = int(keep.sum())
    idx = np.random.default_rng(0).integers(0, n, size=(10000, n))
    with np.errstate(invalid="ignore", divide="ignore"):
        means = num_k[idx].sum(axis=1) / den_k[idx].sum(axis=1)
    means = means[~np.isnan(means)]
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(num.sum() / den.sum()), "ci_lo": float(lo), "ci_hi": float(hi), "n_seeds": n,
            "n_pairs": int(ok.size), "n_dropped": int(ok.size - ok.sum())}


def _check_marker(marker, run_dir, man) -> None:
    """The once-only marker must say: completed, not voided, this run folder, the manifest's record sha256."""
    try:
        mk = json.loads(Path(marker).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"cannot read the opening marker {marker}: {e}") from e
    if not isinstance(mk, dict) or mk.get("completed") is not True or mk.get("voided") is not False:
        raise ValueError(f"the opening marker {marker} is not completed and unvoided: the run counts as voided, "
                         "whatever its manifest says; no analysis")
    if not mk.get("out") or Path(mk["out"]) != Path(run_dir).resolve():
        raise ValueError("the opening marker names another run folder")
    if not mk.get("record_sha256") or mk["record_sha256"] != man.get("record_sha256"):
        raise ValueError("the opening marker names another record (sha256 differs from the manifest)")


def _complete(df) -> None:
    """Every arm and mode present with the expected number of checkpoints, each exactly seeds 9100..9199, finite ws."""
    for arm in ARMS:
        for mode in MODES:
            sub = df[(df["arm"] == arm) & (df["mode"] == mode)]
            cks = sorted(sub["checkpoint"].unique())
            if len(cks) != len(_CK[arm]) or set(cks) != set(_CK[arm]):
                raise ValueError(f"the run is partial: {arm}/{mode} has checkpoints {cks}")
            for ck in cks:
                if sorted(sub[sub["checkpoint"] == ck]["seed"].tolist()) != TEST_SEEDS:
                    raise ValueError(f"the run is partial: {arm}/{mode}/{ck} does not have exactly seeds 9100..9199")
            if sub["ws"].isna().any() or sub["window_n_E"].isna().any():
                raise ValueError(f"the run is partial: missing ws or window_n_E in {arm}/{mode}")
    if set(df["arm"]) != set(ARMS):
        raise ValueError("the run has other arms than the seven of 20.11")


def _means(per) -> dict:
    out = {}
    for arm, a in per.groupby("arm", sort=False):
        out[str(arm)] = {}
        for mode, m in a.groupby("mode", sort=False):
            seed = m.groupby("seed")[["ws", "success_E", "window_success_E"]].mean()
            out[str(arm)][str(mode)] = {c: (None if seed[c].dropna().empty else float(seed[c].mean()))
                                        for c in seed.columns}
    return out


def _per_checkpoint(per) -> dict:
    out = {}
    for (arm, mode, ck), g in per.groupby(["arm", "mode", "checkpoint"], sort=False):
        out.setdefault(str(arm), {}).setdefault(str(mode), {})[str(ck)] = {
            c: (None if g[c].dropna().empty else float(g[c].mean())) for c in ("ws", "success_E", "window_success_E")}
    return out


def _shield(cdf) -> tuple:
    need = {(a, m, c) for a, m, c in plan((M3, M3U), MODES)}
    got = {(r.arm, r.mode, r.checkpoint) for r in cdf.itertuples()}
    if got != need or len(cdf) != len(need):
        raise ValueError("counters.csv does not hold exactly one row per (arm, mode, checkpoint) of arms 2 and 3")
    counts, totals = {}, {}
    for r in cdf.itertuples():
        counts.setdefault(r.arm, {}).setdefault(r.mode, {})[r.checkpoint] = {k: int(getattr(r, k)) for k in SHIELD_KEYS}
    for arm, modes in counts.items():
        totals[arm] = {m: {k: sum(v[k] for v in cks.values()) for k in SHIELD_KEYS} for m, cks in modes.items()}
    return counts, totals


_SPECS = {"ws_nominal": ("ws", ["nominal"], False), "success_E_nominal": ("success_E", ["nominal"], False),
          "ws_ood": ("ws", list(OOD), False), "success_E_ood": ("success_E", list(OOD), False),
          "window_success_E_ood": ("window_success_E", list(OOD), None)}


def analyse_run(run_dir, out, marker=None) -> dict:
    run_dir, out = Path(run_dir), Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    man = json.loads((run_dir / "manifest.json").read_text())
    if not man.get("final_test"):
        raise ValueError("the run is not a final run")
    if man.get("completed") is not True or man.get("voided") is not False:
        raise ValueError("the run is not complete (partial or voided); no analysis")
    _check_marker(Path(marker or MARKER), run_dir, man)
    per = pd.read_csv(run_dir / "per_episode.csv")
    _complete(per)
    gate = safety_gate(per)
    cnt, tot = _shield(pd.read_csv(run_dir / "counters.csv"))
    comps = {arm: {k: ra._diff(per, M3U, arm, m, modes, drop) for k, (m, modes, drop) in _SPECS.items()}
             for arm in ARMS if arm != M3U}
    sb = {arm: {k: seed_bootstrap(per, M3U, arm, _SPECS[k][0], _SPECS[k][1], _SPECS[k][2])
                for k in ("ws_ood", "success_E_ood", "window_success_E_ood")} for arm in comps}
    hyp = evaluate({"u1_ws": comps[M2]["ws_nominal"], "u1_e": comps[M2]["success_E_nominal"],
                    "u2_ws": comps[M3]["ws_nominal"], "u2_e": comps[M3]["success_E_nominal"],
                    "u3_ws": comps[PACED]["ws_nominal"], "u3_e": comps[PACED]["success_E_nominal"]}, gate["ok"])
    rec = {a: {k: float(comps[a][k]["ci_lo"]) for k in ("ws_nominal", "success_E_nominal")} for a in (MGRU, PDGRU)}
    for d in rec.values():
        d["holds"] = bool(d["ws_nominal"] > 0 and d["success_E_nominal"] > 0)
    holds = all(d["holds"] for d in rec.values())
    text = ("The advantage is not explained by a recurrent network or a longer training (CI lower bounds of nominal WS "
            "and nominal Emergency above 0 against MAPPO-GRU and PD-ES-MAPPO-GRU; descriptive)." if holds else
            "The registered sentence is NOT written: against at least one of MAPPO-GRU and PD-ES-MAPPO-GRU the "
            "nominal WS or the nominal Emergency difference has a CI lower bound that is not above 0.")
    report = {"label": LABEL, "A_ids": A_IDS, "hypotheses": hyp, "safety_gate": gate,
              "consequences": consequences(hyp, gate["ok"]),
              "difference": "arm 3 (M2+M3'-U) minus arm, paired by seed, mean over the checkpoints per episode, 95% "
                            "percentile bootstrap, 10 000 resamples, RNG seed 0, tolerance 1e-9 (A-71)",
              "n_differences": sum(len(c) for c in comps.values()), "differences": comps, "seed_bootstrap": sb,
              "recurrent_statement": {"holds": holds, "per_arm": rec, "text": text}, "per_checkpoint": _per_checkpoint(per),
              "shield_counts": cnt, "shield_totals": tot, "means": _means(per), "pooling_note": POOLING_NOTE,
              "limitation": LIMITATION, "run_git_commit": man.get("git_commit"), "V": man.get("V"),
              "run_manifest_sha256": _sha(run_dir / "manifest.json"),
              "run_per_episode_sha256": _sha(run_dir / "per_episode.csv")}
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    return report


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    ap = argparse.ArgumentParser(description="Confirmation on 9100-9199 (spec 20.11)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dryrun", help="seeds 2000-2099 through the code path of the final run; no success value printed")
    d.add_argument("--out", required=True)
    d.add_argument("--workers", type=int, default=WORKERS)
    d.add_argument("--seeds", type=int, nargs="+", default=None, help="smoke only (subset of 2000-2099); not freezable")
    f = sub.add_parser("freeze", help="write the frozen record (no tag is created)")
    f.add_argument("--out", required=True)
    f.add_argument("--dryrun", required=True)
    f.add_argument("--cool-log", required=True, help="log of the dry run written by run_cool.sh")
    r = sub.add_parser("run", help="the one run on 9100-9199")
    r.add_argument("--out", required=True)
    r.add_argument("--final-test", action="store_true")
    r.add_argument("--frozen", default=None)
    a_ = sub.add_parser("analyse")
    a_.add_argument("--run", required=True)
    a_.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "dryrun":
            res = dryrun(a.out, a.seeds or DRY_SEEDS, a.workers)
            print(json.dumps({"completed": res["completed"], "full_dryrun": res["full_dryrun"],
                              "reproduction": res["reproduction"]}))
        elif a.cmd == "freeze":
            rec = build_record(a.out, a.dryrun, cool_log=a.cool_log)
            print(f"wrote {a.out} (commit {rec['git_commit']}, V {rec['V']}, workers {rec['workers']}, "
                  f"sha256 {_sha(a.out)})")
        elif a.cmd == "run":
            res = run(a.out, TEST_SEEDS, a.final_test, a.frozen)
            print(json.dumps(res))
            return 0 if res["completed"] else 1
        else:
            rep = analyse_run(a.run, a.out)
            h = rep["hypotheses"]
            print(json.dumps({k: {"passes": h[k]["passes"], "claimed": h[k]["claimed"]} for k in h["order"]}))
            print(f"safety gate ok: {rep['safety_gate']['ok']}")
            print("\n".join(rep["consequences"]))
    except Exception:  # noqa: BLE001
        print(traceback.format_exc(), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
