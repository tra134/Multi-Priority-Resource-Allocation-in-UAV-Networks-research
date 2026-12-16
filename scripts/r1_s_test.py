"""S-G5: M2 + M3'-U at N = 16 and N = 24 sensors (spec 20.12, A-99 to A-104).

Five arms at each size (table of 20.12): 1 M2 | 2 M2+M3' (bounded) | 3 M2+M3'-U (main method) | 4 DecOppPaced(2, 2) |
5 Lyapunov (V = 0.01).  Modes nominal, O1, O2, O3.  No slow loop, no LLM, no network.  The learned arms are retrained at
each size (training seeds 0-2, 50 000 episodes, results/r1s_train_<date>/n<N>/{bounded,unbounded}_seed{0,1,2}); the
folder is an argument of `dryrun` and `freeze` and is fixed in the frozen record.

Commands (every long command goes through scripts/run_cool.sh, one thread per process, 2 workers):
  train_command(N, kind, seed, folder)   the exact scripts/train.py command (always with --n-sensors N: train.py's
                                         default 8 overrides the config file)
  equality   M2 and DecOppPaced, nominal, seeds 2000-2099, must reproduce ws and success_E of
             results/f1_sweep_2026-12-02_val/per_episode.csv (eta 0.05) to 1e-9; N = 8 is a control.  Prints only the
             maximum difference.
  dryrun     seeds 9300-9319 only, the code path of the final run.  Prints and writes a technical summary (completeness,
             finite values, counters, time).  NO success value is printed or in the summary; the episode rows are kept in
             a folder named DO_NOT_INSPECT_BEFORE_THE_OPENING_*, nothing is tuned on them.
  freeze     the frozen record (clean tracked tree; no tag is made by this script; the tag r1s-frozen is made by hand)
  run --final-test   the one opening of seeds 9200-9299, BOTH sizes in one opening, once-only marker
             results/R1S_TEST_OPENED.json.  Needs tag r1s-frozen = HEAD, a clean tracked tree, a record whose commit, files
             and dry-run files match, no earlier marker, a new output folder, and a probe (every job built and run for one
             episode on seed 1000, rows discarded).  The marker and the manifest are written with voided true just before
             the first test episode and turn false only on completion; every exception, KeyboardInterrupt and SIGTERM is
             recorded and re-raised; a hard kill leaves voided true.
  analyse    H-S1 to H-S4 in the registered fixed order, safety gate per size over arms 2 AND 3, the consequences of
             20.12, the 40 descriptive differences, per-checkpoint means, shield counts.
Seeds 5000-9399 are refused everywhere except: 9200-9299 in `run --final-test`, 9300-9319 in `dryrun`.  The child
processes check the seeds again.  Every job asserts the size: the config of the size, n_sensors, uav_compute_hz, the
number of actors and the critic input of the learner.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import re
import shutil
import signal
import statistics
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import e2_tune
import r1_analyse as ra
import r1_ext_val as ev
import r1_test as rt
import r1_u_test as ru  # 20.11 runner: statistics, guards and file helpers are imported, not copied

seed_bootstrap = ru.seed_bootstrap  # 20.11 bootstrap (whole-seed intervals), generic in the arms
_sha = ru._sha

A_IDS = ["A-99", "A-100", "A-101", "A-102", "A-103", "A-104"]
TAG = "r1s-frozen"
M2, M3, M3U, PACED, LYAP = ru.M2, ru.M3, ru.M3U, ru.PACED, ru.LYAP
ARMS = (M2, M3, M3U, PACED, LYAP)  # table order of 20.12
MODES = ru.MODES
OOD = ru.OOD
SIZES = (16, 24)
CONTROL_N = 8  # equality control only
F_C8 = 3037877644.5754967  # A-48 at N = 8; uav_compute_hz = F_C8 * N / 8 (A-99)
TRAIN_EPISODES = 50_000
TEST_SEEDS = list(range(9200, 9300))
DRY_SEEDS = list(range(9300, 9320))
EQ_SEEDS = list(range(2000, 2100))
PROBE_SEED = 1000
CLOSED = range(5000, 9400)  # 5000-9399 refused, except the exact final and dry-run lists
V = ru.V
WORKERS = 2
VALID_WORKERS = (2, 4)
CORES = ru.CORES
MIN_FREE_BYTES = ru.MIN_FREE_BYTES
MARKER = ROOT / "results" / "R1S_TEST_OPENED.json"  # fixed place, outside any output folder
HIDDEN = "DO_NOT_INSPECT_BEFORE_THE_OPENING_dryrun_episodes"
THRESHOLDS = ru.THRESHOLDS
TOL = ru.TOL  # A-71
H_S_WS, EMERGENCY_FLOOR = 0.025, -0.010
GATE_COUNTERS = ru.GATE_COUNTERS
SHIELD_KEYS = ru.SHIELD_KEYS
KINDS = ("bounded", "unbounded")
F1_STORED = ROOT / "results/f1_sweep_2026-12-02_val/per_episode.csv"
F1_POLICY = {M2: "DecOpportunisticPacedPrio(m=2,k=3,s=2)", PACED: "DecOpportunisticPaced(m=2,k=2)"}
LYAP_DIR = ru.LYAP_DIR
COLUMNS = ("N", "arm", "mode", "checkpoint", "seed", "ws", "success_E", "success_I", "success_N", "energy",
           "window_success_E", "window_n_E", "violations", "cap_violations", "reserved_violations", "gamma_violations",
           "n_triggers")
_METRICS = ("ws", "success_E", "success_I", "success_N", "energy", "window_success_E")
LABEL = "S-G5: M3'-U at N = 16 and N = 24 on unused seeds 9200-9299 (spec 20.12)"
LABEL_DRY = "dry run on seeds 9300-9319, technical facts only, not a result"
LIMITATION = ("The bootstrap covers episodes, not training seeds (n = 3 per learned arm): a stated limitation. A failed or "
              "diverged run is reported and not replaced.")
CLOSING = "No second run, no new threshold, no tuning after the opening."
SCALING_NOTE = ("The rule parameters of M2, DecOppPaced and Lyapunov were chosen at N = 8 and are kept; they are not tuned "
                "at the new sizes. The result is about this scaling rule only (uav_compute_hz proportional to N, K = 2, "
                "M = 4 subcarriers each).")

_SRC = tuple(sorted(str(q.relative_to(ROOT / "src" / "uavmec")) for q in (ROOT / "src" / "uavmec").rglob("*.py")))
_BASE_FILES = (
    "configs/lin2025_v3_3.yaml", "configs/lin2025_v3_3_n16.yaml", "configs/lin2025_v3_3_n24.yaml",
    "configs/train_residual.yaml", "configs/train_res_abl_unbounded.yaml",
    "results/f3_reselect_2026-12-02/heuristic/selection_heuristic.json", f"{LYAP_DIR}/selection.json",
    *(f"src/uavmec/{s}" for s in _SRC),
    *(f"scripts/{s}" for s in ("r1_s_test.py", "r1_u_test.py", "run_cool.sh", "r1_ext_val.py", "r1_test.py",
                               "r1_baselines.py", "r1_analyse.py", "f3_test.py", "f3_analyse.py", "f3_reselect.py",
                               "e2_tune.py", "e3_test.py", "train.py")))


class ReproductionError(RuntimeError):
    """A re-run row differs from the stored row it must reproduce (equality command)."""


# ------------------------------------------------------------------------------------------------ sizes and training
def cfg_path(n) -> Path:
    n = int(n)
    if n == CONTROL_N:
        return ROOT / "configs" / "lin2025_v3_3.yaml"
    if n in SIZES:
        return ROOT / "configs" / f"lin2025_v3_3_n{n}.yaml"
    raise ValueError(f"no config for N = {n}")


def expected_dims(n) -> dict:
    """What a job at size n must see (A-99, A-101): one actor per sensor, critic input 9N + 14, compute rate F_C8 N / 8."""
    n = int(n)
    return {"n_actors": n, "critic_input": 9 * n + 14, "uav_compute_hz": F_C8 * n / 8.0}


def train_command(n, kind, seed, folder) -> list:
    """The exact training command of one run (always with --n-sensors N: train.py's default 8 overrides the config)."""
    if int(n) not in SIZES or kind not in KINDS:
        raise ValueError(f"bad size or kind: {n}, {kind}")
    algo, tcfg = ("res_gru", "configs/train_residual.yaml") if kind == "bounded" else \
        ("res_abl", "configs/train_res_abl_unbounded.yaml")
    return ["venv/bin/python", "scripts/train.py", "--algo", algo, "--mode", "POS", "--n-sensors", str(int(n)),
            "--seed", str(int(seed)), "--env-config", f"configs/lin2025_v3_3_n{int(n)}.yaml", "--train-config", tcfg,
            "--out", f"{folder}/n{int(n)}/{kind}_seed{int(seed)}", "--resume"]


def checkpoints(n, train_dir) -> dict:
    """{arm: three run folders} of the learned arms at size n."""
    return {M3: tuple(f"{train_dir}/n{int(n)}/bounded_seed{i}" for i in range(3)),
            M3U: tuple(f"{train_dir}/n{int(n)}/unbounded_seed{i}" for i in range(3))}


def _cks(n, arm, train_dir) -> tuple:
    return checkpoints(n, train_dir).get(arm, ("-",))


def plan(sizes=SIZES, arms=ARMS, modes=MODES, train_dir=None) -> list:
    """Jobs (N, arm, mode, checkpoint): size, then arm (table order), then mode, then checkpoint ('-' without one)."""
    return [(n, a, m, c) for n in sizes for a in arms for m in modes for c in _cks(n, a, train_dir)]


def files_for(train_dir) -> list:
    """Every file the freeze hashes: code, configs, selections, and the 12 checkpoints with their manifests."""
    cks = [f"{c}/{f}" for n in SIZES for a in (M3, M3U) for c in checkpoints(n, train_dir)[a]
           for f in ("final.pt", "manifest.json")]
    return [*_BASE_FILES, *cks]


@contextlib.contextmanager
def size_context(n):
    """Point the env builder (e2_tune.CONFIG, used by f3_test.make_env) and the manifest config (r1_baselines.CONFIG) at the
    config of size n for the duration of the block; always restored. N = 8 is allowed (equality control)."""
    p = cfg_path(n)
    before = (e2_tune.CONFIG, rt.rb.CONFIG)
    e2_tune.CONFIG, rt.rb.CONFIG = p, p
    try:
        rt.rb._check_config()
        yield p
    finally:
        e2_tune.CONFIG, rt.rb.CONFIG = before


def check_env(env, n) -> None:
    """An env of the wrong size must never run: sensors, agents, compute rate, critic input, K, M, H and budget."""
    n, cfg = int(n), env.cfg
    want = expected_dims(n)
    from uavmec.config import load_config

    ref = load_config(ROOT / "configs" / "lin2025_v3_3.yaml")
    if cfg.n_sensors != n or env.n_agents != n:
        raise RuntimeError(f"env has {cfg.n_sensors} sensors and {env.n_agents} agents, expected N = {n}")
    if cfg.uav_compute_hz is None or abs(cfg.uav_compute_hz - want["uav_compute_hz"]) > 1e-6 * want["uav_compute_hz"]:
        raise RuntimeError(f"uav_compute_hz = {cfg.uav_compute_hz}, expected {want['uav_compute_hz']} at N = {n}")
    if env.state_dim != want["critic_input"]:
        raise RuntimeError(f"critic input {env.state_dim}, expected {want['critic_input']} at N = {n}")
    for k in ("n_uavs", "n_subcarriers", "n_slots", "sensor_energy_budget_j"):
        if getattr(cfg, k) != getattr(ref, k):
            raise RuntimeError(f"{k} = {getattr(cfg, k)} differs from env-v3.3 ({getattr(ref, k)})")


def check_learner(lrn, n) -> None:
    """One actor per sensor (no sharing) and the critic input 9N + 14 of this size."""
    want = expected_dims(n)
    if len(lrn.actors) != want["n_actors"]:
        raise RuntimeError(f"learner has {len(lrn.actors)} actors, expected {want['n_actors']} at N = {n}")
    got = lrn.critic.trunk[0].in_features
    if got != want["critic_input"]:
        raise RuntimeError(f"learner critic input is {got}, expected {want['critic_input']} at N = {n}")


def check_checkpoint_meta(ck, n, arm, allow_n8=False) -> dict:
    """The manifest of a run folder must say: this size (n_sensors, env config file and the full env config), the algorithm
    of the arm, a training seed index."""
    n = int(n)
    if n not in SIZES and not (allow_n8 and n == CONTROL_N):
        raise ValueError(f"size {n} is not a size of 20.12")
    man = json.loads((ROOT / ck / "manifest.json").read_text())
    ca = man["cli_args"]
    if int(ca["n_sensors"]) != n:
        raise ValueError(f"{ck}: trained with n_sensors = {ca['n_sensors']}, expected {n}")
    if Path(ca["env_config"]).name != cfg_path(n).name:
        raise ValueError(f"{ck}: env config {ca['env_config']} is not {cfg_path(n).name}")
    want_algo = "res_gru" if arm == M3 else "res_abl"
    if ca["algo"] != want_algo:
        raise ValueError(f"{ck}: algo {ca['algo']!r}, expected {want_algo!r} for arm {arm!r}")
    from uavmec.config import load_config

    ref = json.loads(json.dumps(dataclasses.asdict(load_config(cfg_path(n), n_sensors=n)), default=str))
    if man["env_config"] != ref:
        raise ValueError(f"{ck}: the env config in its manifest is not the config of N = {n}")
    return man


def preflight_files(train_dir, root=ROOT, sizes=SIZES, episodes=TRAIN_EPISODES, strict=True) -> None:
    """Config, M2 selection, V, and all 12 checkpoints (final.pt at `episodes`, manifests of the right size, algorithm,
    seed index and, if strict, the registered training config), before any output exists."""
    import torch
    import yaml

    rt.rb._check_config()
    rt.rb._check_m2_selection()
    sel = json.loads((Path(root) / LYAP_DIR / "selection.json").read_text())
    if float(sel["V"]) != V:
        raise ValueError(f"the stored Lyapunov selection has V = {sel['V']}, not {V}")
    for n in sizes:
        for arm, kind in ((M3, "bounded"), (M3U, "unbounded")):
            for i, ck in enumerate(checkpoints(n, train_dir)[arm]):
                d = Path(root) / ck
                for f in ("final.pt", "manifest.json"):
                    if not (d / f).is_file():
                        raise FileNotFoundError(f"missing {d / f}")
                man = check_checkpoint_meta(ck, n, arm)
                if int(man["cli_args"]["seed"]) != i:
                    raise ValueError(f"{ck}: training seed index {man['cli_args']['seed']}, expected {i}")
                if strict:
                    tcfg = train_command(n, kind, i, train_dir)[train_command(n, kind, i, train_dir).index(
                        "--train-config") + 1]
                    want = yaml.safe_load((ROOT / tcfg).read_text())
                    if man["train_config"] != want:
                        raise ValueError(f"{ck}: its training config is not {tcfg}")
                ep = torch.load(d / "final.pt", weights_only=False, map_location="cpu").get("episode")
                if ep != episodes:
                    raise ValueError(f"{d / 'final.pt'} is at episode {ep}, not {episodes} (training not finished)")


# ------------------------------------------------------------------------------------------------ seeds
def check_seed_range(seeds, kind) -> list:
    """The range rule, also used inside the child processes. kinds: equality (any of 2000-2099), probe (exactly 1000),
    dryrun (exactly 9300..9319), final (exactly 9200..9299). 5000-9399 are refused in every kind except the exact list of
    dryrun and final."""
    s = [int(x) for x in seeds]
    if not s:
        raise ValueError("no seeds")
    if len(set(s)) != len(s) or s != sorted(s):
        raise ValueError("seeds must be unique and strictly ascending")
    exact = {"dryrun": DRY_SEEDS, "final": TEST_SEEDS}
    if kind not in ("equality", "probe", *exact):
        raise ValueError(f"unknown seed kind {kind!r}")
    if any(x in CLOSED for x in s) and not (kind in exact and s == list(exact[kind])):
        raise ValueError("seeds in 5000-9399 are closed (spec 20.1, 20.12): 9200-9299 only in `run --final-test`, "
                         "9300-9319 only in `dryrun`")
    if kind == "equality":
        if not all(EQ_SEEDS[0] <= x <= EQ_SEEDS[-1] for x in s):
            raise ValueError("the equality command uses seeds 2000-2099 only")
    elif kind == "probe":
        if s != [PROBE_SEED]:
            raise ValueError(f"the probe uses seed {PROBE_SEED} only")
    elif s != list(exact[kind]):
        raise ValueError("the dry run needs exactly the 20 seeds 9300..9319" if kind == "dryrun" else
                         "--final-test needs exactly the 100 seeds 9200..9299")
    return s


def check_seeds(seeds, kind, git=None) -> list:
    """Range rule; for `final` also tag r1s-frozen = HEAD and a clean tracked tree."""
    s = check_seed_range(seeds, kind)
    if kind == "final":
        git = git or ru._git
        try:
            tag = git(["rev-parse", f"{TAG}^{{commit}}"]).strip()
        except Exception as e:
            raise ValueError(f"--final-test needs git tag {TAG}, which does not exist") from e
        if git(["rev-parse", "HEAD"]).strip() != tag:
            raise ValueError(f"HEAD is not the {TAG} commit")
        ru._clean(git)
    return s


# ------------------------------------------------------------------------------------------------ one job
class EnergyTap:
    """Records the energy of every episode (sum of the task energies of all slots) without changing the env: reset and
    step of THIS env instance are wrapped; energy[seed] is the episode total."""

    def __init__(self, env):
        self.energy, self._seed = {}, None
        reset, step = env.reset, env.step

        def tapped_reset(*a, **kw):
            out = reset(*a, **kw)
            self._seed = kw["seed"] if "seed" in kw else (a[0] if a else None)
            self.energy[self._seed] = 0.0
            return out

        def tapped_step(*a, **kw):
            out = step(*a, **kw)
            self.energy[self._seed] += float(sum(o.energy_j for o in out[4]["outcomes"]))
            return out

        env.reset, env.step = tapped_reset, tapped_step


def _normalise(row, n, arm, mode, ck) -> dict:
    nan = float("nan")
    out = {"N": int(n), "arm": arm, "mode": mode, "checkpoint": ck, "seed": int(row["seed"])}
    for c in COLUMNS[5:]:
        out[c] = row.get(c, 0 if c == "n_triggers" else nan)
    return out


def _frame(rows, n, arm, mode, ck) -> pd.DataFrame:
    return pd.DataFrame([_normalise(r, n, arm, mode, ck) for r in rows], columns=list(COLUMNS))


def make_rule(arm):
    """The three rule arms, parameters of N = 8 kept (20.12 section 2): M2 = DecOppPacedPrio(2, 3, 2), DecOppPaced(2, 2),
    Lyapunov V = 0.01 (F-38)."""
    from uavmec.baselines import policies
    from uavmec.baselines.lyapunov import LyapunovEnergyQueue

    if arm == M2:
        rt.rb._check_m2_selection()
        return policies.DecOpportunisticPacedPrio(2.0, 3.0, 2.0)
    if arm == PACED:
        return policies.DecOpportunisticPaced(2.0, 2.0)
    if arm == LYAP:
        return LyapunovEnergyQueue(V)
    raise ValueError(f"{arm!r} is not a rule arm")


def _rule_rows(env, pol, seeds) -> list:
    """Episode loop of f3_test._heuristic_rows (heuristics have no shield: violations 0), plus the energy of the episode."""
    from e3_test import _episode_metrics

    tap, rows = EnergyTap(env), []
    for s in seeds:
        obs, info = env.reset(seed=s)
        win, rng, outs = info.get("ood"), np.random.default_rng(s), []
        while True:
            obs, _r, _t, tr, inf = env.step(pol.act(env, obs, rng))
            outs.append(inf["outcomes"])
            if tr:
                break
        rows.append({"seed": s, "violations": 0, "reserved_violations": 0, "energy": tap.energy[s],
                     **_episode_metrics(outs, win, env.cfg.class_weights)})
    return rows


def _rule_job(n, arm, mode, seeds):
    f3 = rt.rb.f3
    env = f3.guard_test_env(f3.make_env(mode), mode)
    check_env(env, n)
    return _frame(_rule_rows(env, make_rule(arm), seeds), n, arm, mode, "-"), None


def _counted_rows(n, arm, mode, seeds, ck):
    """Arms 2 and 3 through the ablation class, so that the shield counters exist; no slow loop, default directive.
    Arm 2 is the bounded M3' checkpoint with all components active, arm 3 the unbounded learner of its own manifest
    (as r1_u_test._counted_rows). The size, the manifest and the learner are checked."""
    from uavmec.agents import residual_m2 as r
    from uavmec.control import m4

    f3 = rt.rb.f3
    env = f3.guard_test_env(f3.make_env(mode), mode)
    check_env(env, n)
    check_checkpoint_meta(ck, n, arm, allow_n8=False)
    lrn = ev._build_learner("fix_m" if arm == M3 else "unbounded", ck, env)
    if arm == M3:
        lrn.set_active([True, True, True])
    check_learner(lrn, n)
    if bool(lrn.policy.bounded) != (arm == M3):
        raise ValueError(f"{arm}: the learner has bounded={lrn.policy.bounded}")
    tap = EnergyTap(env)
    pol = lrn.policy
    pol.n_actions = pol.n_shield_changed = pol.n_above_cap = 0  # counters reset per job
    trig, rule = m4.HybridTrigger(1e9, 1e9, 1e9, inert=("u", "v", "k")), r.rule_from_config(0)
    rows, _slots = r.run_m4v2_episodes(env, lrn, list(seeds), trig, rule, rule)
    ev.check_no_slow_loop(rows, arm)
    for row in rows:
        row["energy"] = tap.energy[row["seed"]]
    cnt = {"N": int(n), "arm": arm, "mode": mode, "checkpoint": ck, "n_actions": int(pol.n_actions),
           "n_shield_changed": int(pol.n_shield_changed), "n_above_cap": int(pol.n_above_cap)}
    return _frame(rows, n, arm, mode, ck), cnt


def _run_job(n, arm, mode, ck, seeds, kind, fail_arm=None, guard=None):
    """One independent job: (per-episode frame, counters or None). Used in-process and in the worker processes."""
    seeds = check_seed_range(seeds, kind)  # the seed guard also holds in a child process
    if kind == "final":
        ru._check_final_guard(guard)  # the child checks the opening itself
    if int(n) not in (*SIZES, *((CONTROL_N,) if kind == "equality" else ())):
        raise ValueError(f"size {n} is not allowed for kind {kind!r}")
    if fail_arm is not None and arm == fail_arm:
        raise RuntimeError(f"injected failure in arm {arm!r}")
    with size_context(n):
        if arm in (M3, M3U):
            return _counted_rows(n, arm, mode, seeds, ck)
        return _rule_job(n, arm, mode, seeds)


def _worker(idx, n, arm, mode, ck, seeds, kind, fail_arm, guard=None):
    """Entry point of a child process (the module is imported there by name, scripts/ is on the inherited sys.path)."""
    t0 = time.perf_counter()
    df, cnt = _run_job(n, arm, mode, ck, seeds, kind, fail_arm, guard)
    return idx, df, cnt, time.perf_counter() - t0


def _register_module() -> None:
    """Tests load this file by path without registering it; spawn pickles functions by module name, so register it."""
    if __name__ not in sys.modules:
        import types

        me = types.ModuleType(__name__)
        me.__dict__.update(globals())
        sys.modules[__name__] = me


def execute(jobs, seeds, kind, workers, on_done, runner=None, fail_arm=None, guard=None, times=None) -> None:
    """Run all jobs and call on_done(job index, frame, counters) in this process for every finished job (completion
    order). Any failure terminates the children, cancels the pending jobs and is re-raised. `runner` (tests) is called
    in-process, serially, as runner(N, arm, mode, seeds, ck). times[i] = seconds of job i, if a dict is given."""
    seeds = check_seed_range(seeds, kind)
    times = {} if times is None else times
    if runner is not None or int(workers) <= 1:
        for i, (n, arm, mode, ck) in enumerate(jobs):
            t0 = time.perf_counter()
            df, cnt = runner(n, arm, mode, seeds, ck) if runner is not None else _run_job(n, arm, mode, ck, seeds, kind,
                                                                                         fail_arm, guard)
            times[i] = time.perf_counter() - t0
            on_done(i, df, cnt)
        return
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    _register_module()
    with ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn"), initializer=ev._worker_init) as ex:
        try:
            futs = [ex.submit(_worker, i, *jobs[i], seeds, kind, fail_arm, guard) for i in range(len(jobs))]
            for f in as_completed(futs):
                i, df, cnt, secs = f.result()
                times[i] = secs
                on_done(i, df, cnt)
        except BaseException:
            for p in list(getattr(ex, "_processes", {}).values()):
                try:
                    p.terminate()
                except Exception:  # noqa: BLE001, S110
                    pass
            ex.shutdown(wait=True, cancel_futures=True)
            raise


def _counters_frame(parts) -> pd.DataFrame:
    return pd.DataFrame([c for c in parts if c is not None], columns=["N", "arm", "mode", "checkpoint", *SHIELD_KEYS])


def _technical_check(df, cnt, job, seeds) -> None:
    """Completeness and finite values of one job's rows, without looking at any success value."""
    n, arm, mode, ck = job
    where = f"{n}/{arm}/{mode}/{ck}"
    if df.empty or list(df["seed"]) != list(seeds):
        raise ValueError(f"{where}: expected one row for each of the seeds {seeds[0]}..{seeds[-1]}")
    if list(df.columns) != list(COLUMNS):
        raise ValueError(f"{where}: unexpected columns")
    if not ((df["N"] == n).all() and (df["arm"] == arm).all() and (df["mode"] == mode).all()
            and (df["checkpoint"] == ck).all()):
        raise ValueError(f"{where}: rows do not belong to this job (N, arm, mode or checkpoint differ)")
    if not np.isfinite(df["ws"].to_numpy(float)).all() or not np.isfinite(df["energy"].to_numpy(float)).all():
        raise ValueError(f"{where}: ws or energy is not finite")
    if df["window_n_E"].isna().any():
        raise ValueError(f"{where}: window_n_E is missing")
    if arm in (M3, M3U):
        if cnt is None or any(k not in cnt for k in SHIELD_KEYS) or int(cnt.get("N", -1)) != n:
            raise ValueError(f"{where}: no shield counters")
        if df[list(GATE_COUNTERS)].isna().any().any():
            raise ValueError(f"{where}: NaN in a violation counter")


# ------------------------------------------------------------------------------------------------ preflight
def preflight_final(runner, out, marker, workers, train_dir, sizes=SIZES, arms=ARMS, modes=MODES, fail_arm=None) -> dict:
    """Every job built and run for ONE episode on seed 1000 through the same `execute` (the process pool with the recorded
    number of workers), rows discarded, nothing printed. window_n_E equal across arms of a size and mode, counters present
    for arms 2 and 3, probe files writable where the output and the marker go, free disk space. Any failure raises;
    nothing persistent is written."""
    jobs, got = plan(sizes, arms, modes, train_dir), {}
    execute(jobs, [PROBE_SEED], "probe", workers, lambda i, df, cnt: got.__setitem__(i, (df, cnt)), runner, fail_arm)
    win = {}
    for i, job in enumerate(jobs):
        df, cnt = got[i]
        _technical_check(df, cnt, job, [PROBE_SEED])
        win.setdefault((job[0], job[2]), set()).add(int(df["window_n_E"].iloc[0]))
    bad = {f"{n}/{m}": sorted(v) for (n, m), v in win.items() if len(v) != 1}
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
    return {"window_n_E_seed_1000": {f"{n}/{m}": next(iter(v)) for (n, m), v in win.items()}, "free_bytes": free,
            "workers": int(workers)}


# ------------------------------------------------------------------------------------------------ equality
def equality(sizes=(CONTROL_N, *SIZES), seeds=EQ_SEEDS, stored=F1_STORED) -> dict:
    """M2 and DecOppPaced, nominal, through the job code of this script, against the stored F1 rows (eta 0.05) of the
    same size: ws and success_E must agree to TOL, seed by seed. Returns the largest difference per size."""
    seeds = check_seed_range(seeds, "equality")
    sizes = [int(n) for n in sizes]
    if not sizes or any(n not in (CONTROL_N, *SIZES) for n in sizes):
        raise ValueError(f"sizes must be a subset of {(CONTROL_N, *SIZES)}")
    if not Path(stored).is_file():
        raise ValueError(f"stored rows not found: {stored}")
    st = pd.read_csv(stored)
    st = st[np.isclose(st["eta"], 0.05)]
    res = {"max_diff": {}, "n_compared": {}}
    for n in sizes:
        worst, count = 0.0, 0
        for arm in (M2, PACED):
            df, _c = _run_job(n, arm, "nominal", "-", seeds, "equality")
            ref = st[(st["N"] == n) & (st["policy"] == F1_POLICY[arm])].set_index("seed")
            for row in df.itertuples():
                if row.seed not in ref.index:
                    raise ReproductionError(f"N = {n}, {arm}: seed {row.seed} is not in the stored rows")
                for col in ("ws", "success_E"):
                    a, b = float(getattr(row, col)), float(ref.loc[row.seed, col])
                    d = 0.0 if (np.isnan(a) and np.isnan(b)) else abs(a - b)
                    if not d <= TOL:
                        raise ReproductionError(f"N = {n}, {arm}, seed {row.seed}, column {col}: {a!r} differs from "
                                                f"stored {b!r}")
                    worst, count = max(worst, d), count + 1
        res["max_diff"][n], res["n_compared"][n] = worst, count
    return res


# ------------------------------------------------------------------------------------------------ dry run
def _summary(jobs, results, times, seeds, train_dir, wall, workers) -> dict:
    shield, viol, per_size, nan_cells, finite = {}, {}, {}, 0, True
    for i, (n, arm, mode, ck) in enumerate(jobs):
        df, cnt = results[i]
        nan_cells += int(df[["success_E", "success_I", "success_N"]].isna().to_numpy().sum())
        finite = finite and bool(np.isfinite(df["ws"].to_numpy(float)).all() and np.isfinite(df["energy"].to_numpy(float)).all())
        if arm in (M3, M3U):
            t = shield.setdefault(str(n), {}).setdefault(arm, {}).setdefault(mode, dict.fromkeys(SHIELD_KEYS, 0))
            for k in SHIELD_KEYS:
                t[k] += int(cnt[k])
            v = viol.setdefault(str(n), {}).setdefault(arm, {}).setdefault(mode, dict.fromkeys(GATE_COUNTERS, 0))
            for k in GATE_COUNTERS:
                v[k] += int(df[k].sum())
    for n in sorted({j[0] for j in jobs}):
        idx = [i for i, j in enumerate(jobs) if j[0] == n]
        per_size[str(n)] = {**expected_dims(n), "n_jobs": len(idx), "episodes": len(idx) * len(seeds),
                            "job_seconds_sum": round(sum(times[i] for i in idx), 3)}
    secs = [times[i] for i in range(len(jobs))]
    return {"label": LABEL_DRY, "technical_ok": True, "all_finite": finite, "n_nan_success_cells": nan_cells,
            "n_jobs": len(jobs), "episodes_per_job": len(seeds), "seeds": f"{seeds[0]}-{seeds[-1]}",
            "train_dir": train_dir, "workers": workers, "per_size": per_size, "shield_totals": shield,
            "violation_totals": viol,
            "seconds": {"wall": round(wall, 3), "jobs_sum": round(sum(secs), 3), "job_min": round(min(secs), 3),
                        "job_median": round(statistics.median(secs), 3), "job_max": round(max(secs), 3)},
            "note": "technical facts only; no outcome value is printed or stored here"}


def dryrun(out, train_dir, seeds=None, workers=WORKERS, runner=None, root=ROOT, sizes=SIZES, arms=ARMS, modes=MODES,
           git=None, files=None, episodes=TRAIN_EPISODES, strict=True) -> dict:
    """Seeds 9300-9319 through the code path of the final run (`execute`, one file per job). Writes the episode rows
    into a folder that is not to be opened; the summary and the screen get technical facts only."""
    out, sizes, arms, modes, workers = Path(out).resolve(), tuple(sizes), tuple(arms), tuple(modes), int(workers)
    git, root = git or ru._git, Path(root)
    seeds = check_seed_range(DRY_SEEDS if seeds is None else seeds, "dryrun")
    if workers < 1 or not sizes or any(s not in SIZES for s in sizes) or not arms or any(a not in ARMS for a in arms) \
            or not modes or any(m not in MODES for m in modes):
        raise ValueError("bad workers, sizes, arms or modes")
    if out.exists():
        raise FileExistsError(f"output directory exists: {out}")
    if runner is None:
        preflight_files(train_dir, root, sizes, episodes, strict)
    files = list(files_for(train_dir) if files is None else files)
    miss = [f for f in files if not (root / f).is_file()]
    if miss:
        raise FileNotFoundError(f"missing input files: {miss}")
    jobs = plan(sizes, arms, modes, train_dir)
    full = seeds == DRY_SEEDS and sizes == SIZES and arms == ARMS and modes == MODES
    man = {"label": LABEL_DRY, "llm_client": "none", "git_commit": git(["rev-parse", "HEAD"]).strip(),
           "git_clean": not git(["status", "--porcelain", "--untracked-files=no"]).strip(),
           "git_status_porcelain": git(["status", "--porcelain"]).splitlines(),
           "files_sha256": {f: ru._sha(root / f) for f in files}, "script_sha256": ru._sha(Path(__file__)),
           "seeds": list(seeds), "n_seeds": len(seeds), "sizes": list(sizes), "modes": list(modes), "arms": list(arms),
           "n_jobs": len(jobs), "workers": workers, "cores": CORES, "full_dryrun": bool(full),
           "train_dir": train_dir, "hidden_dir": HIDDEN, "timestamp": datetime.now(UTC).isoformat(),
           "completed": False, "failed": False, "technical_ok": False, "error": None}
    out.mkdir(parents=True)
    ru._atomic_write(out / "manifest.json", json.dumps(man, indent=2))
    results, times = {}, {}
    try:
        old = signal.signal(signal.SIGTERM, ru._term)
    except ValueError:  # not the main thread
        old = None

    def on_done(i, df, cnt):
        _technical_check(df, cnt, jobs[i], seeds)
        ru._save_job(out / HIDDEN / "jobs", i, df, cnt)
        results[i] = (df, cnt)
        print(f"[r1s-dry] job {i + 1}/{len(jobs)} done", flush=True)

    t0 = time.perf_counter()
    try:
        execute(jobs, seeds, "dryrun", workers, on_done, runner, times=times)
        wall = time.perf_counter() - t0
        pd.concat([results[i][0] for i in range(len(jobs))], ignore_index=True).to_csv(
            out / HIDDEN / "per_episode.csv", index=False)
        _counters_frame([results[i][1] for i in range(len(jobs))]).to_csv(out / "counters.csv", index=False)
        summ = _summary(jobs, results, times, seeds, train_dir, wall, workers)
        (out / "summary.json").write_text(json.dumps(summ, indent=2))
        man.update(completed=True, technical_ok=True, versions=ru.ev_versions(), finished=datetime.now(UTC).isoformat())
        ru._atomic_write(out / "manifest.json", json.dumps(man, indent=2))
    except BaseException as e:
        man.update(completed=False, failed=True, technical_ok=False, error=f"{type(e).__name__}: {e}",
                   finished=datetime.now(UTC).isoformat())
        try:
            ru._atomic_write(out / "manifest.json", json.dumps(man, indent=2))
            (out / "errors.txt").write_text(traceback.format_exc())
        except BaseException:  # noqa: BLE001, S110
            pass
        raise
    finally:
        if old is not None:
            signal.signal(signal.SIGTERM, old)
    return summ


# ------------------------------------------------------------------------------------------------ record
def _validate_dryrun(d, git, root, files, train_dir) -> dict:
    d = Path(d)
    man = json.loads((d / "manifest.json").read_text())
    try:
        summ = json.loads((d / "summary.json").read_text())
    except (OSError, json.JSONDecodeError):
        summ = {}
    n_jobs = len(plan(SIZES, ARMS, MODES, train_dir))
    why = None
    if man.get("completed") is not True or man.get("failed") is not False:
        why = "is incomplete or failed"
    elif man.get("technical_ok") is not True or summ.get("technical_ok") is not True:
        why = "did not pass its technical checks"
    elif man.get("full_dryrun") is not True or man.get("seeds") != DRY_SEEDS:
        why = "is not a full dry run on seeds 9300-9319"
    elif man.get("script_sha256") != ru._sha(Path(__file__)):
        why = "was made with another version of this script"
    elif man.get("arms") != list(ARMS) or man.get("modes") != list(MODES) or man.get("sizes") != list(SIZES) \
            or man.get("n_jobs") != n_jobs:
        why = "has other sizes, arms, modes or jobs"
    elif man.get("workers") not in VALID_WORKERS:
        why = "used a number of workers other than 2 or 4"
    elif man.get("train_dir") != train_dir:
        why = f"used the training folder {man.get('train_dir')!r}, not {train_dir!r}"
    elif man.get("hidden_dir") != HIDDEN or not (d / HIDDEN / "per_episode.csv").is_file() \
            or len(pd.read_csv(d / HIDDEN / "per_episode.csv")) != n_jobs * len(DRY_SEEDS):
        why = "has no complete episode file"
    if why:
        raise ValueError(f"the dry run {why}")
    head = git(["rev-parse", "HEAD"]).strip()
    if man.get("git_clean") is not True:
        raise ValueError("the dry run was made with a modified tracked tree")
    if man.get("git_commit") != head:
        raise ValueError(f"the dry run was made at another commit: git_commit {man.get('git_commit')} is not HEAD {head}")
    hashes = man.get("files_sha256") or {}
    for f in files:
        if hashes.get(f) != ru._sha(Path(root) / f):
            raise ValueError(f"the dry run was made with another version of {f}")
    if set(hashes) != set(files):
        raise ValueError("the dry run hashed another list of files")
    return man


def _check_cool_log(path, dryrun_dir, workers, train_dir) -> float:
    """The log of run_cool.sh for THIS dry run: exactly one START (command is a dryrun of r1_s_test.py naming this folder,
    the training folder and the recorded number of workers; pause_c 75, resume_c 65, cpus 12-19) and exactly one END
    (exit_code 0, max_temp_c <= 85)."""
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
    if "dryrun" not in tokens or not any(t.endswith("r1_s_test.py") for t in tokens):
        raise ValueError(f"cool log {path}: the command is not a dryrun of r1_s_test.py")
    folder, want = ru._arg_after(tokens, "--out"), Path(dryrun_dir).resolve()
    if folder is None or want not in {Path(folder).resolve(), (ROOT / folder).resolve()}:
        raise ValueError(f"cool log {path}: the command does not name the dry-run folder {want}")
    if ru._arg_after(tokens, "--train-dir") != train_dir:
        raise ValueError(f"cool log {path}: the command does not name the training folder {train_dir}")
    w = ru._arg_after(tokens, "--workers")
    if int(w if w is not None else WORKERS) != int(workers):
        raise ValueError(f"cool log {path}: the command used {w} workers, the dry run recorded {workers}")
    m = re.search(r"exit_code=(\d+)\s+max_temp_c=([0-9.]+)", ends[0])
    if not m or int(m.group(1)) != 0:
        raise ValueError(f"cool log {path}: the END line does not show exit_code 0")
    mx = float(m.group(2))
    if mx > THRESHOLDS["dryrun_max_c"]:
        raise ValueError(f"the dry run reached {mx} C, above the {THRESHOLDS['dryrun_max_c']} C limit of 20.12; "
                         "reduce the workers to 2 and repeat the dry run")
    return mx


def _expected(dryrun_dir, train_dir, git, root, files, cool_log) -> dict:
    root = Path(root)
    files = list(files_for(train_dir) if files is None else files)
    miss = [f for f in files if not (root / f).is_file()]
    if miss:
        raise FileNotFoundError(f"missing input files: {miss}")
    if cool_log is None:
        raise ValueError("the cool log of the dry run (run_cool.sh --log) is required: freeze --cool-log")
    d = Path(dryrun_dir).resolve()
    man = _validate_dryrun(d, git, root, files, train_dir)
    mx = _check_cool_log(cool_log, d, man["workers"], train_dir)
    blk = {"dir": str(d), "workers": man["workers"], "manifest_sha256": ru._sha(d / "manifest.json"),
           "summary_sha256": ru._sha(d / "summary.json"),
           "episodes_sha256": ru._sha(d / HIDDEN / "per_episode.csv"), "cool_log": str(Path(cool_log).resolve()),
           "cool_log_sha256": ru._sha(cool_log), "max_temp_c": mx}
    return {"git_commit": git(["rev-parse", "HEAD"]).strip(), "A_ids": A_IDS, "arms": list(ARMS), "modes": list(MODES),
            "sizes": list(SIZES), "test_seeds": [TEST_SEEDS[0], TEST_SEEDS[-1]], "V": V, "workers": blk["workers"],
            "cores": CORES, "thresholds": THRESHOLDS, "train_dir": train_dir,
            "files_sha256": {f: ru._sha(root / f) for f in files}, "dryrun": blk}


def build_record(out, dryrun_dir, train_dir, git=None, root=ROOT, files=None, cool_log=None) -> dict:
    out, git = Path(out), git or ru._git
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    ru._clean(git)
    rec = {**_expected(dryrun_dir, train_dir, git, root, files, cool_log), "timestamp": datetime.now(UTC).isoformat()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2, sort_keys=True))
    return rec


def verify_record(path, git=None, root=ROOT, files=None) -> dict:
    rec = json.loads(Path(path).read_text())
    if not isinstance(rec, dict) or not isinstance(rec.get("dryrun"), dict) or "dir" not in rec["dryrun"] \
            or not isinstance(rec.get("train_dir"), str):
        raise TypeError("frozen record is not a record of this script")
    files = list(files_for(rec["train_dir"]) if files is None else files)
    want = _expected(rec["dryrun"]["dir"], rec["train_dir"], git or ru._git, root, files, rec["dryrun"].get("cool_log"))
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
def run(out, seeds, final_test=False, frozen=None, runner=None, git=None, root=ROOT, files=None, marker=None,
        _fail_arm=None) -> dict:
    """The one run on 9200-9299, both sizes. Everything that can be checked is checked before the marker exists."""
    git, root, marker = git or ru._git, Path(root), Path(marker or MARKER)
    if not final_test:
        raise ValueError("only `run --final-test` exists: seeds 9200-9299 are the only seeds this command runs")
    seeds = check_seeds(seeds, "final", git)
    if frozen is None:
        raise ValueError("--final-test needs --frozen")
    out = Path(out).resolve()
    rec = verify_record(frozen, git, root, files)
    if marker.exists():
        raise FileExistsError(f"the test seeds were already opened (marker {marker} exists)")
    if out.exists():
        raise FileExistsError(f"output directory exists: {out}")
    train_dir, workers = rec["train_dir"], int(rec["workers"])
    if runner is None:
        preflight_files(train_dir, root)
    jobs = plan(SIZES, ARMS, MODES, train_dir)
    probe = preflight_final(runner, out, marker, workers, train_dir, fail_arm=_fail_arm)  # the pool, before the marker
    import torch

    manifest = {"label": LABEL, "A_ids": A_IDS, "final_test": True, "git_commit": git(["rev-parse", "HEAD"]).strip(),
                "git_status_porcelain": git(["status", "--porcelain"]).splitlines(), "seeds": list(seeds),
                "n_seeds": len(seeds), "sizes": list(SIZES), "modes": list(MODES), "arms": list(ARMS), "V": V,
                "n_jobs": len(jobs), "workers": workers, "cores": CORES, "out": str(out), "llm_client": "none",
                "train_dir": train_dir, "checkpoints": {str(n): {a: list(c) for a, c in checkpoints(n, train_dir).items()}
                                                         for n in SIZES},
                "record_sha256": ru._sha(frozen), "script_sha256": ru._sha(Path(__file__)),
                "files_sha256": rec["files_sha256"],
                "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__},
                "probe": probe, "timestamp": datetime.now(UTC).isoformat(), "completed": False, "voided": True,
                "n_rows": 0}
    out.mkdir(parents=True)
    ru._atomic_write(out / "manifest.json", json.dumps(manifest, indent=2))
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
        old = signal.signal(signal.SIGTERM, ru._term)
    except ValueError:  # not the main thread
        old = None
    results = {}

    def on_done(i, df, cnt):
        ru._save_job(out / "jobs", i, df, cnt)
        results[i] = (df, cnt)
        print(f"[r1s] job {i + 1}/{len(jobs)} done", flush=True)

    try:
        execute(jobs, seeds, "final", workers, on_done, runner, _fail_arm,
                guard={"marker": str(marker), "out": str(out)})
        ordered = [results[i] for i in range(len(jobs))]
        per = pd.concat([d for d, _c in ordered], ignore_index=True)
        per.to_csv(out / "per_episode.csv", index=False)
        _counters_frame([c for _d, c in ordered]).to_csv(out / "counters.csv", index=False)
        finished = datetime.now(UTC).isoformat()
        manifest.update(completed=True, voided=False, n_rows=len(per), finished=finished)
        ru._atomic_write(out / "manifest.json", json.dumps(manifest, indent=2))
        d = json.loads(marker.read_text())
        ru._atomic_write(marker, json.dumps({**d, "voided": False, "completed": True, "finished": finished}, indent=2))
    except BaseException as e:
        err = f"{type(e).__name__}: {e}"
        for write in (lambda: (out / "errors.txt").write_text(traceback.format_exc()),
                      lambda: ru._atomic_write(out / "manifest.json", json.dumps(
                          {**manifest, "completed": False, "voided": True, "n_rows": len(results) * len(seeds),
                           "finished": datetime.now(UTC).isoformat()}, indent=2)),
                      lambda: ru._void_marker(marker, err)):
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
    """H-S1 to H-S4 in the fixed order of 20.12. `stats` holds {mean, ci_lo, ci_hi, n} for s1_ws, s1_e (N = 16, arm 3 minus
    arm 1), s2_ws, s2_e (N = 24, minus arm 1), s3_ws, s3_e (N = 16, minus arm 4), s4_ws, s4_e (N = 24, minus arm 4).
    H-S1/H-S2: WS mean >= +2.5 pp (tolerance 1e-9) with CI lower bound > 0, and Emergency mean >= -1.0 pp (mean only).
    H-S3/H-S4: CI lower bound > 0 for WS and for Emergency. `gate_ok` {16: bool, 24: bool}: a size whose safety gate failed
    has its hypotheses not passed. `claimed` also needs all earlier hypotheses to pass."""
    spec = [("H-S1", 16, M2, "s1", True), ("H-S2", 24, M2, "s2", True), ("H-S3", 16, PACED, "s3", False),
            ("H-S4", 24, PACED, "s4", False)]
    out, ok = {"order": [h for h, *_ in spec]}, True
    for name, n, against, key, vs_m2 in spec:
        w, e = stats[f"{key}_ws"], stats[f"{key}_e"]
        if vs_m2:
            ws_ok, e_ok = bool(w["mean"] >= H_S_WS - TOL and w["ci_lo"] > 0), bool(e["mean"] >= EMERGENCY_FLOOR - TOL)
            rule = "WS diff >= +2.5 pp and CI lower bound > 0; Emergency diff mean >= -1.0 pp (interval reported only)"
        else:
            ws_ok, e_ok = bool(w["ci_lo"] > 0), bool(e["ci_lo"] > 0)
            rule = "CI lower bound > 0 for the WS and for the Emergency difference; no minimum size"
        rule_ok, gate = ws_ok and e_ok, bool(gate_ok[n])
        passes = rule_ok and gate
        ok = ok and passes
        out[name] = {"size": n, "against": against, "passes": passes, "claimed": ok, "rule_ok": rule_ok,
                     "gate_ok": gate, "ws": w, "emergency": e, "ws_ok": ws_ok, "emergency_ok": e_ok, "rule": rule}
    return out


def consequences(hyp, gate_ok) -> list:
    """The consequences fixed in 20.12, as sentences."""
    out = []
    for n in SIZES:
        if not gate_ok[n]:
            out.append(f"At N = {n} the safety gate failed: the arm is reported as unsafe and the hypotheses of that size "
                       "count as not passed.")
    c = [hyp[h]["claimed"] for h in hyp["order"]]
    if c[0] and c[1]:
        out.append("H-S1 and H-S2 pass: the paper may say that the gain over M2 holds at 8, 16 and 24 sensors under this "
                   "scaling rule.")
    elif c[0]:
        out.append("Only H-S1 passes: the claim stops at 16.")
    else:
        out.append("H-S1 fails: the claim stays at N = 8 and the negative result is reported.")
    for h, label in (("H-S3", "N = 16"), ("H-S4", "N = 24")):
        if hyp[h]["claimed"]:
            out.append(f"{h} passes: at {label} M2 + M3'-U has a higher WS and a higher Emergency success than DecOppPaced.")
        else:
            out.append(f"{h} is not claimed (it fails, or an earlier hypothesis failed, or the gate failed): no claim of a "
                       f"higher WS and Emergency success than DecOppPaced is made at {label}.")
    out.append("Any hypothesis after the first failed one is descriptive.")
    out.append("The main method of the paper does not change in any case.")
    out.append("Results hold with this budget (50 000 episodes per run, training seeds 0-2, no extension).")
    out.append(CLOSING)
    return out


def gate_by_size(per) -> dict:
    """Safety gate of 20.12, judged separately at each size over arms 2 AND 3 (all modes, all checkpoints)."""
    return {n: ru.safety_gate(per[per["N"] == n]) for n in SIZES}


def _check_marker(marker, run_dir, man) -> None:
    ru._check_marker(marker, run_dir, man)


def _complete(df, train_dir) -> None:
    """Every size, arm and mode present with its checkpoints, each exactly seeds 9200..9299, finite ws."""
    if set(df["N"]) != set(SIZES) or set(df["arm"]) != set(ARMS):
        raise ValueError("the run is partial: other sizes or arms than the five of 20.12")
    for n in SIZES:
        for arm in ARMS:
            for mode in MODES:
                sub = df[(df["N"] == n) & (df["arm"] == arm) & (df["mode"] == mode)]
                want = set(_cks(n, arm, train_dir))
                if set(sub["checkpoint"].unique()) != want:
                    raise ValueError(f"the run is partial: {n}/{arm}/{mode} has checkpoints "
                                     f"{sorted(sub['checkpoint'].unique())}")
                for ck in want:
                    if sorted(sub[sub["checkpoint"] == ck]["seed"].tolist()) != TEST_SEEDS:
                        raise ValueError(f"the run is partial: {n}/{arm}/{mode}/{ck} does not have exactly seeds "
                                         "9200..9299")
                if sub["ws"].isna().any() or sub["window_n_E"].isna().any() or sub["energy"].isna().any():
                    raise ValueError(f"the run is partial: missing ws, energy or window_n_E in {n}/{arm}/{mode}")
                if mode == "nominal" and sub["success_E"].isna().any():  # else H-S1 to H-S4 would fail silently
                    raise ValueError(f"missing success_E in {n}/{arm}/{mode}")


def _mean_or_none(s):
    s = s.dropna()
    return None if s.empty else float(s.mean())


def _means(per) -> dict:
    out = {}
    for n, a_n in per.groupby("N", sort=True):
        out[str(n)] = {}
        for arm, a in a_n.groupby("arm", sort=False):
            out[str(n)][str(arm)] = {}
            for mode, m in a.groupby("mode", sort=False):
                seed = m.groupby("seed")[list(_METRICS)].mean()
                out[str(n)][str(arm)][str(mode)] = {c: _mean_or_none(seed[c]) for c in _METRICS}
    return out


def _per_checkpoint(per) -> dict:
    out = {}
    for (n, arm, mode, ck), g in per.groupby(["N", "arm", "mode", "checkpoint"], sort=False):
        out.setdefault(str(n), {}).setdefault(str(arm), {}).setdefault(str(mode), {})[str(ck)] = {
            c: _mean_or_none(g[c]) for c in _METRICS}
    return out


def _shield(cdf, train_dir) -> tuple:
    need = {(n, a, m, c) for n, a, m, c in plan(SIZES, (M3, M3U), MODES, train_dir)}
    got = {(int(r.N), r.arm, r.mode, r.checkpoint) for r in cdf.itertuples()}
    if got != need or len(cdf) != len(need):
        raise ValueError("counters.csv does not hold exactly one row per (N, arm, mode, checkpoint) of arms 2 and 3")
    counts, totals = {}, {}
    for r in cdf.itertuples():
        counts.setdefault(str(int(r.N)), {}).setdefault(r.arm, {}).setdefault(r.mode, {})[r.checkpoint] = {
            k: int(getattr(r, k)) for k in SHIELD_KEYS}
    for n, arms in counts.items():
        for arm, modes in arms.items():
            totals.setdefault(n, {})[arm] = {m: {k: sum(v[k] for v in cks.values()) for k in SHIELD_KEYS}
                                             for m, cks in modes.items()}
    return counts, totals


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
    train_dir = man["train_dir"]
    per = pd.read_csv(run_dir / "per_episode.csv")
    _complete(per, train_dir)
    gates = gate_by_size(per)
    cnt, tot = _shield(pd.read_csv(run_dir / "counters.csv"), train_dir)
    comps, sb = {}, {}
    for n in SIZES:
        p = per[per["N"] == n]
        comps[n] = {arm: {k: ra._diff(p, M3U, arm, m, modes, drop) for k, (m, modes, drop) in ru._SPECS.items()}
                    for arm in ARMS if arm != M3U}
        sb[n] = {arm: {k: seed_bootstrap(p, M3U, arm, ru._SPECS[k][0], ru._SPECS[k][1], ru._SPECS[k][2])
                       for k in ("ws_ood", "success_E_ood", "window_success_E_ood")} for arm in comps[n]}
    stats = {}
    for key, n, arm in (("s1", 16, M2), ("s2", 24, M2), ("s3", 16, PACED), ("s4", 24, PACED)):
        stats[f"{key}_ws"], stats[f"{key}_e"] = comps[n][arm]["ws_nominal"], comps[n][arm]["success_E_nominal"]
    gate_ok = {n: bool(gates[n]["ok"]) for n in SIZES}
    hyp = evaluate(stats, gate_ok)
    report = {"label": LABEL, "A_ids": A_IDS, "hypotheses": hyp, "safety_gate": {str(n): g for n, g in gates.items()},
              "consequences": consequences(hyp, gate_ok),
              "difference": "arm 3 (M2+M3'-U) minus arm, paired by seed, mean over the checkpoints per episode, 95% "
                            "percentile bootstrap, 10 000 resamples, RNG seed 0, tolerance 1e-9 (A-71)",
              "n_differences": sum(len(a) for n in comps.values() for a in n.values()),
              "differences": {str(n): c for n, c in comps.items()},
              "seed_bootstrap": {str(n): s for n, s in sb.items()}, "per_checkpoint": _per_checkpoint(per),
              "shield_counts": cnt, "shield_totals": tot, "means": _means(per), "pooling_note": ru.POOLING_NOTE,
              "scaling_note": SCALING_NOTE, "limitation": LIMITATION, "run_git_commit": man.get("git_commit"),
              "V": man.get("V"), "train_dir": train_dir,
              "run_manifest_sha256": ru._sha(run_dir / "manifest.json"),
              "run_per_episode_sha256": ru._sha(run_dir / "per_episode.csv")}
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    return report


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    ap = argparse.ArgumentParser(description="S-G5: M3'-U at N = 16 and 24 (spec 20.12)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("equality", help="M2 and DecOppPaced against the stored F1 rows (seeds 2000-2099); prints the max difference")
    e.add_argument("--n", type=int, nargs="+", choices=(CONTROL_N, *SIZES), default=[CONTROL_N, *SIZES])
    d = sub.add_parser("dryrun", help="seeds 9300-9319 through the code path of the final run; no success value printed")
    d.add_argument("--out", required=True)
    d.add_argument("--train-dir", required=True, help="results/r1s_train_<date> (holds n16/ and n24/)")
    d.add_argument("--workers", type=int, default=WORKERS)
    f = sub.add_parser("freeze", help="write the frozen record (no tag is created)")
    f.add_argument("--out", required=True)
    f.add_argument("--dryrun", required=True)
    f.add_argument("--train-dir", required=True)
    f.add_argument("--cool-log", required=True, help="log of the dry run written by run_cool.sh")
    r = sub.add_parser("run", help="the one run on 9200-9299, both sizes")
    r.add_argument("--out", required=True)
    r.add_argument("--final-test", action="store_true")
    r.add_argument("--frozen", default=None)
    a_ = sub.add_parser("analyse")
    a_.add_argument("--run", required=True)
    a_.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "equality":
            res = equality(a.n)
            print(f"max difference {max(res['max_diff'].values()):.3e}")
        elif a.cmd == "dryrun":
            print(json.dumps(dryrun(a.out, a.train_dir, DRY_SEEDS, a.workers)))
        elif a.cmd == "freeze":
            rec = build_record(a.out, a.dryrun, a.train_dir, cool_log=a.cool_log)
            print(f"wrote {a.out} (commit {rec['git_commit']}, V {rec['V']}, workers {rec['workers']}, "
                  f"sha256 {ru._sha(a.out)})")
        elif a.cmd == "run":
            res = run(a.out, TEST_SEEDS, a.final_test, a.frozen)
            print(json.dumps(res))
            return 0 if res["completed"] else 1
        else:
            rep = analyse_run(a.run, a.out)
            h = rep["hypotheses"]
            print(json.dumps({k: {"passes": h[k]["passes"], "claimed": h[k]["claimed"]} for k in h["order"]}))
            print("safety gate ok: " + ", ".join(f"N={n} {g['ok']}" for n, g in rep["safety_gate"].items()))
            print("\n".join(rep["consequences"]))
    except Exception:  # noqa: BLE001
        print(traceback.format_exc(), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
