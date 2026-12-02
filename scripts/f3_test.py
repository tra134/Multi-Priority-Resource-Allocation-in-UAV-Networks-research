"""F3 final test runner (spec 19.7c (h), 19.7d): preflight, arms, and phase 1 (no A2, no real LLM)."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


class PreflightError(Exception):
    """Raised on any preflight violation."""


ARMS = ("A0", "A1", "A2", "S5")  # 19.7c (h)
TEST_SEEDS = list(range(8000, 8100))  # 19.7c (h)


def check_test_seeds(seeds) -> None:
    """Raise ValueError unless seeds == TEST_SEEDS (8000-8099). main() MUST call this before any run;
    it is deliberately not called in run_reference/build_run, which are also used on validation seeds. # 19.7c (h)"""
    if list(seeds) != TEST_SEEDS:
        raise ValueError("seeds must equal list(range(8000, 8100))")


def preflight(out_dir, counter_path, thresholds_path, frozen_thresholds_sha256, seeds, final_test, arms) -> None:
    """Pure checks; creates nothing, reads no seed data, builds no client. # 19.7c (h)"""
    if not final_test:
        raise PreflightError("final test flag is required")
    if list(seeds) != TEST_SEEDS:
        raise PreflightError("seeds must equal list(range(8000, 8100))")
    arms = list(arms)
    if not arms:
        raise PreflightError("arms list is empty")
    bad = [a for a in arms if a not in ARMS]
    if bad:
        raise PreflightError(f"unknown arms: {bad}")
    if len(set(arms)) != len(arms):
        raise PreflightError("duplicate arms")
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise PreflightError(f"output directory already exists: {out_dir}")
    if "A2" in arms and Path(counter_path).exists():
        raise PreflightError(f"request counter already exists: {counter_path}")
    thr = Path(thresholds_path)
    if not thr.is_file():
        raise PreflightError(f"thresholds file missing: {thr}")
    if hashlib.sha256(thr.read_bytes()).hexdigest() != frozen_thresholds_sha256:
        raise PreflightError("thresholds sha256 does not match the frozen value")


# ------------------------------------------------------------------------------------------------ arms (19.7, 19.7b)
MODES = ("nominal", "O1", "O2", "O3")  # CLI keys
_OOD = {"nominal": None, "O1": "emergency_surge", "O2": "cpu_drop", "O3": "load_concentration"}
_LONG = {"nominal": "nominal", **{k: v for k, v in _OOD.items() if v}}
SEL = ROOT / "results" / "f3_reselect_2026-12-02"
_HEUR = {"DecOppPacedPrio": "DecOpportunisticPacedPrio", "DecOppPaced": "DecOpportunisticPaced"}
REFERENCES = ("DecOppPacedPrio", "DecOppPaced", "PD", "UB-H-prio")


def make_env(mode):
    """LinMECEnv of the config with the OOD scenario of `mode` (None for nominal), sic=True, mode POS."""
    import e2_tune as e2

    from uavmec.config import load_config
    from uavmec.env.lin_env import LinMECEnv

    if mode not in _OOD:
        raise ValueError(f"unknown mode {mode!r}")
    return LinMECEnv(load_config(e2.CONFIG, ood_scenario=_OOD[mode]), sic=True, mode="POS")


def guard_test_env(env, mode):
    """Refuse an env whose OOD scenario does not match `mode`."""
    if getattr(env.cfg, "ood_scenario", None) != _OOD[mode]:
        raise RuntimeError(f"env ood_scenario {getattr(env.cfg, 'ood_scenario', None)!r} does not match mode {mode!r}")
    return env


def build_run(arm, checkpoint_dir, mode, thresholds_path, rule_conf) -> dict:
    """Fresh env, learner and trigger for arm A0, A1 or S5 (never shared between calls). 19.7b, 19.7d
    S5 = A1's trigger + M4LLMArbiter(FaultInjector(MockLLMClient(0.5), 25% timeout, 25% invalid, seed 0), rule) (A-70),
    one new injector per call, fallback = the rule."""
    import f3_reselect as f3r
    from e3_test import S5 as S5_RATES

    from uavmec.control import m4
    from uavmec.control.arbiter import FaultInjector, MockLLMClient

    if arm not in ("A0", "A1", "S5"):
        raise ValueError(f"build_run builds A0, A1 and S5 only, got {arm!r}")
    env = guard_test_env(make_env(mode), mode)
    learner, _algo = f3r.e2._learner(str(f3r._abs(checkpoint_dir)), env)
    w = f3r.wire_rule(f3r.build_rule(rule_conf))
    arbiter, fallback = w["arbiter"], w["fallback"]
    if arm == "S5":  # a fresh injector per run, as e3_test._loop
        inj = FaultInjector(MockLLMClient(S5_RATES["latency_s"]), timeout_rate=S5_RATES["timeout_rate"],
                            invalid_rate=S5_RATES["invalid_rate"], seed=0)
        arbiter = f3r.wire_rule(f3r.build_rule(rule_conf), client=inj)["llm"]
        fallback = arbiter.rule
    if arm in ("A1", "S5"):
        trigger = m4.trigger_from_thresholds(thresholds_path, f3r.norm_run(checkpoint_dir))
    else:  # finite dummies: inf raises OverflowError in k_threshold_int; all components inert, never fires
        trigger = m4.HybridTrigger(float("nan"), 1e9, 1e9, inert={"u", "v", "k"})
    return {"env": env, "learner": learner, "trigger": trigger, "arbiter": arbiter, "fallback": fallback}


def _annotate(rows, arm, checkpoint, mode):
    for r in rows:
        r.update(arm=arm, method=arm, checkpoint=checkpoint, mode=_LONG[mode])
    return rows


def _heuristic_rows(name, mode, seeds):
    from e3_test import _episode_metrics

    from uavmec.baselines import policies

    sel = json.loads((SEL / "heuristic" / "selection_heuristic.json").read_text())["choice"]
    cls = getattr(policies, _HEUR[name])
    pol = cls(sel["m"], sel["k"], sel["s"]) if name == "DecOppPacedPrio" else cls(2.0, 2.0)  # (2, 2): E3 DecOppPaced
    env = guard_test_env(make_env(mode), mode)
    rows = []
    for s in seeds:
        obs, info = env.reset(seed=s)
        win, rng, outs = info.get("ood"), np.random.default_rng(s), []
        while True:
            obs, _r, _t, tr, inf = env.step(pol.act(env, obs, rng))
            outs.append(inf["outcomes"])
            if tr:
                break
        # heuristics have no shield: violations 0 (as e3_test._heur_job)
        rows.append({"seed": s, "violations": 0, "reserved_violations": 0,
                     **_episode_metrics(outs, win, env.cfg.class_weights)})
    return _annotate(rows, name, "none", mode)


def _ub_rows(mode, seeds):
    from uavmec.baselines.policies import LocalComputing
    from uavmec.eval.upper_bound import ubh_prio_episode_flag

    env = guard_test_env(make_env(mode), mode)
    w = np.asarray(env.cfg.class_weights, float)
    rows = []
    for s in seeds:
        obs, _ = env.reset(seed=s)
        slots = []
        while True:
            slots.append((env.task_sizes.copy(), env.task_deadlines.copy(), env.channel_gain.copy(),
                          env.task_classes.copy(), np.asarray(env.uav_compute_hz_now, float).copy()))
            obs, _r, _t, tr, _i = env.step(LocalComputing().act(env, obs, None))
            if tr:
                break
        ub, opt = ubh_prio_episode_flag(env.cfg, slots, budget_j=env.cfg.sensor_energy_budget_j)
        rows.append({"seed": s, "ws": ub / float(sum(w[x[3]].sum() for x in slots)), "ub_optimal": bool(opt)})
    return _annotate(rows, "UB-H-prio", "none", mode)


def _pd_rows(mode, seeds, checkpoint_dir):
    """ONE run per checkpoint: lambda_E carried over the ascending seeds (as e2_tune._job, kind pd)."""
    import f3_reselect as f3r

    from uavmec.control.arbiter import PDArbiter
    from uavmec.control.two_timescale import SlowLoop, run_episodes

    if checkpoint_dir is None:
        raise ValueError("PD needs checkpoint_dir")
    sel = json.loads((SEL / "pd" / "selection_pd.json").read_text())["choice"]
    env = guard_test_env(make_env(mode), mode)
    lrn, _algo = f3r.e2._learner(str(f3r._abs(checkpoint_dir)), env)
    loop = SlowLoop("pd", arbiter=PDArbiter(sel["eta_E"], f3r.e2.EPS_E, sel["lam0"], class_first=False))
    rows, _ = run_episodes(env, lrn, list(seeds), loop)
    for r in rows:  # run_episodes counts reserved violations inside `violations` only: not separately measured
        r.setdefault("reserved_violations", float("nan"))
    return _annotate(rows, "PD", f3r.norm_run(checkpoint_dir), mode)


def run_reference(policy_name, mode, seeds, checkpoint_dir=None) -> list:
    """Per-episode rows of a non-LLM reference policy (19.7b). Seeds are not restricted here (the caller checks)."""
    if policy_name in _HEUR:
        return _heuristic_rows(policy_name, mode, seeds)
    if policy_name == "UB-H-prio":
        return _ub_rows(mode, seeds)
    if policy_name == "PD":
        return _pd_rows(mode, seeds, checkpoint_dir)
    raise ValueError(f"unknown reference policy {policy_name!r}")


# ------------------------------------------------------------------------------------------------ phase 1 (19.7d)
THRESHOLDS_PATH = ROOT / "results" / "m4_thresholds_2026-12-02_frozen" / "thresholds.json"
FROZEN_THRESHOLDS_SHA256 = "1ad7b4e42408fd2242cf5da637c662fcd37631b84381a1a3e046b45e42032ac6"
PHASE1_COUNTS = {"A0": 12, "A1": 12, "S5": 3, "DecOppPacedPrio": 4, "DecOppPaced": 4, "PD": 12, "UB-H-prio": 4}
_LEARNED = ("A0", "A1", "S5", "PD")
_SLOT_ARMS = ("A1", "S5")  # slots.csv holds these only
_GE4_COLS = ("violations", "reserved_violations")


def guard_learner(learner):
    """Refuse a learner without `last_alphas`: the energy-violation count of run_m4_episodes would silently be 0."""
    if not hasattr(learner, "last_alphas"):
        raise RuntimeError("learner has no last_alphas: violations would not be counted")
    return learner


class ReservedKeyEnv:
    """Forwards everything to the env; step() raises if the info lacks 'reserved_violations' (else counted as 0)."""

    def __init__(self, env):
        self._env = env

    def __getattr__(self, name):
        return getattr(self._env, name)

    def step(self, *args, **kwargs):
        out = self._env.step(*args, **kwargs)
        if "reserved_violations" not in out[4]:
            raise RuntimeError("env info has no reserved_violations key")
        return out


def _checkpoints(thresholds_path=THRESHOLDS_PATH):
    from f3_reselect import norm_run

    return [norm_run(r) for r in json.loads(Path(thresholds_path).read_text())["manifest"]["runs"]]


def plan_phase1(thresholds_path=THRESHOLDS_PATH) -> list:
    """The 51 jobs (arm, mode, checkpoint) of phase 1 (19.7d): learned arms x 3 checkpoints, references per mode."""
    cks = _checkpoints(thresholds_path)
    jobs = []
    for arm in ("A0", "A1", "PD"):
        jobs += [(arm, m, c) for m in MODES for c in cks]
    jobs += [("S5", "nominal", c) for c in cks]
    for arm in ("DecOppPacedPrio", "DecOppPaced", "UB-H-prio"):
        jobs += [(arm, m, "none") for m in MODES]
    return jobs


def _default_job(job, seeds, thresholds_path=THRESHOLDS_PATH):
    """One real job -> (rows, slot records); module level so a spawned worker can run it."""
    from uavmec.control import m4

    arm, mode, ck = job
    if arm in ("A0", "A1", "S5"):
        conf = json.loads((SEL / "rule" / "selection_rule.json").read_text())["choice"]
        r = build_run(arm, ck, mode, thresholds_path, conf)
        env = ReservedKeyEnv(r["env"])
        return m4.run_m4_episodes(env, guard_learner(r["learner"]), list(seeds), r["trigger"],
                                  arbiter=r["arbiter"], fallback=r["fallback"])
    return run_reference(arm, mode, list(seeds), None if ck == "none" else ck), []


def _run_one(job, seeds, runner):
    """Returns (job, rows, slots, None) or (job, None, None, traceback text); never raises."""
    try:
        rows, slots = (runner or _default_job)(job, seeds)
        arm, mode, ck = job
        rows = [{**r, "arm": arm, "mode": _LONG[mode], "checkpoint": ck} for r in rows]
        slots = [{**s, "arm": arm, "mode": _LONG[mode], "checkpoint": ck} for s in slots]
        return job, rows, slots, None
    except Exception:  # noqa: BLE001 (a failing job is reported, not fatal to the pool)
        return job, None, None, traceback.format_exc()


def _subprocess_job(job, seeds):
    """Run one real job in a fresh interpreter (`--worker`): process parallelism that needs no pickled function."""
    with tempfile.TemporaryDirectory() as td:
        spec, res = Path(td) / "job.json", Path(td) / "result.json"
        spec.write_text(json.dumps({"job": list(job), "seeds": list(seeds)}))
        cp = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(spec), str(res)],
                            capture_output=True, text=True, check=False)
        if cp.returncode != 0 or not res.is_file():
            return tuple(job), None, None, f"worker failed (exit {cp.returncode}):\n{cp.stderr}"
        d = json.loads(res.read_text())
        return tuple(job), d["rows"], d["slots"], d["error"]


def _git(args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _check_ge4(df) -> str:
    sub = df[df["arm"].isin(_SLOT_ARMS)]
    for c in _GE4_COLS:
        if c not in sub or sub[c].isna().any():
            raise ValueError(f"G-E4 column {c} is missing or NaN in A1/S5 rows")
    return "unsafe" if bool((sub[list(_GE4_COLS)] > 0).any().any()) else "safe"


def run_phase1(out_dir, seeds, workers=1, jobs=None, git=None, check_seeds=True, thresholds_path=THRESHOLDS_PATH,
               frozen_thresholds_sha256=FROZEN_THRESHOLDS_SHA256, job_runner=None) -> dict:
    """Phase 1 of the test (19.7d (b)): A0, A1, S5 and the reference package; prints only the result JSON."""
    import pandas as pd

    out_dir, seeds, git = Path(out_dir), list(seeds), git or _git
    jobs = [tuple(j) for j in (plan_phase1(thresholds_path) if jobs is None else jobs)]
    if check_seeds:
        check_test_seeds(seeds)
    # the seed rule is applied above; preflight then only checks out dir, thresholds file and sha
    preflight(out_dir, out_dir / "request_counter.json", thresholds_path, frozen_thresholds_sha256, TEST_SEEDS, True,
              ["A0", "A1", "S5"])
    if git(["status", "--porcelain", "--untracked-files=no"]).strip():
        raise PreflightError("tracked files are modified")
    head = git(["rev-parse", "HEAD"]).strip()
    if head != git(["rev-parse", "f3-frozen^{commit}"]).strip():
        raise PreflightError("HEAD is not the f3-frozen commit")
    out_dir.mkdir(parents=True)
    started = datetime.now(UTC).isoformat()
    if workers > 1:  # across jobs only; ex.map keeps the job order
        with ThreadPoolExecutor(workers) as ex:
            fn = _subprocess_job if job_runner is None else (lambda j, s: _run_one(j, s, job_runner))
            results = list(ex.map(fn, jobs, [seeds] * len(jobs)))
    else:
        results = [_run_one(j, seeds, job_runner) for j in jobs]
    errors = [(j, tb) for j, _r, _s, tb in results if tb]
    cks = sorted({j[2] for j in jobs if j[0] in _LEARNED})
    manifest = {"git_commit": head, "seeds": seeds, "workers": workers, "jobs": [list(j) for j in jobs],
                "llm_client": {a: ("mock" if a == "S5" else "none") for a in sorted({j[0] for j in jobs})},
                "thresholds_sha256": _sha(thresholds_path),
                "checkpoints_sha256": {c: _sha(ROOT / c / "final.pt") for c in cks if (ROOT / c / "final.pt").is_file()},
                "selections_sha256": {n: _sha(SEL / n / f"selection_{n}.json") for n in ("rule", "heuristic", "pd")
                                      if (SEL / n / f"selection_{n}.json").is_file()},
                "started": started, "completed": not errors}
    if errors:
        (out_dir / "errors.txt").write_text("\n".join(f"{j}\n{tb}" for j, tb in errors))
        manifest["g_e4"] = "unknown"
        manifest["finished"] = datetime.now(UTC).isoformat()
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        res = {"completed": False, "g_e4": "unknown"}
        print(json.dumps(res))
        return res
    rows = [r for _j, rs, _s, _t in results for r in rs]
    slots = [s for _j, _r, ss, _t in results for s in ss if s["arm"] in _SLOT_ARMS]
    key = ["arm", "mode", "checkpoint", "seed"]
    df = pd.DataFrame(rows).sort_values(key, kind="stable").reset_index(drop=True)
    g_e4 = _check_ge4(df)
    sl = pd.DataFrame(slots, columns=None if slots else key)
    if slots:
        sl = sl.sort_values(key + ["t_abs"], kind="stable").reset_index(drop=True)
    df.to_csv(out_dir / "per_episode.csv", index=False)
    sl.to_csv(out_dir / "slots.csv", index=False)
    manifest["g_e4"] = g_e4
    manifest["finished"] = datetime.now(UTC).isoformat()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    res = {"completed": True, "g_e4": g_e4}
    print(json.dumps(res))
    return res


def main_phase1(**kw) -> int:
    """CLI wrapper: exit 0 iff completed; any exception gives one JSON line (no traceback on stdout), exit 1."""
    out = Path(kw["out_dir"]) if "out_dir" in kw else None
    existed = out is not None and out.exists()  # 19.7c (h): a folder that already existed is never modified
    try:
        res = run_phase1(**kw)
    except Exception:  # noqa: BLE001 (any failure gives the one-line unknown result)
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        if out is not None and not existed and out.is_dir():
            (out / "errors.txt").write_text(tb)
        print(json.dumps({"completed": False, "g_e4": "unknown"}))
        return 1
    return 0 if res["completed"] else 1


# ------------------------------------------------------------------------------------------------ phase 2 (A2)
A2_MODEL = "qwen/qwen3.8-27b"  # A-70


def make_a2_client(env_file, counter_path, transport=None):
    """The A2 client with exactly the 19.7c settings (A-64, A-65, A-67); sends no request. Refuses another model (A-70)."""
    from uavmec.control.llm_client import OpenAICompatClient

    c = OpenAICompatClient.from_env(env_file, timeout_s=2.5, retry_429_s=(), backoff_base_s=None, p_base_s=1.0,
                                    p_max_s=8.0, halve_after=5, call_cap=2500, counter_path=counter_path,
                                    cache_dir=None, transport=transport)
    if c.model != A2_MODEL:
        raise PreflightError(f"LLM model must be {A2_MODEL!r} (A-70), got {c.model!r}")
    return c


def build_a2_runs(client, call_index, *, checkpoints=None, thresholds_path=None, rule_conf=None, select=None) -> list:
    """The 12 A2 runs in the A-66 base order (mode outer, checkpoint inner); `select` picks indices (tests only)."""
    import f3_reselect as f3r

    from uavmec.control.a2_log import IndexedClient

    cks = _checkpoints(thresholds_path or THRESHOLDS_PATH) if checkpoints is None else list(checkpoints)
    thr = THRESHOLDS_PATH if thresholds_path is None else thresholds_path
    conf = rule_conf if rule_conf is not None else json.loads((SEL / "rule" / "selection_rule.json").read_text())["choice"]
    base = [(m, c) for m in MODES for c in cks]
    runs = []
    for i in (range(len(base)) if select is None else select):
        mode, ck = base[i]
        r = build_run("A1", ck, mode, thr, conf)  # env, learner and the A1 trigger of the checkpoint
        run_id = f"{mode}_{Path(f3r.norm_run(ck)).name}_{i}"
        ic = IndexedClient(client, call_index, run_id)
        w = f3r.wire_rule(f3r.build_rule(conf), client=ic)  # ONE rule object: prompt reference None, fallback = rule
        runs.append({"env": r["env"], "learner": r["learner"], "trigger": r["trigger"], "arbiter": w["llm"],
                     "fallback": w["fallback"], "run_id": run_id, "checkpoint": f3r.norm_run(ck), "mode": mode,
                     "client": ic})
    return runs


def _git_state():
    return {"dirty": bool(_git(["status", "--porcelain", "--untracked-files=no"]).strip()),
            "head": _git(["rev-parse", "HEAD"]).strip(), "frozen": _git(["rev-parse", "f3-frozen^{commit}"]).strip()}


def check_phase1_gate(phase1_dir, seeds, head) -> str:
    """19.7d: A2 opens only after phase 1 completed with G-E4 safe, at the same commit and seeds. Reads one file, creates
    nothing; returns the sha256 of the phase-1 manifest."""
    mp = Path(phase1_dir) / "manifest.json"
    if not mp.is_file():
        raise PreflightError(f"phase-1 manifest missing: {mp}")
    try:
        m = json.loads(mp.read_text())
    except ValueError as e:
        raise PreflightError(f"phase-1 manifest is not valid JSON: {mp}") from e
    if not isinstance(m, dict) or m.get("completed") is not True:
        raise PreflightError("phase 1 did not complete")
    if m.get("g_e4") != "safe":
        raise PreflightError(f"phase-1 G-E4 is not safe: {m.get('g_e4')!r}")
    if m.get("git_commit") != head:
        raise PreflightError("phase-1 git commit differs from the current HEAD")
    if m.get("seeds") != list(seeds):
        raise PreflightError("phase-1 seeds differ from the phase-2 seeds")
    return _sha(mp)


def run_phase2(out_dir, seeds, client, phase1_dir, runs=None, call_index=None, git=None) -> dict:
    """Phase 2 (arm A2), one non-repeatable pass (A-69): refusals first, then 12 interleaved runs (A-66). Does not
    check the seeds (main_phase2 does). manifest.json says completed False until the end; there is no resume."""
    import pandas as pd

    from uavmec.control import a2_interleave, a2_log

    out_dir, seeds = Path(out_dir), list(seeds)
    git = _git_state() if git is None else dict(git)
    if git["dirty"]:
        raise PreflightError("tracked files are modified")
    if git["head"] != git["frozen"]:
        raise PreflightError("HEAD is not the f3-frozen commit")
    if out_dir.exists():
        raise PreflightError(f"output directory already exists: {out_dir}")
    if client.counter_path is not None and Path(client.counter_path).exists():
        raise PreflightError(f"request counter already exists: {client.counter_path}")
    p1_sha = check_phase1_gate(phase1_dir, seeds, git["head"])
    out_dir.mkdir(parents=True)
    if runs is None:
        from uavmec.control.a2_log import CallIndex

        call_index = CallIndex()
        runs = build_a2_runs(client, call_index)
    runs = [{**r, "env": ReservedKeyEnv(r["env"]), "learner": guard_learner(r["learner"])} for r in runs]
    manifest = {"completed": False, "arm": "A2", "llm_client": "real", "seeds": seeds, "git": git,
                "phase1_dir": str(phase1_dir), "phase1_manifest_sha256": p1_sha, "run_order": [r["run_id"] for r in runs], "started": datetime.now(UTC).isoformat()}
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2))
    results = a2_interleave.run_interleaved(runs, seeds)
    rows, slots = [], []
    for r, (rs, ss) in zip(runs, results, strict=True):
        meta = {"arm": "A2", "run_id": r["run_id"], "checkpoint": r["checkpoint"], "mode": _LONG[r["mode"]]}
        rows += [{**meta, **x} for x in rs]
        slots += [{**meta, **x} for x in a2_log.annotate_slots(ss, r["client"], r["run_id"])]
    log = client.log
    n = client._n
    hist = {}
    for e in log:
        if e.get("http_status") is not None:
            hist[str(e["http_status"])] = hist.get(str(e["http_status"]), 0) + 1
    pd.DataFrame(rows).to_csv(out_dir / "per_episode.csv", index=False)
    sdf = pd.DataFrame(slots)
    sdf["global_call_index"] = sdf["global_call_index"].astype("Int64")  # empty (not NaN float) when no request was sent
    sdf.to_csv(out_dir / "slots.csv", index=False)
    pd.DataFrame(log).to_csv(out_dir / "llm_calls.csv", index=False)
    frac = a2_log.infra_fraction(log)
    manifest.update({
        "completed": True, "finished": datetime.now(UTC).isoformat(), "counter_final": client._read_count(),
        "calls_made": n["network_attempts"], "calls_refused": n["budget_refused"], "p_base_s": client.p_base,
        "p_max_s": client.p_max, "halve_after": client.halve_after, "call_cap": client.call_cap,
        "final_p_s": client._p, "doublings": n["doublings"], "halvings": n["halvings"], "http_status_hist": hist,
        "not_measured": bool(a2_log.not_measured(log)), "infra_fraction": frac, "model": client.model,
        "cache_dir": None if client.cache_dir is None else str(client.cache_dir), "max_tokens": client.max_tokens,
        "temperature": client.temperature, "timeout_s": client.timeout})
    mpath.write_text(json.dumps(manifest, indent=2))
    return manifest


def main_phase2(out_dir, env_file, counter_path, phase1_dir, final_test=True) -> int:
    """CLI wrapper of phase 2: seeds are fixed to 8000-8099 and checked; exit 0 iff completed. Never run in tests."""
    try:
        check_test_seeds(TEST_SEEDS)
        if not counter_path:
            raise PreflightError("--counter is required for phase 2")
        if not phase1_dir:
            raise PreflightError("--phase1-dir is required for phase 2")
        preflight(out_dir, counter_path, THRESHOLDS_PATH, FROZEN_THRESHOLDS_SHA256, TEST_SEEDS, final_test, ["A2"])
        client = make_a2_client(env_file, counter_path)
        man = run_phase2(out_dir, TEST_SEEDS, client, phase1_dir)
    except Exception:  # noqa: BLE001
        print(traceback.format_exc(), file=sys.stderr)
        print(json.dumps({"completed": False}))
        return 1
    print(json.dumps({"completed": man["completed"], "not_measured": man["not_measured"]}))
    return 0 if man["completed"] else 1


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "--worker":
    _spec = json.loads(Path(sys.argv[2]).read_text())
    _j, _rows, _slots, _err = _run_one(tuple(_spec["job"]), _spec["seeds"], None)
    Path(sys.argv[3]).write_text(json.dumps({"rows": _rows, "slots": _slots, "error": _err}))
    sys.exit(0)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="F3 final test (spec 19.7d): phase 1 (non-API arms) or phase 2 (A2)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--phase1", action="store_true")
    g.add_argument("--phase2", action="store_true")
    ap.add_argument("--final-test", action="store_true", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--env-file", default=str(ROOT / ".env"))
    ap.add_argument("--counter", default=None)
    ap.add_argument("--phase1-dir", default=None)
    a = ap.parse_args()
    if a.phase2:
        if not a.counter:
            ap.error("--phase2 needs --counter")
        if not a.phase1_dir:
            ap.error("--phase2 needs --phase1-dir")
        sys.exit(main_phase2(a.out, a.env_file, a.counter, a.phase1_dir, a.final_test))
    sys.exit(main_phase1(out_dir=a.out, seeds=TEST_SEEDS, workers=a.workers))
