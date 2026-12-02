"""F3 final test runner: preflight checks only (spec 19.7c (h)). No runner yet."""

import hashlib
import json
import sys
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
    """Fresh env, learner and trigger for arm A0 or A1 (never shared between calls). 19.7b"""
    import f3_reselect as f3r

    from uavmec.control import m4

    if arm not in ("A0", "A1"):
        raise ValueError(f"build_run builds A0 and A1 only, got {arm!r}")
    env = guard_test_env(make_env(mode), mode)
    learner, _algo = f3r.e2._learner(str(f3r._abs(checkpoint_dir)), env)
    w = f3r.wire_rule(f3r.build_rule(rule_conf))
    if arm == "A1":
        trigger = m4.trigger_from_thresholds(thresholds_path, f3r.norm_run(checkpoint_dir))
    else:  # finite dummies: inf raises OverflowError in k_threshold_int; all components inert, never fires
        trigger = m4.HybridTrigger(float("nan"), 1e9, 1e9, inert={"u", "v", "k"})
    return {"env": env, "learner": learner, "trigger": trigger, "arbiter": w["arbiter"], "fallback": w["fallback"]}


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
