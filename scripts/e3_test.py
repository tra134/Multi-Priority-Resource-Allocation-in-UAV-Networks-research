"""E3: the single evaluation on the fresh test seeds 7000-7099 (docs/lin2025_spec.md 18.9).

--final-test: seeds 7000-7099; refuses unless the tracked tree is clean and HEAD carries the tag e3-frozen.
--smoke     : calibration seeds 1000.. (--n-seeds), MockLLMClient for the LLM variants; for tests only.
Inputs come only from --frozen (frozen.json: checkpoints, thresholds, selected configurations). Modes: nominal and the
OOD scenarios O1-O3. Methods: UB-H-prio, centralised heuristics, decentralised heuristics, variants 1-6 (3 checkpoints
each), and S5 (variant 6 with a local fault-injected mock LLM, nominal only). Writes a NEW folder --out:
per_episode.csv, summary.csv, hypotheses.json, llm_calls.csv, manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CONFIG = ROOT / "configs" / "lin2025_v3_3.yaml"
MODES = ("nominal", "emergency_surge", "cpu_drop", "load_concentration")
TEST = (7000, 7099)
CAL = (1000, 1099)
VARIANTS = ("v1_mappo", "v2_fast", "v3_pd", "v4_llm_periodic", "v5_rule", "v6_llm")
LLM_VARIANTS = ("v4_llm_periodic", "v6_llm")
PACING = {"min_interval_s": 0.5, "retry_429_s": (1.0, 2.0)}  # spec 18.9
S5 = {"timeout_rate": 0.25, "invalid_rate": 0.25, "latency_s": 0.5}  # spec 18.9


def _env(mode):
    from uavmec.config import load_config
    from uavmec.env.lin_env import LinMECEnv

    return LinMECEnv(load_config(CONFIG, ood_scenario=None if mode == "nominal" else mode), sic=True, mode="POS")


def _heuristics(fr):
    from uavmec.baselines import policies as P

    h, c = fr["selected"]["heuristic"], fr["central"]
    return {
        f"Central OppPacedPrio(m={c['m']:g},k={c['k']:g},s={c['s']:g},edf)": P.OpportunisticPacedPrio(
            c["m"], c["k"], c["s"], "edf"),
        "Central OppPaced(m=1.5,k=2) [WS-best ref]": P.OpportunisticPaced(1.5, 2.0),
        f"DecOppPacedPrio(m={h['m']:g},k={h['k']:g},s={h['s']:g})": P.DecOpportunisticPacedPrio(h["m"], h["k"], h["s"]),
        "DecOppPaced(m=2,k=2)": P.DecOpportunisticPaced(2.0, 2.0),
    }


def _episode_metrics(outs, win, w):
    from uavmec.eval.metrics import summarize_prio

    s = summarize_prio(outs, w)
    we = [] if win is None else [o for t in range(win["start"], win["start"] + win["length"]) for o in outs[t]
                                 if o.task_class == 0]
    return {"ws": s["weighted_success"], "success_E": s["success_E"], "success_I": s["success_I"],
            "success_N": s["success_N"], "miss_E": s["miss_E"], "n_E": s["n_E"],
            "window_success_E": sum(o.success for o in we) / len(we) if we else float("nan"), "window_n_E": len(we)}


def _heur_job(mode, name, seeds, fr):
    env = _env(mode)
    pol = _heuristics(fr)[name]
    rows = []
    for s in seeds:
        obs, info = env.reset(seed=s)
        win, rng, outs = info.get("ood"), np.random.default_rng(s), []
        while True:
            obs, _r, _t, tr, inf = env.step(pol.act(env, obs, rng))
            outs.append(inf["outcomes"])
            if tr:
                break
        rows.append({"mode": mode, "method": name, "run": "", "seed": s, "violations": 0,
                     **_episode_metrics(outs, win, env.cfg.class_weights)})
    return rows, []


def _ub_job(mode, seeds):
    from uavmec.baselines.policies import LocalComputing
    from uavmec.eval.upper_bound import ubh_prio_episode_flag

    env = _env(mode)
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
        rows.append({"mode": mode, "method": "UB-H-prio", "run": "", "seed": s,
                     "ws": ub / float(sum(w[x[3]].sum() for x in slots)), "ub_optimal": bool(opt)})
    return rows, []


def _learner(run, env):
    import torch

    from uavmec.agents.factory import make_learner

    man = json.loads((Path(run) / "manifest.json").read_text())
    ca = man["cli_args"]
    lrn = make_learner(ca["algo"], env, man["train_config"], ca["mode"] == "FOS", int(ca["seed"]))
    lrn.load_state_dict(torch.load(Path(run) / "final.pt", weights_only=False)["learner"])
    return lrn


def _loop(variant, run, fr, client=None):
    from uavmec.control.arbiter import (
        FaultInjector,
        LLMArbiter,
        MockLLMClient,
        PDArbiter,
        RuleArbiter,
        Trigger,
    )
    from uavmec.control.llm_client import RealLLMArbiter
    from uavmec.control.two_timescale import SlowLoop

    sel = fr["selected"]
    rs = sel["rule"]
    rule = RuleArbiter(rs["a_I"], rs["a_N"], int(rs["r"]), class_first=False)
    thr = fr["thresholds"].get(run, {})
    if variant in ("v1_mappo", "v2_fast"):
        return SlowLoop("none")
    if variant == "v3_pd":
        return SlowLoop("pd", arbiter=PDArbiter(sel["pd"]["eta_E"], 0.50, sel["pd"]["lam0"], class_first=False),
                        fallback=rule)
    if variant == "v5_rule":
        return SlowLoop("rule", arbiter=rule, trigger=Trigger(thr["tau_u"], thr["tau_m"]), fallback=rule)
    llm = sel["llm"]
    if variant == "v6_s5":
        inj = FaultInjector(MockLLMClient(S5["latency_s"]), timeout_rate=S5["timeout_rate"],
                            invalid_rate=S5["invalid_rate"], seed=0)
        return SlowLoop("llm", arbiter=LLMArbiter(inj, rule), trigger=Trigger(thr["tau_u"], thr["tau_m"]),
                        fallback=rule)
    if isinstance(client, MockLLMClient):
        arb = LLMArbiter(client, rule)
    else:
        ttl = fr["n_slots"] if variant == "v4_llm_periodic" else llm["ttl"]
        arb = RealLLMArbiter(client, rule, llm["prompt"], ttl, llm["reference"])
    if variant == "v4_llm_periodic":
        return SlowLoop("llm_periodic", arbiter=arb, fallback=rule)
    return SlowLoop("llm", arbiter=arb, trigger=Trigger(thr["tau_u"], thr["tau_m"]), fallback=rule)


def _learned_job(mode, variant, run, seeds, fr, client=None):
    from uavmec.control.two_timescale import run_episodes

    env = _env(mode)
    lrn = _learner(run, env)
    rows, slots = run_episodes(env, lrn, seeds, _loop(variant, run, fr, client))
    for r in rows:
        r.update(mode=mode, method=variant, run=run)
    return rows, slots


def _job(job):
    kind = job[0]
    if kind == "ub":
        return _ub_job(*job[1:])
    if kind == "heur":
        return _heur_job(*job[1:])
    return _learned_job(*job[1:])


def _init_worker():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import torch

    torch.set_num_threads(1)


def _git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _ci(x):
    from uavmec.eval.metrics import bootstrap_ci

    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if not len(x):
        return [float("nan")] * 3
    lo, hi = bootstrap_ci(x, n_boot=10_000, seed=0)
    return [float(x.mean()), float(lo), float(hi)]


def analyse(per, calls):
    """Summary per (mode, method) and the hypotheses of spec 18.9."""
    import pandas as pd

    learned = per[per.run != ""]
    ep = pd.concat([per[per.run == ""], learned.groupby(["mode", "method", "seed"], as_index=False).mean(
        numeric_only=True)], ignore_index=True)  # learned: per-episode mean over the 3 checkpoints
    rows = []
    for (mode, method), d in ep.groupby(["mode", "method"]):
        r = {"mode": mode, "method": method, "n_episodes": len(d)}
        for k in ("ws", "success_E", "success_I", "success_N", "window_success_E"):
            if k in d:
                r[k], r[f"{k}_lo"], r[f"{k}_hi"] = _ci(d[k])
        raw = per[(per["mode"] == mode) & (per.method == method)]
        for k in ("violations", "n_triggers", "n_calls", "n_fallbacks"):
            if k in raw:
                r[k] = float(raw[k].sum())
        if "n_triggers" in raw:
            r["triggers_per_cycle"] = float(raw.n_triggers.mean())
            r["directive_slot_frac"] = float(raw.n_directive_slots.mean() / 10)
        rows.append(r)
    summ = pd.DataFrame(rows)
    if len(calls):
        for (mode, method), c in calls.groupby(["mode", "method"]):
            m = (summ["mode"] == mode) & (summ.method == method)
            ok = c[c.error.isna()] if "error" in c else c
            summ.loc[m, "llm_latency_median_s"] = float(c.latency_s.median())
            summ.loc[m, "llm_latency_p90_s"] = float(c.latency_s.quantile(0.9))
            summ.loc[m, "llm_errors"] = float(c.error.notna().sum()) if "error" in c else 0.0
            summ.loc[m, "llm_tokens"] = float(ok.total_tokens.fillna(0).sum()) if "total_tokens" in ok else 0.0

    def paired(a, b, key, modes):
        x = ep[(ep.method == a) & ep["mode"].isin(modes)].set_index(["mode", "seed"])[key]
        y = ep[(ep.method == b) & ep["mode"].isin(modes)].set_index(["mode", "seed"])[key]
        d = (x - y.loc[x.index]).dropna()
        return _ci(d.values) + [len(d)]

    ood = list(MODES[1:])
    h = {}
    if {"v5_rule", "v2_fast", "v6_llm"} <= set(ep.method):
        e1, w1 = paired("v5_rule", "v2_fast", "window_success_E", ood), paired("v5_rule", "v2_fast", "ws", ood)
        e2, w2n = paired("v6_llm", "v5_rule", "window_success_E", ood), paired("v6_llm", "v5_rule", "ws", ["nominal"])
        w2o = paired("v6_llm", "v2_fast", "ws", ood)
        h["H-E1"] = {"window_E_diff": e1, "ws_diff_ood": w1,
                     "met": bool(e1[0] >= 0.03 and e1[1] > 0 and w1[0] >= 0)}
        h["H-E2"] = {"window_E_diff": e2, "ws_diff_nominal_vs_v5": w2n, "ws_diff_ood_vs_v2": w2o,
                     "met": bool(e2[0] >= 0.02 and e2[1] > 0 and w2n[0] >= -0.01 and w2o[0] >= 0)}
        h["format"] = "[mean, ci_lo, ci_hi, n_pairs]"
    h["G-E4_violations"] = float(per.violations.fillna(0).sum()) if "violations" in per else 0.0
    h["G-E4_met"] = h["G-E4_violations"] == 0
    ub = per[per.method == "UB-H-prio"].set_index(["mode", "seed"]).ws
    others = per[per.method != "UB-H-prio"]
    over = others.ws.values - ub.loc[list(zip(others["mode"], others.seed, strict=True))].values
    h["any_method_above_ub"] = bool((over > 1e-9).any())
    return summ, h


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--out", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--final-test", action="store_true")
    g.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-seeds", type=int, default=100)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--modes", nargs="*", default=list(MODES), choices=list(MODES))
    ap.add_argument("--env-file", default=str(ROOT / ".env"))
    a = ap.parse_args(argv)
    if a.final_test:
        if a.n_seeds != 100 or a.modes != list(MODES):
            print("refusing: the final test runs all 100 seeds and all modes", file=sys.stderr)
            return 2
        if _git("status", "--porcelain", "--untracked-files=no") or _git("rev-parse", "HEAD") != _git(
                "rev-list", "-n", "1", "e3-frozen"):
            print("refusing: tracked tree must be clean and HEAD must be the commit tagged e3-frozen", file=sys.stderr)
            return 2
        seeds = list(range(TEST[0], TEST[1] + 1))
    else:
        if not 1 <= a.n_seeds <= 100:
            return 2
        seeds = list(range(CAL[0], CAL[0] + a.n_seeds))
    out = Path(a.out)
    if out.exists():
        print(f"refusing: {out} exists", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    import pandas as pd

    fr = json.loads(Path(a.frozen).read_text())
    man = {"final_test": a.final_test, "seeds": [seeds[0], seeds[-1]], "modes": a.modes,
           "frozen": str(a.frozen), "frozen_sha256": _sha(a.frozen), "git_commit": _git("rev-parse", "HEAD"),
           "git_dirty_tracked": bool(_git("status", "--porcelain", "--untracked-files=no")),
           "config_sha256": _sha(CONFIG), "script_sha256": _sha(Path(__file__)),
           "started": datetime.now(timezone.utc).isoformat(), "workers": a.workers, "pacing": PACING, "s5": S5}
    runs_f, runs_m = fr["runs"]["fast_loop"], fr["runs"]["mappo"]
    jobs = [("ub", m, seeds) for m in a.modes]
    jobs += [("heur", m, n, seeds, fr) for m in a.modes for n in _heuristics(fr)]
    for m in a.modes:
        jobs += [("learned", m, "v1_mappo", r, seeds, fr) for r in runs_m]
        jobs += [("learned", m, v, r, seeds, fr) for v in ("v2_fast", "v3_pd", "v5_rule") for r in runs_f]
    if "nominal" in a.modes:
        jobs += [("learned", "nominal", "v6_s5", r, seeds, fr) for r in runs_f]
    if a.workers > 1:
        with mp.get_context("spawn").Pool(a.workers, initializer=_init_worker) as pool:
            res = pool.map(_job, jobs, chunksize=1)
    else:
        res = [_job(j) for j in jobs]
    rows = [x for r, _ in res for x in r]
    # LLM variants: sequential, one paced client (spec 18.9)
    if a.smoke:
        from uavmec.control.arbiter import MockLLMClient

        client = MockLLMClient(0.5)
        man["llm_client"] = "mock"
    else:
        from uavmec.control.llm_client import OpenAICompatClient

        client = OpenAICompatClient.from_env(a.env_file, cache_dir=out / "llm_cache", **PACING)
        man["llm_client"] = "real"
    calls = []
    for m in a.modes:
        for v in LLM_VARIANTS:
            for r in runs_f:
                n0 = len(getattr(client, "log", []))
                rr, _ = _learned_job(m, v, r, seeds, fr, client)
                rows += rr
                calls += [{"mode": m, "method": v, "run": r, **c} for c in getattr(client, "log", [])[n0:]]
    per = pd.DataFrame(rows)
    calls = pd.DataFrame(calls)
    per.to_csv(out / "per_episode.csv", index=False)
    calls.to_csv(out / "llm_calls.csv", index=False)
    summ, hyp = analyse(per, calls)
    summ.to_csv(out / "summary.csv", index=False)
    if len(calls) and "served_model" in calls:
        man["served_models"] = sorted(set(calls.served_model.dropna()))
    (out / "hypotheses.json").write_text(json.dumps(hyp, indent=2))
    man["finished"] = datetime.now(timezone.utc).isoformat()
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps(hyp, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
