"""E2 tuning on nominal validation (docs/lin2025_spec.md 18.8). Sub-commands, each writing a NEW folder --out:

baseline  - variants 1/2 (no slow loop) on validation: per_episode.csv, slots.csv (u_t, m_t), thresholds.json
            (per fast-loop run: 0.95 quantiles of u_t and m_t over all slots).
heuristic - DecOpportunisticPacedPrio(m = 2, k, s) grid (12) on validation.
pd        - PD arbiter grid (12) over the fast-loop runs (ascending seed order per run; lambda carried over).
rule      - triggered rule arbiter grid (12) over the fast-loop runs, thresholds from `baseline`.
llm-smoke - real LLM (from .env) or --mock, one forced call per slot (cap --max-calls) on calibration 1000-1004.
reselect  - spec 18.9 rule applied to stored grids (--grid-dirs) with WS_fast from --baseline (no new episodes).
llm       - LLM arbiter grid (P1-P3 x ttl hint 2, 3) over the fast-loop runs, triggered, real client (paced, 429
            retries) or --mock; fallback = the rule selected by `reselect` (--rule-selected).
Selection: 18.8 rule in `heuristic/pd/rule` grid.csv (kept for the record); spec 18.9 rule (highest Emergency success
with WS >= WS_fast - 1 pp, else highest WS; ties first listed) in `reselect` and `llm`. Seeds: validation 2000-2099
(llm-smoke: calibration 1000-1004 only). No OOD config, no 5000-7099 seed.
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
EPS_E = 0.50
VAL = (2000, 2099)
SMOKE = (1000, 1004)
HEUR_GRID = [{"m": 2.0, "k": k, "s": s} for k in (2.0, 3.0) for s in (1.0, 1.25, 1.5, 1.75, 2.0, 3.0)]
PD_GRID = [{"eta_E": e, "lam0": l0} for e in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0) for l0 in (0.0, 0.5)]
RULE_GRID = [{"a_I": ai, "a_N": an, "r": r} for ai in (2.5, 1.5) for an in (1.0, 0.5, 0.25) for r in (0, 1)]
LLM_GRID = [{"prompt": p, "ttl": t} for p in ("P1", "P2", "P3") for t in (2, 3)]
WS_MARGIN = 0.01  # spec 18.9
LLM_PACING = {"min_interval_s": 0.5, "retry_429_s": (1.0, 2.0)}  # spec 18.9


def select_e3(df, ws_ref: float) -> int:
    """Spec 18.9: highest success_E among rows with ws >= ws_ref - 1 pp; else highest ws; ties first listed."""
    ok = df[df.ws >= ws_ref - WS_MARGIN - 1e-12]
    return int(ok.success_E.idxmax()) if len(ok) else int(df.ws.idxmax())


def ws_fast(baseline_dir) -> float:
    import pandas as pd

    b = pd.read_csv(Path(baseline_dir) / "per_episode.csv")
    return float(b[b.algo == "fast_loop"].ws.mean())


def select(df, eps=EPS_E) -> int:
    """Index (position) of the selected configuration in df (columns ws, miss_E; rows in listed order)."""
    ok = df[df.miss_E <= eps]
    if len(ok):
        return int(ok.ws.idxmax())  # idxmax returns the first maximum = first listed
    best = df.miss_E.min()
    return int(df[df.miss_E == best].ws.idxmax())


def _env():
    from uavmec.config import load_config
    from uavmec.env.lin_env import LinMECEnv

    return LinMECEnv(load_config(CONFIG), sic=True, mode="POS")


def _learner(run: str, env):
    import torch

    from uavmec.agents.factory import make_learner

    man = json.loads((Path(run) / "manifest.json").read_text())
    ca = man["cli_args"]
    lrn = make_learner(ca["algo"], env, man["train_config"], ca["mode"] == "FOS", int(ca["seed"]))
    lrn.load_state_dict(torch.load(Path(run) / "final.pt", weights_only=False)["learner"])
    return lrn, ca["algo"]


def _job(job):
    """One (kind, config, run) evaluation over the seeds. Returns (rows, slots)."""
    kind, conf, run, seeds, extra = job
    from uavmec.control.arbiter import PDArbiter, RuleArbiter, Trigger
    from uavmec.control.two_timescale import SlowLoop, run_episodes

    env = _env()
    if kind == "heuristic":
        from uavmec.baselines.policies import DecOpportunisticPacedPrio
        from uavmec.eval.metrics import summarize_prio

        pol = DecOpportunisticPacedPrio(conf["m"], conf["k"], conf["s"])
        rows = []
        for s in seeds:
            obs, _ = env.reset(seed=s)
            rng, outs = np.random.default_rng(s), []
            while True:
                obs, _r, _t, tr, info = env.step(pol.act(env, obs, rng))
                outs.append(info["outcomes"])
                if tr:
                    break
            m = summarize_prio(outs, env.cfg.class_weights)
            rows.append({"seed": s, "ws": m["weighted_success"], "success_E": m["success_E"], "miss_E": m["miss_E"],
                         "success_I": m["success_I"], "success_N": m["success_N"]})
        return rows, []
    lrn, algo = _learner(run, env)
    if kind == "none":
        loop = SlowLoop("none")
    elif kind == "pd":
        loop = SlowLoop("pd", arbiter=PDArbiter(conf["eta_E"], EPS_E, conf["lam0"], class_first=False))
    elif kind == "rule":
        rule = RuleArbiter(conf["a_I"], conf["a_N"], conf["r"], class_first=False)
        loop = SlowLoop("rule", arbiter=rule, trigger=Trigger(extra["tau_u"], extra["tau_m"]), fallback=rule)
    else:
        raise ValueError(kind)
    rows, slots = run_episodes(env, lrn, seeds, loop)
    for r in rows:
        r.update(run=run, algo=algo)
    for s in slots:
        s.update(run=run)
    return rows, slots


def _init_worker():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import torch

    torch.set_num_threads(1)


def _map(jobs, workers):
    if workers > 1:
        with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
            return pool.map(_job, jobs, chunksize=1)
    return [_job(j) for j in jobs]


def _git() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
    return {"git_commit": run("rev-parse", "HEAD"),
            "git_dirty_tracked": bool(run("status", "--porcelain", "--untracked-files=no"))}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _grid(cmd, grid, runs, seeds, workers, extra_by_run):
    import pandas as pd

    jobs = [(cmd, conf, run, seeds, extra_by_run.get(run, {})) for conf in grid for run in (runs or [None])]
    res = _map(jobs, workers)
    per = []
    for (_, conf, run, _, _), (rows, _) in zip(jobs, res, strict=True):
        for r in rows:
            per.append({**{f"cfg_{k}": v for k, v in conf.items()}, "config": grid.index(conf), **r})
    per = pd.DataFrame(per)
    g = per.groupby("config").agg(ws=("ws", "mean"), miss_E=("miss_E", "mean"), success_E=("success_E", "mean"),
                                  success_I=("success_I", "mean"), success_N=("success_N", "mean")).reset_index()
    for k in grid[0]:
        g[k] = [grid[i][k] for i in g.config]
    if "violations" in per:
        g["violations"] = per.groupby("config").violations.sum().values
        g["triggers_per_cycle"] = per.groupby("config").n_triggers.mean().values
        g["directive_slot_frac"] = per.groupby("config").n_directive_slots.mean().values / 10
    i = select(g)
    return per, g, {"config": int(g.config[i]), **grid[int(g.config[i])], "ws": float(g.ws[i]),
                    "miss_E": float(g.miss_E[i]), "eps_E": EPS_E,
                    "rule": "highest WS with miss_E <= eps_E; else lowest miss_E (ties higher WS); then first listed"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["baseline", "heuristic", "pd", "rule", "llm-smoke", "reselect", "llm"])
    ap.add_argument("--baseline", default=None, help="reselect/llm: folder of the baseline step (WS_fast)")
    ap.add_argument("--grid-dirs", nargs="*", default=[], help="reselect: heuristic/pd/rule grid folders")
    ap.add_argument("--rule-selected", default=None, help="llm: selected_rule.json of the reselect step")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--thresholds", default=None, help="rule: thresholds.json of the baseline step")
    ap.add_argument("--seeds-start", type=int, default=None)
    ap.add_argument("--n-seeds", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-calls", type=int, default=50)
    ap.add_argument("--mock", action="store_true", help="llm-smoke: MockLLMClient instead of the real API")
    ap.add_argument("--env-file", default=str(ROOT / ".env"))
    a = ap.parse_args(argv)
    lo, hi = SMOKE if a.cmd == "llm-smoke" else VAL
    start = a.seeds_start if a.seeds_start is not None else lo
    n = a.n_seeds if a.n_seeds is not None else hi - lo + 1
    seeds = list(range(start, start + n))
    if n < 1 or seeds[0] < lo or seeds[-1] > hi:
        print(f"refusing: {a.cmd} uses seeds {lo}-{hi} only (spec 18.8)", file=sys.stderr)
        return 2
    out = Path(a.out)
    if out.exists():
        print(f"refusing: {out} exists", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    import pandas as pd

    t0 = datetime.now(timezone.utc).isoformat()
    man = {"cmd": a.cmd, "seeds": [seeds[0], seeds[-1]], "runs": a.runs,
           "runs_final_sha256": {r: _sha(Path(r) / "final.pt") for r in a.runs},
           "config": str(CONFIG.relative_to(ROOT)), "config_sha256": _sha(CONFIG), **_git(),
           "script_sha256": _sha(Path(__file__)), "started": t0, "llm_client": "none", "workers": a.workers}
    if a.cmd == "baseline":
        res = _map([("none", {}, r, seeds, {}) for r in a.runs], a.workers)
        per = pd.DataFrame([x for rows, _ in res for x in rows])
        slots = pd.DataFrame([x for _, s in res for x in s])
        per.to_csv(out / "per_episode.csv", index=False)
        slots.to_csv(out / "slots.csv", index=False)
        thr = {}
        for r in a.runs:
            s = slots[slots.run == r]
            if s.u.notna().any():
                thr[r] = {"tau_u": float(np.quantile(s.u, 0.95)), "tau_m": float(np.quantile(s.m, 0.95)),
                          "q": 0.95, "n_slots": len(s)}
        (out / "thresholds.json").write_text(json.dumps(thr, indent=2))
        result = {"thresholds": thr, "ws_by_run": per.groupby("run").ws.mean().to_dict()}
    elif a.cmd in ("heuristic", "pd", "rule"):
        grid = {"heuristic": HEUR_GRID, "pd": PD_GRID, "rule": RULE_GRID}[a.cmd]
        extra = {}
        if a.cmd == "rule":
            extra = json.loads(Path(a.thresholds).read_text())
            man["thresholds_sha256"] = _sha(Path(a.thresholds))
        per, g, result = _grid(a.cmd, grid, [] if a.cmd == "heuristic" else a.runs, seeds, a.workers, extra)
        per.to_csv(out / "per_episode.csv", index=False)
        g.to_csv(out / "grid.csv", index=False)
        (out / "selected.json").write_text(json.dumps(result, indent=2, default=float))
    elif a.cmd == "reselect":
        ref = ws_fast(a.baseline)
        man["baseline_per_episode_sha256"] = _sha(Path(a.baseline) / "per_episode.csv")
        result = {"ws_fast": ref, "threshold": ref - WS_MARGIN}
        for d in a.grid_dirs:
            g = pd.read_csv(Path(d) / "grid.csv")
            kind = json.loads((Path(d) / "manifest.json").read_text())["cmd"]
            i = select_e3(g, ref)
            keys = list({"heuristic": HEUR_GRID, "pd": PD_GRID, "rule": RULE_GRID}[kind][0])
            sel = {"config": int(g.config[i]), **{k: float(g[k][i]) for k in keys}, "ws": float(g.ws[i]),
                   "success_E": float(g.success_E[i]), "qualified": bool(g.ws[i] >= ref - WS_MARGIN - 1e-12),
                   "source_grid_sha256": _sha(Path(d) / "grid.csv"), "rule": "spec 18.9"}
            (out / f"selected_{kind}.json").write_text(json.dumps(sel, indent=2))
            result[kind] = sel
    elif a.cmd == "llm":
        from uavmec.control.arbiter import LLMArbiter, MockLLMClient, RuleArbiter, Trigger
        from uavmec.control.two_timescale import SlowLoop, run_episodes

        ref = ws_fast(a.baseline)
        rs = json.loads(Path(a.rule_selected).read_text())
        thr = json.loads(Path(a.thresholds).read_text())
        man.update(baseline_per_episode_sha256=_sha(Path(a.baseline) / "per_episode.csv"),
                   rule_selected_sha256=_sha(Path(a.rule_selected)), thresholds_sha256=_sha(Path(a.thresholds)),
                   pacing=LLM_PACING)
        rule = RuleArbiter(rs["a_I"], rs["a_N"], int(rs["r"]), class_first=False)
        reference = {"a_E": 2.5, "a_I": rs["a_I"], "a_N": rs["a_N"], "reserved": int(rs["r"])}
        if a.mock:
            client = MockLLMClient(0.5)
            man["llm_client"] = "mock"
        else:
            from uavmec.control.llm_client import OpenAICompatClient

            client = OpenAICompatClient.from_env(a.env_file, cache_dir=out / "llm_cache", **LLM_PACING)
            man["llm_client"] = "real"
        from uavmec.control.llm_client import RealLLMArbiter

        rows, calls = [], []
        for ci, conf in enumerate(LLM_GRID):
            for run in a.runs:
                env = _env()
                lrn, _ = _learner(run, env)
                arb = RealLLMArbiter(client, rule, conf["prompt"], conf["ttl"], reference) if not a.mock else \
                    LLMArbiter(client, rule)
                n0 = len(getattr(client, "log", []))
                r, _ = run_episodes(env, lrn, seeds, SlowLoop("llm", arbiter=arb, fallback=rule,
                                                              trigger=Trigger(thr[run]["tau_u"], thr[run]["tau_m"])))
                for x in r:
                    rows.append({"config": ci, **conf, "run": run, **x})
                for c in getattr(client, "log", [])[n0:]:
                    calls.append({"config": ci, "run": run, **c})
        per = pd.DataFrame(rows)
        per.to_csv(out / "per_episode.csv", index=False)
        pd.DataFrame(calls).to_csv(out / "calls.csv", index=False)
        g = per.groupby("config").agg(ws=("ws", "mean"), success_E=("success_E", "mean"), miss_E=("miss_E", "mean"),
                                      success_I=("success_I", "mean"), success_N=("success_N", "mean"),
                                      violations=("violations", "sum"), calls=("n_calls", "sum"),
                                      fallbacks=("n_fallbacks", "sum")).reset_index()
        g["prompt"] = [LLM_GRID[i]["prompt"] for i in g.config]
        g["ttl"] = [LLM_GRID[i]["ttl"] for i in g.config]
        g.to_csv(out / "grid.csv", index=False)
        i = select_e3(g, ref)
        result = {"config": int(g.config[i]), **LLM_GRID[int(g.config[i])], "ws": float(g.ws[i]),
                  "success_E": float(g.success_E[i]), "qualified": bool(g.ws[i] >= ref - WS_MARGIN - 1e-12),
                  "ws_fast": ref, "reference": reference, "rule": "spec 18.9",
                  "n_calls": int(g.calls.sum()), "n_fallbacks": int(g.fallbacks.sum())}
        (out / "selected.json").write_text(json.dumps(result, indent=2))
    else:  # llm-smoke
        from uavmec.control.arbiter import LLMArbiter, MockLLMClient, RuleArbiter
        from uavmec.control.two_timescale import SlowLoop, run_episodes

        rule = RuleArbiter(1.5, 0.5, 1, class_first=False)
        if a.mock:
            client, arb = MockLLMClient(0.5), None
            arb = LLMArbiter(client, rule)
            man["llm_client"] = "mock"
        else:
            from uavmec.control.llm_client import OpenAICompatClient, RealLLMArbiter

            client = OpenAICompatClient.from_env(a.env_file, cache_dir=out / "llm_cache")
            arb = RealLLMArbiter(client, rule, variant="P2", ttl_hint=3)
            man["llm_client"] = "real"
        env = _env()
        lrn, _ = _learner(a.runs[0], env)
        rows, slots = run_episodes(env, lrn, seeds, SlowLoop("llm_forced", arbiter=arb, fallback=rule,
                                                             max_calls=a.max_calls))
        pd.DataFrame(rows).to_csv(out / "per_episode.csv", index=False)
        pd.DataFrame(slots).to_csv(out / "slots.csv", index=False)
        log = pd.DataFrame(getattr(client, "log", []))
        log.to_csv(out / "calls.csv", index=False)
        src = pd.DataFrame(slots).source.value_counts().to_dict()
        result = {"n_calls": int(sum(r["n_calls"] for r in rows)),
                  "n_fallbacks": int(sum(r["n_fallbacks"] for r in rows)), "directive_sources": src,
                  "violations": int(sum(r["violations"] for r in rows))}
        if len(log):
            ok = log[log.error.isna()] if "error" in log else log
            result.update(errors=log.error.value_counts().to_dict() if "error" in log else {},
                          served_models=sorted(set(ok.served_model.dropna())) if "served_model" in ok else [],
                          latency_s={"median": float(log.latency_s.median()), "p90": float(log.latency_s.quantile(0.9)),
                                     "max": float(log.latency_s.max())},
                          tokens_per_call={k: float(ok[k].mean()) for k in ("prompt_tokens", "completion_tokens",
                                                                             "total_tokens") if k in ok})
        (out / "smoke.json").write_text(json.dumps(result, indent=2, default=str))
    man["finished"] = datetime.now(timezone.utc).isoformat()
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
