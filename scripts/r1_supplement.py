"""Supplementary measurements S-R1 to S-R3 of direction (g) on validation seeds 2000-2099 (spec 20.9, A-87, A-88).

  compare  S-R1: DecOppPaced vs M2+M3' (and M2), paired by seed.
  trigger  S-R2: precision and recall of the frozen hybrid trigger (arm M2+M3'+M4'-Rule) against the OOD windows.
  latency  S-R3: wall time of the fast loop (actor + M2 + shield) without env.step.

Descriptive, nothing is tuned. Any seed outside 2000-2099 is refused. No LLM. Never overwrites an output folder.

  python scripts/r1_supplement.py compare --out results/r1_supp_compare_<date>
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import r1_analyse as ra
import r1_test as rt

from uavmec.agents.residual_m2 import DirectiveV2

VAL = (2000, 2099)
SEEDS = list(range(VAL[0], VAL[1] + 1))
MODES = ("nominal", "O1", "O2", "O3")
OOD = ("O1", "O2", "O3")
CONFIG_INDEX = 9
WINDOW = 3  # A-87: window length in slots, checked against info["ood"]
LABEL = "validation seeds 2000-2099, descriptive, not a test result"
PACED, M2, M3 = "DecOppPaced", "M2", "M2+M3'"
DIRECTIVE = DirectiveV2(gamma_emg=2.0, ttl_slots=5, source="rule")  # A-88: a directive is in force (config 9)


def check_seeds(seeds) -> list[int]:
    s = [int(x) for x in seeds]
    if not s or s != sorted(set(s)) or s[0] < VAL[0] or s[-1] > VAL[1]:
        raise ValueError("only unique, ascending validation seeds 2000-2099 are allowed (spec 20.9)")
    return s


def _start(out, seeds, modes, extra=None):
    seeds, out = check_seeds(seeds), Path(out)
    if out.exists():
        raise FileExistsError(f"output directory exists: {out}")
    if not modes or any(m not in MODES for m in modes):
        raise ValueError(f"modes must be a non-empty subset of {MODES}")
    idx = rt.preflight(rt.THRESHOLDS, rt.SELECTION)
    if idx != CONFIG_INDEX:
        raise ValueError(f"selected configuration is {idx}, not {CONFIG_INDEX}")
    import torch

    man = {"label": LABEL, "llm_client": "none", "git_commit": rt._git(["rev-parse", "HEAD"]).strip(),
           "git_status_porcelain": rt._git(["status", "--porcelain"]).splitlines(), "seeds": seeds, "modes": list(modes),
           "checkpoints_sha256": {c: rt._sha(ROOT / c / "final.pt") for c in rt.M3_RUNS}, "config_index": idx,
           "thresholds_sha256": rt._sha(rt.THRESHOLDS), "script_sha256": rt._sha(Path(__file__).resolve()),
           "env_config_sha256": rt._sha(rt.rb.CONFIG),
           "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
           "timestamp": datetime.now(UTC).isoformat(), "completed": False, **(extra or {})}
    out.mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    return out, seeds, man


def _finish(out, man, report) -> dict:
    (out / "report.json").write_text(json.dumps({"label": LABEL, **report}, indent=2))
    man.update(completed=True, finished=datetime.now(UTC).isoformat())
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    return report


# ------------------------------------------------------------------------------------------------ S-R1
def compare(out, seeds=SEEDS, modes=MODES) -> dict:
    out, seeds, man = _start(out, seeds, modes, {"arms": [PACED, M2, M3], "dec_opp_paced": [2.0, 2.0]})
    rows = []
    for mode in modes:
        rows += [rt.normalise(r, PACED, mode, "-") for r in rt.rb.f3.run_reference(PACED, mode, seeds)]
        rows += [rt.normalise(r, M2, mode, "-") for r in rt.rb.default_runner("M2", mode, seeds, None)]
        for ck in rt.M3_RUNS:
            rows += [rt.normalise(r, M3, mode, ck)
                     for r in rt._residual_rows(M3, mode, seeds, ck, rt.THRESHOLDS, CONFIG_INDEX, ROOT)]
    per = pd.DataFrame(rows, columns=list(rt.COLUMNS))
    per.to_csv(out / "per_episode.csv", index=False)
    ood, diffs = [m for m in modes if m in OOD], {}
    for name, ref in (("M2M3_minus_DecOppPaced", PACED), ("M2M3_minus_M2", M2)):
        d = diffs[name] = {}
        if "nominal" in modes:
            for c in ("ws", "success_E"):
                d[f"{c}_nominal"] = ra._diff(per, M3, ref, c, ["nominal"], False)
        if ood:
            for c in ("ws", "success_E"):
                d[f"{c}_ood"] = ra._diff(per, M3, ref, c, ood, False)
            d["window_success_E_ood"] = ra._diff(per, M3, ref, "window_success_E", ood)
    means = {a: {m: {c: _num(g[c].mean()) for c in ("ws", "success_E", "window_success_E")}
                 for m, g in x.groupby("mode")} for a, x in per.groupby("arm")}
    return _finish(out, man, {"differences": diffs, "means": means})


def _num(x):
    return None if x is None or not np.isfinite(x) else float(x)


# ------------------------------------------------------------------------------------------------ S-R2 (A-87)
def add_labels(d):
    """pos: start <= t < start + 3; pos_delay: one more slot. start = -1 (nominal): all negative."""
    d = d.copy()
    has = d["start"] >= 0
    d["pos"] = has & (d["t"] >= d["start"]) & (d["t"] < d["start"] + WINDOW)
    d["pos_delay"] = has & (d["t"] >= d["start"]) & (d["t"] <= d["start"] + WINDOW)
    return d


def _ratio(a, b):
    return float(a) / float(b) if b else None


_COUNTS = ("n_slots", "n_calls", "n_pos", "tp", "tp_delay", "n_windows", "win_hit", "win_cov")


def _episode_counts(d):
    """Counts per (mode, checkpoint, seed); every metric is a ratio of sums of these."""
    f, p = d["fired"].astype(bool), d["pos"]
    x = pd.DataFrame({"mode": d["mode"], "checkpoint": d["checkpoint"], "seed": d["seed"], "n_slots": 1, "n_calls": f,
                      "n_pos": p, "tp": f & p, "tp_delay": f & d["pos_delay"], "act": d["active"].astype(bool) & p})
    g = x.groupby(["mode", "checkpoint", "seed"]).sum(numeric_only=False).astype(int).reset_index()
    g["n_windows"] = (g["n_pos"] > 0).astype(int)
    g["win_hit"], g["win_cov"] = (g["tp"] > 0).astype(int), (g["act"] > 0).astype(int)
    return g


def _from_counts(c) -> dict:
    return {"call_precision": _ratio(c["tp"], c["n_calls"]), "window_recall": _ratio(c["win_hit"], c["n_windows"]),
            "slot_recall": _ratio(c["tp"], c["n_pos"]), "covered_recall": _ratio(c["win_cov"], c["n_windows"]),
            "call_precision_one_slot_delay": _ratio(c["tp_delay"], c["n_calls"]),
            "prevalence": _ratio(c["n_pos"], c["n_slots"]), "call_rate": _ratio(c["n_calls"], c["n_slots"])}


def trigger_metrics(d) -> dict:
    c = _episode_counts(d)[list(_COUNTS)].sum()
    return {**{k: int(c[k]) for k in _COUNTS}, **_from_counts(c)}


def bootstrap_seeds(d, n_boot=10_000) -> dict:
    """95% percentile interval; the seed is the resampled unit (all modes and checkpoints of a seed together)."""
    by = _episode_counts(d).groupby("seed")[list(_COUNTS)].sum().to_numpy(float)
    i = np.random.default_rng(0).integers(0, len(by), (n_boot, len(by)))
    sums = by[i].sum(axis=1)
    reps = [_from_counts(dict(zip(_COUNTS, s, strict=True))) for s in sums]
    out = {}
    for k in reps[0]:
        v = [r[k] for r in reps if r[k] is not None]
        out[k] = [float(q) for q in np.quantile(v, [0.025, 0.975])] if v else None
    return out


def auroc(y, x):
    """Mann-Whitney AUROC with average ranks for ties; None if one class is empty."""
    y, r = np.asarray(y, bool), pd.Series(np.asarray(x, float)).rank().to_numpy()
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None


def component_metrics(d) -> dict:
    """Slot level, no cool-down. AUROC of v and k over full-window slots only."""
    y, out = d["pos"].to_numpy(bool), {}
    conds = {n: d[f"c_{n}"].to_numpy(bool) for n in "uvk"}
    conds["union"] = conds["u"] | conds["v"] | conds["k"]
    for n, c in conds.items():
        out[n] = {"slot_precision": _ratio((c & y).sum(), c.sum()), "slot_recall": _ratio((c & y).sum(), y.sum()),
                  "fire_rate": _ratio(c.sum(), len(c))}
        if n != "union":
            keep = np.ones(len(d), bool) if n == "u" else d["full"].to_numpy(bool)
            out[n]["auroc"] = auroc(y[keep], d[n].to_numpy()[keep])
    return out


def _window_starts(mode, seeds) -> dict:
    """Ground truth from a separate environment, read after the run (metrics only, Rule 4)."""
    if mode == "nominal":
        return dict.fromkeys(seeds, -1)
    env, out = rt.rb.f3.make_env(mode), {}
    for s in seeds:
        w = env.reset(seed=s)[1]["ood"]
        if w["length"] != WINDOW:
            raise ValueError(f"window length {w['length']} differs from A-87")
        out[s] = int(w["start"])
    return out


def _trigger_slots(mode, seeds, ck):
    """Slot records of arm 6, built as r1_test._residual_rows."""
    import e2_tune as e2

    from uavmec.agents import residual_m2 as r
    from uavmec.control import m4

    f3 = rt.rb.f3
    env = f3.guard_test_env(f3.make_env(mode), mode)
    actor, _algo = e2._learner(str(ROOT / ck), env)
    trig, rule = m4.trigger_from_thresholds(rt.THRESHOLDS, ck), r.rule_from_config(CONFIG_INDEX)
    _rows, slots = r.run_m4v2_episodes(env, actor, list(seeds), trig, rule, rule)
    recs = []
    for x in slots:
        c = trig.components(x["u"], x["v"], x["k"], x["full"])
        recs.append({"mode": mode, "checkpoint": ck, "seed": x["seed"], "t": x["t"], "u": x["u"], "v": x["v"], "k": x["k"],
                     "full": x["full"], "fired": x["fired"], "active": x["gamma_emg"] != 1.0,
                     **{f"c_{n}": c[n] for n in "uvk"}})
    return recs


def trigger(out, seeds=SEEDS, modes=MODES, n_boot=10_000) -> dict:
    out, seeds, man = _start(out, seeds, modes, {"arm": "M2+M3'+M4'-Rule", "n_boot": n_boot})
    recs = [x for mode in modes for ck in rt.M3_RUNS for x in _trigger_slots(mode, seeds, ck)]
    d = pd.DataFrame(recs)
    starts = {m: _window_starts(m, seeds) for m in modes}
    d["start"] = [starts[m][s] for m, s in zip(d["mode"], d["seed"], strict=True)]
    d = add_labels(d)
    d.to_csv(out / "slots.csv", index=False)
    groups = {m: d[d["mode"] == m] for m in modes}
    groups["OOD"], groups["all"] = d[d["mode"].isin(OOD)], d
    rep = {n: {**trigger_metrics(g), "ci95": bootstrap_seeds(g, n_boot), "components": component_metrics(g)}
           for n, g in groups.items() if len(g)}
    return _finish(out, man, {"groups": rep})


# ------------------------------------------------------------------------------------------------ S-R3 (A-88)
def time_episode(env, learner, seed, record=None):
    """[(act ns, uncertainty ns)] of one episode; env.step and env.reset are outside both intervals."""
    clock, out = time.perf_counter_ns, []
    obs, info = env.reset(seed=seed)
    learner.directive = DIRECTIVE
    for _ in range(env.cfg.n_slots):
        env.set_directive(DIRECTIVE)
        state = info["state"]
        t0 = clock()
        learner.uncertainty(state)
        t1 = clock()
        acts = learner.act(obs, state, explore=False)
        t2 = clock()
        out.append((t2 - t1, t1 - t0))
        if record is not None:
            record.append(acts)
        obs, _r, _te, _tr, info = env.step(acts)
    return out


def latency_summary(ns) -> dict:
    x = np.asarray(ns, float) / 1e6
    return {"n": len(x), "median_ms": float(np.median(x)), "p90_ms": float(np.percentile(x, 90)),
            "p99_ms": float(np.percentile(x, 99)), "max_ms": float(x.max())}


def _read(p):
    try:
        return Path(p).read_text().strip()
    except OSError:
        return None


def cpu_info(pinned) -> dict:
    import torch

    model = next((ln.split(":", 1)[1].strip() for ln in (_read("/proc/cpuinfo") or "").splitlines()
                  if ln.startswith("model name")), None)
    base = f"/sys/devices/system/cpu/cpu{0 if pinned is None else pinned}/cpufreq"
    return {"cpu_model": model, "logical_cpus": os.cpu_count(), "pinned_cpu": pinned, "governor": _read(f"{base}/scaling_governor"),
            "max_freq_khz": _read(f"{base}/cpuinfo_max_freq"), "torch_threads": torch.get_num_threads(),
            "niceness": os.nice(0), "load_average": list(os.getloadavg()), "platform": platform.platform()}


def latency(out, seeds=SEEDS, modes=MODES, warmup=20, cpu=4) -> dict:
    import e2_tune as e2
    import torch

    out, seeds, man = _start(out, seeds, modes, {"warmup_episodes": warmup})
    threads, affinity = torch.get_num_threads(), os.sched_getaffinity(0)
    try:
        torch.set_num_threads(1)
        if cpu is not None:
            os.sched_setaffinity(0, {int(cpu)})
        info, rows = cpu_info(cpu), []
        for mode in modes:
            for ck in rt.M3_RUNS:
                env = rt.rb.f3.make_env(mode)
                learner, _algo = e2._learner(str(ROOT / ck), env)
                for i in range(warmup):
                    time_episode(env, learner, seeds[i % len(seeds)])
                for s in seeds:
                    rows += [{"mode": mode, "checkpoint": ck, "seed": s, "t": t, "act_ns": a, "u_ns": u}
                             for t, (a, u) in enumerate(time_episode(env, learner, s))]
        info["load_average_end"] = list(os.getloadavg())
    finally:
        torch.set_num_threads(threads)
        os.sched_setaffinity(0, affinity)
    d = pd.DataFrame(rows)
    d.to_csv(out / "samples.csv", index=False)

    def summ(g):
        return {"act": latency_summary(g["act_ns"]), "uncertainty": latency_summary(g["u_ns"]),
                "act_plus_u": latency_summary(g["act_ns"] + g["u_ns"])}

    return _finish(out, man, {"cpu": info, "warmup_episodes": warmup, "pooled": summ(d),
                              "by_mode": {m: summ(g) for m, g in d.groupby("mode")}})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Supplementary measurements on validation seeds 2000-2099 (spec 20.9)")
    ap.add_argument("what", choices=("compare", "trigger", "latency"))
    ap.add_argument("--out", required=True, help="new output directory")
    a = ap.parse_args(argv)
    rep = {"compare": compare, "trigger": trigger, "latency": latency}[a.what](a.out)
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
