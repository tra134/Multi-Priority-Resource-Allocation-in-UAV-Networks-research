"""X2 dev slice (M2 + M3' + M4'-LocalLLM), validation seeds 2000-2009, modes O1-O3. DEV SANITY CHECK, NOT EVIDENCE.

Local CPU GGUF backend (A-83: Qwen2.5-3B-Instruct Q4_K_M via llama-cpp-python replaces bitsandbytes NF4 for this dev
slice only; the standardised run uses the Colab T4 backend of A-79). Prompt (`build_m4v2_prompt`, unchanged), frozen
config 9 (gamma 2.0, r 0, ttl 5, A-78/A-82), timeout_slots 2 (O-29), M3' final.pt seeds 0-2 (A-80), thresholds of
results/r1_thresholds_2026-12-14 (checked against results/r1_frozen_2026-12-14/frozen.json). The four arms (arm 5
M2+M3', arm 6 M2+M3'+M4'-Rule, X1, X2) run on identical episodes. Seeds: 2000-2099 only (at most 10 per run); 5000-8099
and 9000-9099 are refused. Output: manifest.json, per_episode.csv, calls.jsonl (raw prompt and raw output per LLM call),
summary.json. Never overwrites an output directory.

  python scripts/r1_x2_slice.py --out results/x2_slice_dev_2026-12-15 --gguf <file.gguf> --n-threads 4
  python scripts/r1_x2_slice.py --out <scratch> --mock --seeds 2000 --modes O1      # pipeline check only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

LABEL = "dev sanity check, not evidence"
A_ID = "A-83"
VAL = (2000, 2099)
MAX_SEEDS = 10
MODES = ("O1", "O2", "O3")
ARM5, ARM6, X1, X2 = "M2+M3'", "M2+M3'+M4'-Rule", "X1", "X2"
M3_RUNS = tuple(f"results/r1_m3_train_2026-12-14/seed{i}" for i in range(3))
THRESHOLDS = ROOT / "results/r1_thresholds_2026-12-14/thresholds.json"
SELECTION = ROOT / "results/r1_select_rule_2026-12-14/selection.json"
FROZEN = ROOT / "results/r1_frozen_2026-12-14/frozen.json"
MODEL_NAME = "Qwen2.5-3B-Instruct"
GGUF_FILE = "qwen2.5-3b-instruct-q4_k_m.gguf"
GGUF_URL = f"https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/{GGUF_FILE}"
GGUF_DEFAULT = ROOT / "results/x2_models_2026-12-15" / GGUF_FILE
MAX_THREADS = 4
CONFIG9 = (2.0, 0, 5)
COLUMNS = ("arm", "mode", "checkpoint", "seed", "ws", "success_E", "window_success_E", "window_n_E", "violations",
           "cap_violations", "reserved_violations", "gamma_violations", "n_triggers", "n_calls", "n_fallbacks")


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def check_seeds(seeds) -> None:
    """Validation seeds 2000-2099 only, unique and ascending. 5000-8099, 9000-9099 and anything else is refused."""
    s = [int(x) for x in seeds]
    if not s:
        raise ValueError("no seeds")
    if len(set(s)) != len(s) or s != sorted(s):
        raise ValueError("seeds must be unique and strictly ascending")
    if any(not VAL[0] <= x <= VAL[1] for x in s):
        raise ValueError("only validation seeds 2000-2099 are allowed (5000-8099 and 9000-9099 are closed)")


# ------------------------------------------------------------------------------------------------ causes and stats
def classify_call(text, latency_s, error, n_subcarriers) -> tuple[str, bool]:
    """(cause, json_valid). cause: 'error' (backend failed), 'discard_late' (more than 2 slots, O-29: lateness decides
    first, as in ArbiterRuntimeV2), 'invalid_json' (not a JSON object or fails the v2 schema) or 'ok'.
    json_valid: the text parses to a JSON object (schema not checked)."""
    from uavmec.agents.residual_m2 import TIMEOUT_SLOTS_X2, validate_directive_v2

    obj = None
    try:
        obj = json.loads(text) if isinstance(text, str) and text else None
    except ValueError:
        obj = None
    jv = isinstance(obj, dict)
    if error is not None:
        return "error", False
    if math.ceil(float(latency_s) - 1e-12) > TIMEOUT_SLOTS_X2:
        return "discard_late", jv
    if not jv or validate_directive_v2(obj, SimpleNamespace(n_subcarriers=int(n_subcarriers))) is None:
        return "invalid_json", jv
    return "ok", jv


def _mean_known(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def call_stats(recs) -> dict:
    """Parse rate (valid JSON / calls), late fraction, infrastructure fraction (backend errors), latency mean, median,
    p90, max in ms."""
    n = len(recs)
    if n == 0:
        return {"n_calls": 0}
    lat = np.array([float(r["inference_latency_ms"]) for r in recs])
    causes = [r["cause"] for r in recs]
    out = {"n_calls": n, "parse_rate": sum(bool(r["json_valid"]) for r in recs) / n,
           "late_fraction": causes.count("discard_late") / n, "infrastructure_fraction": causes.count("error") / n,
           "ok_fraction": causes.count("ok") / n, "invalid_json_fraction": causes.count("invalid_json") / n,
           "latency_ms": {"mean": float(lat.mean()), "median": float(np.median(lat)),
                          "p90": float(np.percentile(lat, 90)), "max": float(lat.max())},
           "tokens_in_mean": _mean_known([r["tokens_in"] for r in recs]),
           "tokens_out_mean": _mean_known([r["tokens_out"] for r in recs])}
    sv = [r["schema_valid"] for r in recs if "schema_valid" in r]
    if sv:
        out["schema_valid_rate"] = sum(bool(x) for x in sv) / len(sv)
    return out


def _arbiter_class():
    from uavmec.agents.residual_m2 import LocalLLMArbiter

    class RecordingArbiter(LocalLLMArbiter):
        """LocalLLMArbiter that keeps one record per call: raw prompt, raw output, cause, directive, latency, tokens,
        L slots. `ctx` (mode, checkpoint, seed) is read at call time. `sink(record)` is called per call."""

        def __init__(self, client, rule, ctx=None, ttl_hint=None, reference=None, sink=None):
            super().__init__(client, rule, ttl_hint=rule.ttl if ttl_hint is None else ttl_hint, reference=reference)
            self.ctx, self.records, self.sink = ctx if ctx is not None else {}, [], sink

        def decide(self, summary, stats):
            from uavmec.agents.residual_m2 import build_m4v2_prompt, validate_directive_v2

            ref = self.reference if self.reference is not None else self.rule.decide(summary)
            prompt = build_m4v2_prompt(summary, stats, ref, self.ttl_hint)  # same call as LocalLLMArbiter.decide
            text, lat = self.client.complete(prompt)
            c = self.client.log[-1] if getattr(self.client, "log", None) else {}
            err = c.get("error")
            lat_ms = float(c.get("inference_latency_ms", 1000.0 * lat))
            m = int(summary["n_subcarriers"])
            cause, jv = classify_call(text, lat, err, m)
            d, sv = None, False
            if err is None and jv:
                obj = json.loads(text)
                sv = validate_directive_v2(obj, SimpleNamespace(n_subcarriers=m)) is not None
                d = obj if cause == "ok" else None
            rec = {**self.ctx, "slot": int(summary["slot"]), "prompt": prompt, "raw_output": text,
                   "cause": cause, "json_valid": jv, "schema_valid": sv, "directive": d, "inference_latency_ms": lat_ms,
                   "tokens_in": c.get("tokens_in"), "tokens_out": c.get("tokens_out"),
                   "L_slots": math.ceil(lat - 1e-12) if lat > 0 else 0, "error": err, "label": LABEL}
            self.records.append(rec)
            if self.sink is not None:
                self.sink(rec)
            return text, lat

    return RecordingArbiter


def __getattr__(name):  # RecordingArbiter is built lazily so that importing this script needs no torch
    if name == "RecordingArbiter":
        cls = _arbiter_class()
        globals()["RecordingArbiter"] = cls
        return cls
    raise AttributeError(name)


# ------------------------------------------------------------------------------------------------ differences
def window_diffs(df) -> dict:
    """Descriptive only: mean OOD-window Emergency success of X2 minus arm 6 and minus arm 5. Per (mode, seed) the mean
    over checkpoints (NaN skipped), then the mean over the pairs where both arms are defined. No test, no interval."""
    import pandas as pd

    per = (df.groupby(["arm", "mode", "seed"])["window_success_E"].mean().unstack("arm"))  # NaN stays NaN
    res = {}
    for name, ref in (("X2-arm6", ARM6), ("X2-arm5", ARM5)):
        if X2 not in per.columns or ref not in per.columns:
            res[name] = {}
            continue
        sub = per[[X2, ref]].dropna()
        entry = {}
        for mode in (*sorted(sub.index.get_level_values("mode").unique()), "pooled"):
            s = sub if mode == "pooled" else sub.xs(mode, level="mode")
            entry[mode] = {"n": len(s), "mean_x2": float(s[X2].mean()) if len(s) else None,
                           "mean_ref": float(s[ref].mean()) if len(s) else None,
                           "mean_diff": float((s[X2] - s[ref]).mean()) if len(s) else None}
        res[name] = entry
    _ = pd
    return res


def trigger_stats(df, records) -> dict:
    """X2 trigger rate (X2 rows only). answered_in_time = calls whose cause is neither discard_late nor error (an answer
    arrived within 2 slots, valid or not); fraction_ok = calls with cause ok. Both are divided by n_triggers (a trigger
    that made no call, e.g. a refused call, counts as not answered). None when there is no trigger."""
    x = df[df["arm"] == X2]
    n_trig = int(x["n_triggers"].sum())
    causes = [r["cause"] for r in records]
    in_time = sum(c in ("ok", "invalid_json") for c in causes)
    return {"n_episodes": len(x), "n_triggers": n_trig,
            "n_triggers_per_episode": n_trig / len(x) if len(x) else None, "n_calls": int(x["n_calls"].sum()),
            "answered_in_time": in_time, "fraction_answered_in_time": in_time / n_trig if n_trig else None,
            "fraction_ok": causes.count("ok") / n_trig if n_trig else None, "n_fallbacks": int(x["n_fallbacks"].sum())}


def summarise(df, records, assumption_ids=None) -> dict:
    ids = list(assumption_ids or [A_ID])
    out = {"label": LABEL, "A_id": "+".join(ids), "A_ids": ids, "calls_all": call_stats(records), "x2_triggers": trigger_stats(df, records),
           "calls_by_mode": {m: call_stats([r for r in records if r.get("mode") == m]) for m in sorted(df["mode"].unique())},
           "window_diffs": window_diffs(df), "arms": {}}
    for (arm, mode), g in df.groupby(["arm", "mode"]):
        out["arms"][f"{arm} | {mode}"] = {
            "n_rows": len(g), "ws": float(g["ws"].mean()), "success_E": float(g["success_E"].mean()),
            "window_success_E": float(g["window_success_E"].mean()) if g["window_success_E"].notna().any() else None,
            "n_triggers": int(g["n_triggers"].sum()), "n_calls": int(g["n_calls"].sum()),
            "n_fallbacks": int(g["n_fallbacks"].sum()), "cap_violations": int(g["cap_violations"].sum()),
            "reserved_violations": int(g["reserved_violations"].sum()), "gamma_violations": int(g["gamma_violations"].sum()),
            "violations": int(g["violations"].sum())}
    return out


# ------------------------------------------------------------------------------------------------ run
def _x2_rows(mode, seeds, ck, client, cfg_index, thresholds, root, sink, ttl_hint=None):
    """X2: arm 6's learner, trigger and rule, with the LocalLLM arbiter in place of the rule arbiter."""
    import e2_tune as e2
    import f3_test as f3

    from uavmec.agents import residual_m2 as r
    from uavmec.control import m4

    env = f3.guard_test_env(f3.make_env(mode), mode)
    actor, _algo = e2._learner(str(Path(root) / ck), env)
    trig = m4.trigger_from_thresholds(thresholds, ck)
    rule = r.rule_from_config(cfg_index)
    ctx = {"mode": mode, "checkpoint": ck, "seed": None}
    arb = _arbiter_class()(client, rule, ctx=ctx, ttl_hint=ttl_hint, sink=sink)
    orig = env.reset

    def reset(*a, **k):
        ctx["seed"] = k.get("seed", a[0] if a else None)
        return orig(*a, **k)

    env.reset = reset
    rows, _slots = r.run_m4v2_episodes(env, actor, list(seeds), trig, arb, rule)
    return rows, arb.records


def _preflight(thresholds, selection, frozen, root, checkpoints):
    from uavmec.control import m4

    fz = json.loads(Path(frozen).read_text())
    if fz["thresholds_sha256"] != _sha(thresholds) or fz["selection_sha256"] != _sha(selection):
        raise ValueError("thresholds or selection differ from the frozen record")
    if list(fz["selected_gamma_r_ttl"]) != list(CONFIG9) or fz["selected_config_index"] != 9:
        raise ValueError("frozen configuration is not config 9 (2.0, 0, 5)")
    for ck in checkpoints:
        if not (Path(root) / ck / "final.pt").is_file():
            raise FileNotFoundError(f"missing {ck}/final.pt")
        m4.load_thresholds(thresholds, ck)
    m4.load_thresholds(thresholds, "X1")
    return 9


def _git(args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def run_slice(out_dir, seeds, modes=MODES, client=None, client_kind="real_local", checkpoints=M3_RUNS,
              thresholds=THRESHOLDS, selection=SELECTION, frozen=FROZEN, root=None, model_info=None, ttl_hint=None,
              manifest_extra=None, assumption_ids=None) -> dict:
    import pandas as pd
    import r1_test as rt

    seeds, modes, out_dir, root = [int(s) for s in seeds], list(modes), Path(out_dir), Path(root or ROOT)
    check_seeds(seeds)
    if len(seeds) > MAX_SEEDS:
        raise ValueError(f"the dev slice is at most {MAX_SEEDS} seeds")
    if not modes or any(m not in MODES for m in modes):
        raise ValueError(f"modes must be a non-empty subset of {MODES}")
    if out_dir.exists():
        raise FileExistsError(f"output directory exists: {out_dir}")
    idx = _preflight(thresholds, selection, frozen, root, checkpoints)
    import torch

    ids = list(assumption_ids or [A_ID])  # label comes from the ids actually used (TE-201)
    manifest = {"label": LABEL, "A_id": "+".join(ids), "A_ids": ids, "llm_client": client_kind, "git_commit": _git(["rev-parse", "HEAD"]).strip(),
                "git_status_porcelain": _git(["status", "--porcelain"]).splitlines(), "seeds": seeds, "modes": modes,
                "arms": [ARM5, ARM6, X1, X2], "checkpoints": list(checkpoints), "config_index": idx,
                "ttl_hint": CONFIG9[2] if ttl_hint is None else int(ttl_hint),
                "assumption_ids": ids, "gamma_r_ttl": list(CONFIG9), "timeout_slots": 2, "decoding": "greedy, temperature 0",
                "max_new_tokens": 64, "thresholds_sha256": _sha(thresholds), "selection_sha256": _sha(selection),
                "frozen_record": str(frozen), "script_sha256": _sha(Path(__file__).resolve()),
                "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__},
                "model": model_info or {"name": "mock"}, "timestamp": datetime.now(UTC).isoformat(),
                "completed": False, **(manifest_extra or {})}
    out_dir.mkdir(parents=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    calls = open(out_dir / "calls.jsonl", "a")  # noqa: SIM115 (kept open for streaming, closed in finally)

    def sink(rec):
        calls.write(json.dumps(rec) + "\n")
        calls.flush()

    rows, records = [], []
    try:
        for mode in modes:
            for ck in checkpoints:
                for arm in (ARM5, ARM6, X1):
                    for r in rt._residual_rows(arm, mode, seeds, ck, thresholds, idx, root):
                        rows.append({**{c: r.get(c, 0 if c.startswith("n_") else float("nan")) for c in COLUMNS},
                                     "arm": arm, "mode": mode, "checkpoint": ck, "seed": int(r["seed"])})
                xr, recs = _x2_rows(mode, seeds, ck, client, idx, thresholds, root, sink, ttl_hint)
                records += recs
                rows += [{**{c: r.get(c, 0 if c.startswith("n_") else float("nan")) for c in COLUMNS},
                          "arm": X2, "mode": mode, "checkpoint": ck, "seed": int(r["seed"])} for r in xr]
                pd.DataFrame(rows, columns=list(COLUMNS)).to_csv(out_dir / "per_episode.csv", index=False)
        df = pd.DataFrame(rows, columns=list(COLUMNS))
        df.to_csv(out_dir / "per_episode.csv", index=False)
        (out_dir / "summary.json").write_text(json.dumps(summarise(df, records, ids), indent=2))
    except Exception:  # noqa: BLE001 (recorded, not hidden)
        (out_dir / "errors.txt").write_text(traceback.format_exc())
        manifest["finished"] = datetime.now(UTC).isoformat()
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        return {"completed": False}
    finally:
        calls.close()
    manifest.update(completed=True, n_rows=len(rows), n_calls=len(records), finished=datetime.now(UTC).isoformat())
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return {"completed": True}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="X2 dev slice, local GGUF (dev sanity check, not evidence)")
    ap.add_argument("--out", required=True, help="new output directory (never overwritten)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(2000, 2010)))
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--gguf", default=str(GGUF_DEFAULT))
    ap.add_argument("--n-threads", type=int, default=MAX_THREADS)
    ap.add_argument("--mock", action="store_true", help="MockLocalLLMClient (pipeline check only, never evidence)")
    a = ap.parse_args(argv)
    try:
        check_seeds(a.seeds)
        if not 1 <= a.n_threads <= MAX_THREADS:
            raise ValueError(f"--n-threads must be 1..{MAX_THREADS}")
        if a.mock:
            from uavmec.agents.residual_m2 import MockLocalLLMClient

            client, kind, info = MockLocalLLMClient(latency_s=0.5), "mock", {"name": "mock"}
        else:
            import llama_cpp

            from uavmec.control.local_gguf import LocalGGUFClient

            g = Path(a.gguf)
            info = {"name": MODEL_NAME, "quantisation": "Q4_K_M", "file": str(g), "size_bytes": g.stat().st_size,
                    "sha256": _sha(g), "source_url": GGUF_URL, "backend": "llama-cpp-python (CPU)",
                    "llama_cpp_python": llama_cpp.__version__, "n_threads": a.n_threads, "n_ctx": 2048}
            client, kind = LocalGGUFClient(g, n_threads=a.n_threads, n_ctx=2048), "real_local"
        res = run_slice(a.out, a.seeds, a.modes, client, kind, model_info=info)
    except Exception:  # noqa: BLE001
        print(traceback.format_exc(), file=sys.stderr)
        print(json.dumps({"completed": False}))
        return 1
    print(json.dumps(res))
    return 0 if res["completed"] else 1


if __name__ == "__main__":
    sys.exit(main())
