"""Phase 2 of direction (g) (spec 20.6 (g), O-28, O-29, A-86): arm X2 = M2 + M3' + M4'-LocalLLM on seeds 9000-9099, modes
nominal, O1, O2, O3, three M3' checkpoints, one continuous run per (mode, checkpoint). Descriptive block (H-R4) only: no
pass/fail hypothesis. Arms M2, M2+M3' and M2+M3'+M4'-Rule are NOT re-run; the analysis (scripts/r1_x2_analyse.py) pairs X2
with the Phase 1 rows by seed.

Backend (A-86): Qwen2.5-3B-Instruct GGUF Q4_K_M (sha256 checked), llama.cpp with CUDA on a Colab T4, greedy,
max_new_tokens 64, ttl_hint 5, timeout_slots 2, prompt build_m4v2_prompt, config 9.

  python scripts/r1_x2_phase2.py freeze --out results/r1_x2_frozen_<date>/frozen.json      # clean tree, then tag r1-x2-frozen
  python scripts/r1_x2_phase2.py run --out <new> --drive-dir <dir> --gguf-path <f> --seeds 2000 2001          # smoke
  python scripts/r1_x2_phase2.py run --out <new> --drive-dir <dir> --gguf-path <f> --final-test --frozen <record>

Without --final-test only validation seeds 2000-2099 run (smoke, not evidence). --final-test runs exactly 9000..9099 and
needs: tag r1-x2-frozen = HEAD = the record's commit, a clean tracked tree, matching sha256 of every untracked input, the
real GPU client, a warm-up latency inside the 2-slot limit, and no earlier opening marker in --drive-dir. The marker is
written just before the first test episode, so a refused start does not use up the opening; a crash after it does.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import colab_x2_slice as cx
import r1_x2_slice as rs

A_IDS = ["A-86"]
TAG = "r1-x2-frozen"
TTL_HINT = 5  # A-86: equal to the ttl of config 9, so that X2 and the rule arm suggest the same directive length
TIMEOUT_SLOTS = 2  # O-29 (default of run_m4v2_episodes)
MODES = ("nominal", "O1", "O2", "O3")
TEST_SEEDS = list(range(9000, 9100))
KIND = "real_local_gpu_gguf"
MARKER = "X2_PHASE2_OPENED.json"
LABEL_TEST = "Phase 2, descriptive (H-R4)"
LABEL_SMOKE = "smoke run on validation seeds, not evidence"


def check_seeds(seeds, final_test, git=None) -> None:
    """Smoke: validation 2000-2099 only. Final: exactly 9000..9099, tag r1-x2-frozen = HEAD, clean tracked tree."""
    seeds, git = [int(s) for s in seeds], git or rs._git
    if not final_test:
        rs.check_seeds(seeds)
        return
    if seeds != TEST_SEEDS:
        raise ValueError("--final-test needs exactly the 100 seeds 9000..9099")
    try:
        tag = git(["rev-parse", f"{TAG}^{{commit}}"]).strip()
    except Exception as e:
        raise ValueError(f"--final-test needs git tag {TAG}") from e
    if git(["rev-parse", "HEAD"]).strip() != tag:
        raise ValueError(f"HEAD is not the {TAG} commit")
    _clean(git)


def _clean(git) -> None:
    if git(["status", "--porcelain", "--untracked-files=no"]).strip():
        raise ValueError("tracked files are modified")


def prompt_probe_sha256() -> str:
    """sha256 of the real prompt template on a fixed validation state (seed 2000, slot 0, nominal) with TTL_HINT."""
    import f3_test as f3

    from uavmec.agents import residual_m2 as r
    from uavmec.control.arbiter import arbiter_summary
    from uavmec.control.m4 import TriggerStats

    env = f3.make_env("nominal")
    env.reset(seed=rs.VAL[0])
    summary = arbiter_summary(env, [], 0.0)
    p = r.build_m4v2_prompt(summary, TriggerStats(0.1, 0.2, 3), r.RuleArbiterV2(*rs.CONFIG9).decide(summary), TTL_HINT)
    return hashlib.sha256(p.encode()).hexdigest()


def _expected(git) -> dict:
    """What the record must hold. Tracked code is covered by the commit plus the clean tree; files_sha256 covers the
    gitignored inputs."""
    from uavmec.agents.residual_m2 import TIMEOUT_SLOTS_X2

    if TIMEOUT_SLOTS_X2 != TIMEOUT_SLOTS:
        raise ValueError("timeout_slots of the run loop is not 2 (O-29)")
    return {"git_commit": git(["rev-parse", "HEAD"]).strip(), "gamma_r_ttl": list(rs.CONFIG9), "ttl_hint": TTL_HINT,
            "timeout_slots": TIMEOUT_SLOTS, "gguf_sha256": cx.GGUF_SHA256, "prompt_probe_sha256": prompt_probe_sha256(),
            "files_sha256": {f: rs._sha(ROOT / f) for f in cx.REQUIRED_INPUTS}}


def _check_checkpoints(files) -> None:
    """The M3' weights are those of the Phase 1 record."""
    fz = json.loads(rs.FROZEN.read_text())
    for ck in rs.M3_RUNS:
        if files[f"{ck}/final.pt"] != fz["checkpoints_sha256"][ck]:
            raise ValueError(f"{ck}/final.pt differs from the Phase 1 frozen record")


def build_record(out, git=None) -> dict:
    out, git = Path(out), git or rs._git
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    _clean(git)
    rs._preflight(rs.THRESHOLDS, rs.SELECTION, rs.FROZEN, ROOT, rs.M3_RUNS)
    rec = {**_expected(git), "A_ids": A_IDS, "modes": list(MODES), "test_seeds": [TEST_SEEDS[0], TEST_SEEDS[-1]],
           "timestamp": datetime.now(UTC).isoformat()}
    _check_checkpoints(rec["files_sha256"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2, sort_keys=True))
    return rec


def verify_record(path, git=None) -> dict:
    rec = json.loads(Path(path).read_text())
    for k, v in _expected(git or rs._git).items():
        if rec.get(k) != v:
            raise ValueError(f"frozen record: {k} does not match")
    _check_checkpoints(rec["files_sha256"])
    return rec


def open_once(drive, info) -> None:
    """Exclusive marker: the test seeds are opened for X2 at most once per Drive folder."""
    Path(drive).mkdir(parents=True, exist_ok=True)
    with open(Path(drive) / MARKER, "x") as f:
        json.dump(info, f, indent=2)


def _mirror(out, dst) -> bool:
    """A Drive hiccup must not void the run: reported, retried at the next job."""
    try:
        cx.mirror_dir(out, dst)
        return True
    except OSError as e:
        print(f"[x2-phase2] mirror to Drive failed: {e!r}", flush=True)
        return False


def check_warmup(warm) -> None:
    """Latency-only check before the opening: the median after the first call must fit in the 2-slot limit."""
    if any(w["error"] for w in warm):
        raise RuntimeError("warm-up generation failed")
    med = statistics.median([w["latency_ms"] for w in warm][1:] or [w["latency_ms"] for w in warm])
    if med > 1000.0 * TIMEOUT_SLOTS:
        raise RuntimeError(f"warm-up median {med:.0f} ms is above the {TIMEOUT_SLOTS}-slot limit; opening refused")


def run(out, drive, seeds, client, kind, modes=MODES, final_test=False, frozen=None, git=None, model_info=None,
        extra=None) -> dict:
    import numpy as np
    import pandas as pd
    import torch

    out, drive, seeds, modes, git = Path(out), Path(drive), [int(s) for s in seeds], list(modes), git or rs._git
    check_seeds(seeds, final_test, git)
    if not modes or any(m not in MODES for m in modes):
        raise ValueError(f"modes must be a non-empty subset of {MODES}")
    if final_test:
        if kind != KIND:
            raise ValueError(f"--final-test needs the real GPU client, got {kind!r}")
        if modes != list(MODES):
            raise ValueError("--final-test runs all four modes")
        if frozen is None:
            raise ValueError("--final-test needs --frozen")
        verify_record(frozen, git)
    if out.exists():
        raise FileExistsError(f"output directory exists: {out}")
    idx = rs._preflight(rs.THRESHOLDS, rs.SELECTION, rs.FROZEN, ROOT, rs.M3_RUNS)
    label = LABEL_TEST if final_test else LABEL_SMOKE
    manifest = {"label": label, "A_ids": A_IDS, "llm_client": kind, "final_test": bool(final_test),
                "git_commit": git(["rev-parse", "HEAD"]).strip(),
                "git_status_porcelain": git(["status", "--porcelain"]).splitlines(), "seeds": seeds, "modes": modes,
                "arms": [rs.X2], "checkpoints": list(rs.M3_RUNS), "config_index": idx, "gamma_r_ttl": list(rs.CONFIG9),
                "ttl_hint": TTL_HINT, "timeout_slots": TIMEOUT_SLOTS, "decoding": "greedy, temperature 0",
                "max_new_tokens": 64, "record_sha256": rs._sha(frozen) if frozen else None,
                "thresholds_sha256": rs._sha(rs.THRESHOLDS) if rs.THRESHOLDS.is_file() else None,
                "script_sha256": rs._sha(Path(__file__).resolve()), "model": model_info or {"name": kind},
                "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__},
                "timestamp": datetime.now(UTC).isoformat(), "completed": False, **(extra or {})}
    if final_test:
        open_once(drive, {"git_commit": manifest["git_commit"], "timestamp": manifest["timestamp"], "out": str(out)})
    out.mkdir(parents=True)

    def save():
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    save()
    dst, rows, records = drive / out.name, [], []
    ok = False
    with open(out / "calls.jsonl", "a") as calls:

        def sink(rec):
            rec["label"] = label
            calls.write(json.dumps(rec) + "\n")
            calls.flush()

        try:
            for mode in modes:
                for ck in rs.M3_RUNS:
                    xr, recs = rs._x2_rows(mode, seeds, ck, client, idx, rs.THRESHOLDS, ROOT, sink, TTL_HINT)
                    records += recs
                    rows += [{**{c: r[c] for c in rs.COLUMNS[4:]}, "arm": rs.X2, "mode": mode, "checkpoint": ck,
                              "seed": int(r["seed"])} for r in xr]
                    pd.DataFrame(rows, columns=list(rs.COLUMNS)).to_csv(out / "per_episode.csv", index=False)
                    _mirror(out, dst)
                    print(f"[x2-phase2] {mode} {ck}: {len(xr)} episodes, {len(recs)} calls", flush=True)
            (out / "calls_summary.json").write_text(json.dumps(rs.call_stats(records), indent=2))
            ok = True
        except Exception:  # noqa: BLE001 (recorded, not hidden)
            (out / "errors.txt").write_text(traceback.format_exc())
    manifest.update(completed=ok, n_rows=len(rows), n_calls=len(records), finished=datetime.now(UTC).isoformat())
    save()
    return {"completed": ok, "mirrored": _mirror(out, dst)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 2 (X2, LocalLLM) of spec 20.6 (g)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze", help="write the frozen record (no tag is created)")
    f.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True, help="new local output directory")
    r.add_argument("--drive-dir", required=True)
    r.add_argument("--inputs-dir", default=None, help="folder with the gitignored inputs (same relative paths)")
    r.add_argument("--gguf-path", required=True)
    r.add_argument("--seeds", type=int, nargs="+", default=None, help="smoke seeds (validation 2000-2099)")
    r.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    r.add_argument("--final-test", action="store_true")
    r.add_argument("--frozen", default=None)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "freeze":
            rec = build_record(a.out)
            print(f"wrote {a.out} (commit {rec['git_commit']}, sha256 {rs._sha(a.out)})")
            return 0
        if a.final_test and a.seeds is not None:
            raise ValueError("--seeds cannot be combined with --final-test (always 9000..9099)")
        seeds = TEST_SEEDS if a.final_test else (a.seeds or [2000, 2001])
        check_seeds(seeds, a.final_test)
        if a.inputs_dir:
            cx.stage_inputs(a.inputs_dir)
        client, info = cx.load_gguf_client(a.gguf_path)
        warm = cx.warm_up(client, cx.dummy_prompt())
        print(f"[x2-phase2] warm-up ms {[round(w['latency_ms']) for w in warm]}", flush=True)
        check_warmup(warm)
        res = run(a.out, a.drive_dir, seeds, client, KIND, a.modes, a.final_test, a.frozen, model_info=info,
                  extra={"warmup": warm, "environment": cx.environment_info()})
    except Exception:  # noqa: BLE001
        print(traceback.format_exc(), file=sys.stderr)
        print(json.dumps({"completed": False}))
        return 1
    print(json.dumps(res))
    return 0 if res["completed"] else 1


if __name__ == "__main__":
    sys.exit(main())
