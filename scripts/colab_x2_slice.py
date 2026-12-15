"""Colab T4 driver of the X2 dev slice (M2 + M3' + M4'-LocalLLM): DEV SANITY CHECK, NOT EVIDENCE.

Same slice as scripts/r1_x2_slice.py (validation seeds 2000-2009 only, modes O1-O3, arms 5, 6, X1, X2, frozen config 9,
timeout_slots 2 = O-29, same seed guard, never overwrites an output folder), but X2 runs on the A-79 backend:
Qwen2.5-3B-Instruct, 4-bit NF4 (bitsandbytes), transformers, greedy, max_new_tokens 64, JSON only, on the Colab T4.
Before any measured call the GPU is warmed up with 3 untimed throwaway generations on a fixed dummy prompt (same
length class as the real prompt); their latencies go to the manifest and warmup.json, never into calls.jsonl or the
statistics. Latency is measured with torch.cuda.synchronize before the clock starts and after generate. ttl_hint is an
explicit option (--ttl-hint, default 3 = the LocalLLMArbiter default; the spec text of A-79/O-29 is silent, A-83 fixed
5 for the GGUF dev slice only) and is written to the manifest.

Backend --backend gguf_cuda (A-85): llama.cpp built with CUDA, the A-83 GGUF (sha256 verified, CUDA offload required),
n_gpu_layers -1, n_ctx 2048, greedy, max_new_tokens 64; default nf4 is unchanged.

Local and Drive folders are created first; progress is printed early and flushed; the output folder is mirrored to
Drive at the end (also after a failure). Required inputs (gitignored results, uploaded to Drive by the HUMAN) are
copied from --inputs-dir into the repository checkout; see REQUIRED_INPUTS.

Colab cells (after clone + checkout + pip installs, see the usage block in the report):
  from google.colab import drive; drive.mount('/content/drive')
  !python scripts/colab_x2_slice.py --out /content/x2_slice_dev_2026-12-15 \\
      --drive-dir /content/drive/MyDrive/uavmec_r1/x2_slice --inputs-dir /content/drive/MyDrive/uavmec_r1/inputs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import r1_x2_slice as rs

A_IDS = ["A-79", "A-84"]  # A-84: ttl_hint 3 and the on-time metrics
A_IDS_GGUF = ["A-84", "A-85"]  # A-85: llama.cpp CUDA GGUF backend
GGUF_SHA256 = "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"  # the A-83 file
GGUF_URL = "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf"
ON_TIME_MIN = 0.8  # pre-registered check (A-85), reported, not a gate that stops the run
TTL_HINT_DEFAULT = 3  # = LocalLLMArbiter default; the spec is silent on X2's hint (open question for the HUMAN)
MODEL = "Qwen/Qwen2.5-3B-Instruct"
WARMUP_N = 3
REQUIRED_INPUTS = (*(f"{c}/final.pt" for c in rs.M3_RUNS), *(f"{c}/manifest.json" for c in rs.M3_RUNS),
                   "results/r1_thresholds_2026-12-14/thresholds.json", "results/r1_select_rule_2026-12-14/selection.json",
                   "results/r1_frozen_2026-12-14/frozen.json")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="X2 dev slice on Colab T4 (dev sanity check, not evidence)")
    ap.add_argument("--out", required=True, help="new local output directory (never overwritten)")
    ap.add_argument("--drive-dir", required=True, help="Drive folder; the output is mirrored to <drive-dir>/<out name>")
    ap.add_argument("--inputs-dir", default=None, help="Drive folder holding REQUIRED_INPUTS under the same relative paths")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(2000, 2010)))
    ap.add_argument("--modes", nargs="+", default=list(rs.MODES), choices=rs.MODES)
    ap.add_argument("--checkpoints", nargs="+", default=list(rs.M3_RUNS))
    ap.add_argument("--ttl-hint", type=int, default=TTL_HINT_DEFAULT, help="suggested ttl in the prompt (default 3)")
    ap.add_argument("--warmup-n", type=int, default=WARMUP_N)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--backend", choices=("nf4", "gguf_cuda"), default="nf4",
                    help="nf4 = A-79 bitsandbytes (default); gguf_cuda = A-85 llama.cpp CUDA, Qwen2.5-3B Q4_K_M")
    ap.add_argument("--gguf-path", default=None, help="GGUF file (required for gguf_cuda; sha256 verified)")
    ap.add_argument("--mock", action="store_true", help="MockLocalLLMClient, no GPU (pipeline check only, never evidence)")
    a = ap.parse_args(argv)
    if a.ttl_hint < 1:
        ap.error("--ttl-hint must be >= 1")
    if a.backend == "gguf_cuda":
        if not a.gguf_path:
            ap.error("--gguf-path is required for --backend gguf_cuda")
        if a.mock:
            ap.error("--mock cannot be combined with --backend gguf_cuda")
    elif a.gguf_path:
        ap.error("--gguf-path only applies to --backend gguf_cuda")
    return a


def load_gguf_client(path, n_gpu_layers=-1):
    """A-85: verify the GGUF sha256, require CUDA offload (a CPU fallback would void the point), load all layers on the
    GPU. Returns (client, model_info). Refuses with ValueError / FileNotFoundError / RuntimeError."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")
    got = _sha(path)
    if got != GGUF_SHA256:
        raise ValueError(f"GGUF sha256 mismatch: {got} != {GGUF_SHA256}")
    import torch  # noqa: F401 (P-068: torch must load its own NCCL before a CUDA llama_cpp pulls in the system one)
    import llama_cpp  # isort: skip

    if not bool(llama_cpp.llama_supports_gpu_offload()):
        raise RuntimeError("llama-cpp-python has no GPU offload (not built with CUDA); refusing a CPU fallback")
    from uavmec.control.local_gguf import LocalGGUFClient

    client = LocalGGUFClient(model_path=path, n_ctx=2048, n_gpu_layers=n_gpu_layers)  # max_new_tokens 64, greedy
    info = {"name": "Qwen2.5-3B-Instruct", "backend": "gguf_cuda", "quantisation": "GGUF Q4_K_M (llama.cpp)",
            "gguf_path": str(path), "gguf_sha256": got, "gguf_source_url": GGUF_URL, "n_ctx": 2048,
            "decoding": "greedy, max_new_tokens 64", "cuda_offload_active": True, **client.info()}
    return client, info


def on_time_check(summary) -> dict:
    """Pre-registered check (A-85): on_time_rate = fraction_answered_in_time of the X2 triggers must be > 0.8."""
    v = (summary.get("x2_triggers") or {}).get("fraction_answered_in_time")
    if v is None:
        return {"on_time_rate": None, "threshold": ON_TIME_MIN, "passes": None,
                "line": f"on_time_rate undefined (no X2 trigger): check on_time_rate > {ON_TIME_MIN} cannot be evaluated"}
    ok = v > ON_TIME_MIN
    return {"on_time_rate": v, "threshold": ON_TIME_MIN, "passes": ok,
            "line": f"on_time_rate = {v:.4f}; on_time_rate > {ON_TIME_MIN}: {'YES' if ok else 'NO'} (pre-registered check, not a gate)"}


def stage_inputs(inputs_dir, root=ROOT) -> list[str]:
    """Copy REQUIRED_INPUTS from inputs_dir into root (same relative paths). Checks all before copying anything."""
    src, root = Path(inputs_dir), Path(root)
    miss = [r for r in REQUIRED_INPUTS if not (src / r).is_file()]
    if miss:
        raise FileNotFoundError(f"missing in {src}: {miss}")
    done = []
    for r in REQUIRED_INPUTS:
        (root / r).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / r, root / r)
        done.append(r)
    return done


def warm_up(client, prompt, n=WARMUP_N, sync=None) -> list[dict]:
    """n untimed-for-statistics throwaway generations; returns their latencies. The client log is emptied afterwards
    so that warm-up never reaches the arbiter records or calls statistics."""
    if n < 1:
        raise ValueError("warm-up needs at least one generation")
    sync = sync or (lambda: None)
    out = []
    for _ in range(int(n)):
        sync()
        _text, lat = client.complete(prompt)
        sync()
        c = client.log[-1] if getattr(client, "log", None) else {}
        out.append({"latency_ms": float(c.get("inference_latency_ms", 1000.0 * lat)), "tokens_in": c.get("tokens_in"),
                    "tokens_out": c.get("tokens_out"), "error": c.get("error")})
    if getattr(client, "log", None) is not None:
        client.log.clear()
    return out


def dummy_prompt() -> str:
    """Fixed throwaway prompt of the real length class: the real template on the slot-0 state of validation seed 2000
    (O1) with fixed trigger statistics and the config-9 reference. No result is read from it."""
    import f3_test as f3

    from uavmec.agents import residual_m2 as r
    from uavmec.control.arbiter import arbiter_summary
    from uavmec.control.m4 import TriggerStats

    env = f3.make_env("O1")
    env.reset(seed=rs.VAL[0])
    rule = r.RuleArbiterV2(*rs.CONFIG9)
    summary = arbiter_summary(env, [], 0.0)
    return r.build_m4v2_prompt(summary, TriggerStats(0.1, 0.2, 3), rule.decide(summary), TTL_HINT_DEFAULT)


def environment_info() -> dict:
    import importlib.metadata as md

    import torch

    def ver(pkg):
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return None

    cuda = bool(torch.cuda.is_available())
    return {"torch": torch.__version__, "transformers": ver("transformers"), "bitsandbytes": ver("bitsandbytes"),
            "accelerate": ver("accelerate"), "python": sys.version.split()[0], "cuda": cuda,
            "cuda_version": torch.version.cuda, "gpu_name": torch.cuda.get_device_name(0) if cuda else None}


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def model_identity(client) -> dict:
    """HF revision and sha256 of the weight files of the loaded model, when obtainable (else null, never guessed)."""
    info = {"hf_revision": None, "weight_files_sha256": None}
    try:
        info["hf_revision"] = getattr(client.model.config, "_commit_hash", None)
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(client.model_name, local_files_only=True))
        info["weight_files_sha256"] = {f.name: _sha(f) for f in sorted(snap.glob("*.safetensors"))}
    except Exception as e:  # noqa: BLE001 (identity is best effort; the failure is recorded)
        info["identity_error"] = type(e).__name__
    return info


def mirror_dir(src, dst) -> None:
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in Path(src).iterdir():
        if f.is_file():
            shutil.copy2(f, dst / f.name)


def main(argv=None) -> int:
    a = parse_args(argv)
    out, drive = Path(a.out), Path(a.drive_dir)
    try:
        rs.check_seeds(a.seeds)
        if len(a.seeds) > rs.MAX_SEEDS:
            raise ValueError(f"the dev slice is at most {rs.MAX_SEEDS} seeds")
        if out.exists():
            raise FileExistsError(f"output directory exists: {out}")
        drive.mkdir(parents=True, exist_ok=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"[x2-colab] {rs.LABEL}; seeds {a.seeds} modes {a.modes} ttl_hint {a.ttl_hint}", flush=True)
        if a.inputs_dir:
            print(f"[x2-colab] staged {len(stage_inputs(a.inputs_dir))} input files", flush=True)
        gguf = None
        if a.backend == "gguf_cuda":  # A-85: refuse (sha256, no offload) before any output exists
            gguf = load_gguf_client(a.gguf_path)
        env_info = environment_info()
        if gguf:
            client, info = gguf
            kind, sync = "real_local_gpu_gguf", None
        elif a.mock:
            from uavmec.agents.residual_m2 import MockLocalLLMClient

            client, kind, sync = MockLocalLLMClient(latency_s=0.5), "mock", None
            info = {"name": "mock", "quantisation": None}
            client.log = []
        else:
            import torch

            from uavmec.agents.residual_m2 import LocalQwenClient

            if not torch.cuda.is_available():
                raise RuntimeError("no CUDA device: this driver is for the Colab T4")
            sync = torch.cuda.synchronize
            print(f"[x2-colab] loading {a.model} (NF4) on {env_info['gpu_name']}", flush=True)
            client, kind = LocalQwenClient(a.model, sync=sync), "real_local_gpu"
            info = {"name": a.model, "quantisation": "bitsandbytes NF4 4-bit, compute dtype float16",
                    "decoding": "greedy, max_new_tokens 64", **model_identity(client)}
        print(f"[x2-colab] warm-up: {a.warmup_n} throwaway generations", flush=True)
        wl = warm_up(client, dummy_prompt(), a.warmup_n, sync)
        warm = {"n": len(wl), "latencies_ms": [w["latency_ms"] for w in wl], "details": wl,
                "note": "untimed throwaway generations, excluded from calls.jsonl and all statistics"}
        print(f"[x2-colab] warm-up latencies ms {warm['latencies_ms']}", flush=True)
        extra = {"backend": a.backend, "warmup": warm, "environment": env_info, "llm_client_type": kind}
        res = rs.run_slice(out, a.seeds, a.modes, client, kind, checkpoints=tuple(a.checkpoints), model_info=info,
                           ttl_hint=a.ttl_hint, manifest_extra=extra, assumption_ids=A_IDS_GGUF if gguf else A_IDS)  # A-85 backend branch
        (out / "warmup.json").write_text(json.dumps(warm, indent=2))
        print(f"[x2-colab] done {res}", flush=True)
        if res["completed"]:
            chk = on_time_check(json.loads((out / "summary.json").read_text()))
            (out / "on_time_check.json").write_text(json.dumps(chk, indent=2))
            print(f"[x2-colab] {chk['line']}", flush=True)
    except Exception:  # noqa: BLE001
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        if out.exists():
            mirror_dir(out, drive / out.name)
        return 1
    mirror_dir(out, drive / out.name)
    print(f"[x2-colab] mirrored to {drive / out.name}", flush=True)
    return 0 if res["completed"] else 1


if __name__ == "__main__":
    sys.exit(main())
