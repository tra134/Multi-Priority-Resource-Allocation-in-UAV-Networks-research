"""X2 dev slice (M2 + M3' + M4'-LocalLLM, GGUF backend, A-83): dev sanity check, not evidence. Written before the code.

Seeds 2000-2099 only (validation). No model is loaded: a fake llama backend stands in. The integration test uses the
mock client on seed 2000 and writes to tmp_path.
"""

import importlib.util
import json
import math
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
THR = ROOT / "results/r1_thresholds_2026-12-14/thresholds.json"
SEL = ROOT / "results/r1_select_rule_2026-12-14/selection.json"
M3 = [f"results/r1_m3_train_2026-12-14/seed{i}" for i in range(3)]
HAVE = THR.is_file() and SEL.is_file() and all((ROOT / c / "final.pt").is_file() for c in M3)
GOOD = '{"gamma_emg": 1.5, "reserved_subcarriers": [], "ttl_slots": 3, "source": "llm"}'


@pytest.fixture(scope="module")
def xs():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("r1_x2_slice", ROOT / "scripts" / "r1_x2_slice.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeLlama:
    def __init__(self, outs=(GOOD,), fail=False):
        self.outs, self.fail, self.calls, self.resets = list(outs), fail, [], 0

    def reset(self):
        self.resets += 1

    def create_chat_completion(self, messages, temperature, max_tokens, **kw):
        self.calls.append({"messages": messages, "temperature": temperature, "max_tokens": max_tokens, **kw})
        if self.fail:
            raise RuntimeError("boom")
        txt = self.outs[(len(self.calls) - 1) % len(self.outs)]
        return {"choices": [{"message": {"content": txt}}], "usage": {"prompt_tokens": 400, "completion_tokens": 30}}


# ---------------------------------------------------------------------------------------------------- seed guard
@pytest.mark.parametrize("seeds", [[1000], [9000], [9099], [5000], [8099], [6000], [2000, 9000], [2100], [1999], []])
def test_seed_guard_refuses(xs, seeds):
    with pytest.raises(ValueError):
        xs.check_seeds(seeds)


@pytest.mark.parametrize("seeds", [[2000], list(range(2000, 2010)), [2000, 2099]])
def test_seed_guard_accepts_validation(xs, seeds):
    xs.check_seeds(seeds)


def test_seed_guard_needs_ascending_unique(xs):
    with pytest.raises(ValueError):
        xs.check_seeds([2001, 2000])
    with pytest.raises(ValueError):
        xs.check_seeds([2000, 2000])


def test_cli_slice_capped_at_ten_seeds(xs, tmp_path):
    with pytest.raises(ValueError):
        xs.run_slice(tmp_path / "o", list(range(2000, 2011)), ["O1"], client=object())


# ---------------------------------------------------------------------------------------------------- client
def test_client_interface_and_log(monkeypatch):
    from uavmec.control.local_gguf import LocalGGUFClient

    t = iter([10.0, 10.25])
    fake = FakeLlama()
    c = LocalGGUFClient(llama=fake, clock=lambda: next(t))
    text, lat = c.complete("PROMPT")
    assert text == GOOD and lat == pytest.approx(0.25)
    call = fake.calls[0]
    assert call["temperature"] == 0.0 and call["max_tokens"] == 64
    assert call["messages"] == [{"role": "user", "content": "PROMPT"}]
    assert fake.resets == 1  # no prefix reuse between calls: latency is state-free
    rec = c.log[0]
    assert {"prompt", "text", "inference_latency_ms", "error", "tokens_in", "tokens_out"} <= set(rec)
    assert rec["prompt"] == "PROMPT" and rec["text"] == GOOD and rec["error"] is None
    assert rec["inference_latency_ms"] == pytest.approx(250.0) and rec["tokens_in"] == 400 and rec["tokens_out"] == 30


def test_client_failure_returns_empty_and_logs():
    from uavmec.control.local_gguf import LocalGGUFClient

    c = LocalGGUFClient(llama=FakeLlama(fail=True))
    text, lat = c.complete("P")
    assert text == "" and lat >= 0
    assert c.log[0]["error"] == "RuntimeError" and c.log[0]["prompt"] == "P"


def test_client_needs_model_or_backend():
    from uavmec.control.local_gguf import LocalGGUFClient

    with pytest.raises(ValueError):
        LocalGGUFClient()


# ---------------------------------------------------------------------------------------------------- causes, stats
@pytest.mark.parametrize(("text", "lat", "err", "cause", "jv"), [
    (GOOD, 0.5, None, "ok", True),
    (GOOD, 2.0, None, "ok", True),  # exactly 2 slots is not late
    (GOOD, 2.01, None, "discard_late", True),
    ("not json", 0.5, None, "invalid_json", False),
    ("not json", 3.0, None, "discard_late", False),  # lateness decides first, as in the runtime
    ('{"gamma_emg": 9}', 0.5, None, "invalid_json", True),  # JSON but fails the schema
    ("[1, 2]", 0.5, None, "invalid_json", False),
    ("", 0.1, "RuntimeError", "error", False),
])
def test_classify_call(xs, text, lat, err, cause, jv):
    assert xs.classify_call(text, lat, err, 8) == (cause, jv)


def test_call_stats(xs):
    recs = [{"cause": "ok", "json_valid": True, "inference_latency_ms": 1000.0, "tokens_in": 10, "tokens_out": 2},
            {"cause": "discard_late", "json_valid": True, "inference_latency_ms": 3000.0, "tokens_in": 10, "tokens_out": 2},
            {"cause": "invalid_json", "json_valid": False, "inference_latency_ms": 500.0, "tokens_in": 10, "tokens_out": 2},
            {"cause": "error", "json_valid": False, "inference_latency_ms": 100.0, "tokens_in": 0, "tokens_out": 0}]
    s = xs.call_stats(recs)
    assert s["n_calls"] == 4
    assert s["parse_rate"] == pytest.approx(2 / 4)  # valid JSON / calls
    assert s["late_fraction"] == pytest.approx(1 / 4)
    assert s["infrastructure_fraction"] == pytest.approx(1 / 4)
    assert s["latency_ms"]["mean"] == pytest.approx(1150.0)
    assert s["latency_ms"]["median"] == pytest.approx(750.0)
    assert s["latency_ms"]["max"] == 3000.0
    assert s["latency_ms"]["p90"] == pytest.approx(2400.0)
    assert xs.call_stats([])["n_calls"] == 0


def test_recording_arbiter_log_schema(xs):
    import f3_test as f3

    from uavmec.agents import residual_m2 as r
    from uavmec.control.arbiter import arbiter_summary
    from uavmec.control.local_gguf import LocalGGUFClient
    from uavmec.control.m4 import TriggerStats

    env = f3.make_env("O1")
    env.reset(seed=2000)
    summary = arbiter_summary(env, [], 0.0)
    c = LocalGGUFClient(llama=FakeLlama(), clock=iter([0.0, 3.0]).__next__)
    arb = xs.RecordingArbiter(c, r.RuleArbiterV2(2.0, 0, 5), ctx={"mode": "O1", "checkpoint": "ck", "seed": 2000})
    out = arb.decide(summary, TriggerStats(0.1, 0.2, 3))
    assert out == (GOOD, 3.0)
    rec = arb.records[0]
    for k in ("mode", "checkpoint", "seed", "slot", "prompt", "raw_output", "cause", "json_valid", "directive",
              "inference_latency_ms", "tokens_in", "tokens_out", "L_slots", "error"):
        assert k in rec
    assert rec["cause"] == "discard_late" and rec["L_slots"] == 3 and rec["raw_output"] == GOOD
    assert rec["directive"] is None  # a late answer is discarded: no directive taken from it
    assert rec["prompt"].startswith("ROLE")


# ---------------------------------------------------------------------------------------------------- differences
def test_oodwindow_diffs(xs):
    rows = []
    for mode in ("O1", "O2"):
        for seed in (2000, 2001):
            for arm, v in (("M2+M3'", 0.5), ("M2+M3'+M4'-Rule", 0.6), ("X1", 0.6), ("X2", 0.7)):
                for ck in ("a", "b"):
                    rows.append({"arm": arm, "mode": mode, "checkpoint": ck, "seed": seed, "window_success_E": v})
    d = xs.window_diffs(pd.DataFrame(rows))
    assert d["X2-arm6"]["pooled"]["mean_diff"] == pytest.approx(0.1)
    assert d["X2-arm5"]["pooled"]["mean_diff"] == pytest.approx(0.2)
    assert d["X2-arm6"]["O1"]["n"] == 2
    assert "p" not in json.dumps(d).replace("pooled", "")  # descriptive only: no p value, CI or threshold


def test_window_diffs_skips_nan(xs):
    rows = [{"arm": a, "mode": "O1", "checkpoint": "a", "seed": s, "window_success_E": v}
            for s, vs in ((2000, (0.5, 0.6, 0.7)), (2001, (math.nan, 0.6, 0.7)))
            for a, v in zip(("M2+M3'", "M2+M3'+M4'-Rule", "X2"), vs, strict=True)]
    d = xs.window_diffs(pd.DataFrame(rows))
    assert d["X2-arm5"]["O1"]["n"] == 1


# ---------------------------------------------------------------------------------------------------- integration
@pytest.mark.skipif(not HAVE, reason="needs M3' checkpoints and thresholds")
def test_mock_run_writes_all_artifacts(xs, tmp_path):
    from uavmec.agents.residual_m2 import MockLocalLLMClient

    out = tmp_path / "o"
    res = xs.run_slice(out, [2000], ["O1"], client=MockLocalLLMClient(latency_s=0.5), client_kind="mock",
                       checkpoints=M3[:1])
    assert res["completed"]
    m = json.loads((out / "manifest.json").read_text())
    assert m["llm_client"] == "mock" and m["label"] == "dev sanity check, not evidence" and m["A_id"] == "A-83"
    assert m["seeds"] == [2000] and m["completed"] is True
    # label fix (TE-201): A_ids is the list actually used (default GGUF CPU run: ["A-83"]); A_id is its joined string
    assert m["A_ids"] == m["assumption_ids"] == ["A-83"]
    sm = json.loads((out / "summary.json").read_text())
    assert sm["A_ids"] == ["A-83"] and sm["A_id"] == "A-83"
    df = pd.read_csv(out / "per_episode.csv")
    assert set(df["arm"]) == {"M2+M3'", "M2+M3'+M4'-Rule", "X1", "X2"} and len(df) == 4
    for c in ("ws", "success_E", "window_success_E", "window_n_E", "violations", "cap_violations", "reserved_violations",
              "gamma_violations", "n_triggers", "n_calls", "n_fallbacks"):
        assert c in df.columns
    assert (out / "calls.jsonl").is_file() and (out / "summary.json").is_file()
    with pytest.raises(FileExistsError):
        xs.run_slice(out, [2000], ["O1"], client=MockLocalLLMClient(), client_kind="mock", checkpoints=M3[:1])


@pytest.mark.skipif(not HAVE, reason="needs M3' checkpoints and thresholds")
def test_label_follows_assumption_ids_argument(xs, tmp_path):
    """summary.json and manifest.json labels come from the assumption_ids argument, not a hard-coded A-83.
    A_ids is the list; A_id is kept for old readers as the ids joined with '+'."""
    from uavmec.agents.residual_m2 import MockLocalLLMClient

    out = tmp_path / "o"
    xs.run_slice(out, [2000], ["O1"], client=MockLocalLLMClient(latency_s=0.5), client_kind="mock",
                 checkpoints=M3[:1], assumption_ids=["A-84", "A-85"])
    for f in ("manifest.json", "summary.json"):
        d = json.loads((out / f).read_text())
        assert d["A_ids"] == ["A-84", "A-85"] and d["A_id"] == "A-84+A-85", f
    assert json.loads((out / "manifest.json").read_text())["assumption_ids"] == ["A-84", "A-85"]


# ---------------------------------------------------------------------------------------------------- n_gpu_layers (A-85)
def _fake_llama_cpp(monkeypatch, offload=True):
    import sys
    import types

    seen = {}

    class Llama(FakeLlama):
        def __init__(self, **kw):
            super().__init__()
            seen.update(kw)

    mod = types.ModuleType("llama_cpp")
    mod.Llama, mod.__version__ = Llama, "9.9.9"
    mod.llama_supports_gpu_offload = lambda: offload
    monkeypatch.setitem(sys.modules, "llama_cpp", mod)
    return seen


def test_gguf_client_n_gpu_layers_default_zero_and_passed(monkeypatch):
    from uavmec.control.local_gguf import LocalGGUFClient

    seen = _fake_llama_cpp(monkeypatch)
    c = LocalGGUFClient(model_path="x.gguf")
    assert seen["n_gpu_layers"] == 0 and c.n_gpu_layers == 0  # CPU behaviour unchanged
    c = LocalGGUFClient(model_path="x.gguf", n_gpu_layers=-1)
    assert seen["n_gpu_layers"] == -1 and c.n_gpu_layers == -1
    assert c.info()["n_gpu_layers"] == -1 and c.info()["llama_cpp_version"] == "9.9.9"
    assert not hasattr(c, "sync")  # llama.cpp calls are synchronous: no sync hook (A-85)


def test_gguf_client_info_with_injected_llama():
    from uavmec.control.local_gguf import LocalGGUFClient

    c = LocalGGUFClient(llama=FakeLlama(), n_gpu_layers=-1)
    assert c.info()["n_gpu_layers"] == -1 and "llama_cpp_version" in c.info()
