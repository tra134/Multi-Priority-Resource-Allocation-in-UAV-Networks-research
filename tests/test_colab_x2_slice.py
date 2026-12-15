"""Colab T4 driver of the X2 dev slice (A-79 backend: Qwen2.5-3B NF4). Dev sanity check, not evidence. Written before
the code. No GPU and no model: mock clients, scratch directories only."""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
THR = ROOT / "results/r1_thresholds_2026-12-14/thresholds.json"
SEL = ROOT / "results/r1_select_rule_2026-12-14/selection.json"
M3 = [f"results/r1_m3_train_2026-12-14/seed{i}" for i in range(3)]
HAVE = THR.is_file() and SEL.is_file() and all((ROOT / c / "final.pt").is_file() for c in M3)


@pytest.fixture(scope="module")
def cx():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("colab_x2_slice", ROOT / "scripts" / "colab_x2_slice.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TimedMock:
    """complete() with a log like LocalQwenClient; counts calls."""

    def __init__(self, latency_s=0.4):
        self.latency, self.log, self.n = latency_s, [], 0

    def complete(self, prompt):
        self.n += 1
        self.log.append({"inference_latency_ms": self.latency * 1000, "error": None, "tokens_in": 100,
                         "tokens_out": 20})
        return '{"gamma_emg": 1.5, "reserved_subcarriers": [], "ttl_slots": 3, "source": "llm"}', self.latency


# ------------------------------------------------------------------------------------------------ ttl_hint option
def test_ttl_hint_default_is_arbiter_default(cx):
    from uavmec.agents.residual_m2 import LocalLLMArbiter

    assert cx.parse_args(["--out", "o", "--drive-dir", "d"]).ttl_hint == 3
    assert cx.TTL_HINT_DEFAULT == 3
    import inspect

    assert inspect.signature(LocalLLMArbiter.__init__).parameters["ttl_hint"].default == cx.TTL_HINT_DEFAULT


def test_ttl_hint_cli_override(cx):
    assert cx.parse_args(["--out", "o", "--drive-dir", "d", "--ttl-hint", "5"]).ttl_hint == 5
    with pytest.raises(SystemExit):
        cx.parse_args(["--out", "o", "--drive-dir", "d", "--ttl-hint", "0"])


def test_recording_arbiter_uses_explicit_ttl_hint(cx):
    from uavmec.agents import residual_m2 as r

    rs = sys.modules["r1_x2_slice"]
    arb = rs._arbiter_class()(TimedMock(), r.RuleArbiterV2(2.0, 0, 5), ttl_hint=3)
    assert arb.ttl_hint == 3
    assert rs._arbiter_class()(TimedMock(), r.RuleArbiterV2(2.0, 0, 5)).ttl_hint == 5  # GGUF dev slice unchanged (A-83)


# ------------------------------------------------------------------------------------------------ seed guard
@pytest.mark.parametrize("seeds", [["9000"], ["5000"], ["8099"], ["2100"], ["1999"], ["2001", "2000"]])
def test_driver_refuses_closed_seeds(cx, seeds, tmp_path):
    rc = cx.main(["--out", str(tmp_path / "o"), "--drive-dir", str(tmp_path / "d"), "--mock", "--seeds", *seeds])
    assert rc != 0 and not (tmp_path / "o").exists()


def test_driver_refuses_existing_out(cx, tmp_path):
    (tmp_path / "o").mkdir()
    rc = cx.main(["--out", str(tmp_path / "o"), "--drive-dir", str(tmp_path / "d"), "--mock", "--seeds", "2000"])
    assert rc != 0


def test_driver_refuses_more_than_ten_seeds(cx, tmp_path):
    rc = cx.main(["--out", str(tmp_path / "o"), "--drive-dir", str(tmp_path / "d"), "--mock",
                  "--seeds", *map(str, range(2000, 2011))])
    assert rc != 0


# ------------------------------------------------------------------------------------------------ warm-up
def test_warm_up_separate_from_log(cx):
    c = TimedMock(0.4)
    w = cx.warm_up(c, "DUMMY", n=3)
    assert c.n == 3 and len(w) == 3
    assert all({"latency_ms", "tokens_in", "tokens_out", "error"} <= set(x) for x in w)
    assert w[0]["latency_ms"] == pytest.approx(400.0)
    assert c.log == []  # warm-up never appears in the client log read by the arbiter or in calls statistics


def test_warm_up_syncs_around_each_call(cx):
    ev = []
    c = TimedMock()
    cx.warm_up(c, "DUMMY", n=2, sync=lambda: ev.append("s"))
    assert len(ev) >= 2 * 2  # before and after each throwaway generation


def test_warm_up_n_validated(cx):
    with pytest.raises(ValueError):
        cx.warm_up(TimedMock(), "D", n=0)


def test_qwen_client_syncs_inside_timing():
    """LocalQwenClient(sync=...) synchronises before the start and before the end of the timed region."""
    import torch

    from uavmec.agents.residual_m2 import LocalQwenClient

    ev = []

    class Tok:
        eos_token_id = 0

        def apply_chat_template(self, *a, **k):
            return torch.zeros((1, 5), dtype=torch.long)

        def decode(self, *a, **k):
            return "x"

    class Mod:
        device = torch.device("cpu")

        def generate(self, ids, **k):
            ev.append("gen")
            return torch.zeros((1, 9), dtype=torch.long)

    class Time:
        def perf_counter(self):
            ev.append("t")
            return float(len(ev))

    c = object.__new__(LocalQwenClient)
    c._time, c.tok, c.model, c.max_new_tokens, c.log = Time(), Tok(), Mod(), 64, []
    c.sync = lambda: ev.append("s")
    c.complete("p")
    assert ev == ["s", "t", "gen", "s", "t"]
    assert c.log[0]["tokens_in"] == 5 and c.log[0]["tokens_out"] == 4


# ------------------------------------------------------------------------------------------------ summary stats
def test_trigger_stats(cx):
    rs = sys.modules["r1_x2_slice"]
    df = pd.DataFrame([
        {"arm": "X2", "mode": "O1", "seed": 2000, "checkpoint": "a", "n_triggers": 4, "n_calls": 4, "n_fallbacks": 2},
        {"arm": "X2", "mode": "O1", "seed": 2001, "checkpoint": "a", "n_triggers": 0, "n_calls": 0, "n_fallbacks": 0},
        {"arm": "X1", "mode": "O1", "seed": 2000, "checkpoint": "a", "n_triggers": 9, "n_calls": 0, "n_fallbacks": 0}])
    recs = [{"cause": c} for c in ("ok", "ok", "discard_late", "invalid_json")]
    s = rs.trigger_stats(df, recs)
    assert s["n_episodes"] == 2 and s["n_triggers"] == 4 and s["n_triggers_per_episode"] == pytest.approx(2.0)
    assert s["answered_in_time"] == 3 and s["fraction_answered_in_time"] == pytest.approx(0.75)  # not late, no error
    assert s["fraction_ok"] == pytest.approx(0.5) and s["n_fallbacks"] == 2
    assert rs.trigger_stats(df.iloc[[1]], [])["fraction_answered_in_time"] is None  # no triggers: undefined


def test_environment_info_keys(cx):
    e = cx.environment_info()
    for k in ("torch", "transformers", "bitsandbytes", "gpu_name", "cuda"):
        assert k in e


def test_stage_inputs_copies_and_refuses_missing(cx, tmp_path):
    src, dst = tmp_path / "drive", tmp_path / "repo"
    for rel in cx.REQUIRED_INPUTS:
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text("x")
    cx.stage_inputs(src, dst)
    assert all((dst / rel).is_file() for rel in cx.REQUIRED_INPUTS)
    (src / cx.REQUIRED_INPUTS[0]).unlink()
    with pytest.raises(FileNotFoundError):
        cx.stage_inputs(src, tmp_path / "other")


# ------------------------------------------------------------------------------------------------ mock dry run
@pytest.mark.skipif(not HAVE, reason="needs M3' checkpoints and thresholds")
def test_mock_run_end_to_end(cx, tmp_path):
    out, drive = tmp_path / "o", tmp_path / "drive"
    rc = cx.main(["--out", str(out), "--drive-dir", str(drive), "--mock", "--seeds", "2000", "--modes", "O1",
                  "--ttl-hint", "4", "--checkpoints", M3[0]])
    assert rc == 0
    m = json.loads((out / "manifest.json").read_text())
    assert m["llm_client"] == "mock" and m["label"] == "dev sanity check, not evidence"
    assert m["ttl_hint"] == 4 and m["assumption_ids"] == ["A-79", "A-84"]
    assert len(m["warmup"]["latencies_ms"]) == 3 and m["warmup"]["n"] == 3
    assert m["model"]["name"] == "mock" and "environment" in m
    assert (out / "warmup.json").is_file()
    calls = [json.loads(x) for x in (out / "calls.jsonl").read_text().splitlines()]
    assert all("warmup" not in c for c in calls) and all("prompt" in c and "raw_output" in c for c in calls)
    s = json.loads((out / "summary.json").read_text())
    assert "x2_triggers" in s and s["label"] == "dev sanity check, not evidence"
    assert (drive / out.name / "manifest.json").is_file()  # mirrored
