"""Spec 19.7c (d), (e), (g), A-67 (tests first, design v2): per-slot `fallback_reason`, the cause mapping, the exact
"not measured" fraction, and the `run_id` / `global_call_index` fields of the M4 slot records. Mock / fake only.

m4.py is pinned by sha256 in the frozen thresholds record (P-056) and must stay byte-identical to git HEAD. So the
logging lives in a NEW module, src/uavmec/control/a2_log.py (A-67), which imports from m4 only:
  fallback_reason(cause) -> str
      pure map: None/"ok" -> "none"; "infra_429" -> "rate_limit_429"; "budget_cap" -> "quota_exhausted";
      "infra_timeout"/"infra_other"/"discard"/"invalid_json" -> "timeout_or_error"; anything else -> ValueError.
  infra_fraction(log_entries) -> float | None
      numerator = entries whose failure_cause(entry) is infra_*; denominator = entries with cached == False and
      error != "budget_cap". None when the denominator is 0.
  not_measured(log_entries) -> bool          # fraction is not None and fraction > 0.5 (strict)
  class CallIndex: shared counter, `.count` (starts 0), `.next()` returns the current count and increments.
  class IndexedClient(client, call_index, run_id): transparent wrapper (delegates every attribute, e.g. `.log`; same
      return values and exceptions). Per complete() call it appends {"run_id", "global_call_index"} to `.records`:
      global_call_index = call_index.next() if an HTTP request was sent, None for a refusal (budget_cap: BudgetRefusal
      result or a client log entry with error "budget_cap"). A client without a log (MockLLMClient): every call is sent.
  annotate_slots(slot_records, indexed_client, run_id) -> list of NEW dicts (inputs not mutated): each slot gets
      run_id, fallback_reason(cause) ("none" for slots without a call) and global_call_index (the k-th calling slot,
      i.e. fired, gets the k-th wrapper record; other slots None). ValueError if the number of calling slots differs
      from the number of wrapper records.
m4.run_m4_episodes keeps its HEAD signature (no run_id / call_index parameter); this is guarded below.
"""

import copy
import inspect
import math

import pytest
from test_m4_runner import ALWAYS, RULE, SEEDS, causes, fake_client, setup

from uavmec.control import a2_log, m4
from uavmec.control.arbiter import MockLLMClient
from uavmec.control.llm_client import OpenAICompatClient
from uavmec.control.m4 import M4LLMArbiter, run_m4_episodes

REF = RULE.decide({"n_subcarriers": 4})
MAPPING = {"ok": "none", "infra_429": "rate_limit_429", "budget_cap": "quota_exhausted",
           "infra_timeout": "timeout_or_error", "infra_other": "timeout_or_error", "discard": "timeout_or_error",
           "invalid_json": "timeout_or_error"}


# ------------------------------------------------------------------------------------------------ 1. mapping
@pytest.mark.parametrize("cause,want", list(MAPPING.items()))
def test_fallback_reason_mapping(cause, want):
    assert a2_log.fallback_reason(cause) == want


def test_fallback_reason_no_call_is_none_label():
    assert a2_log.fallback_reason(None) == "none"


@pytest.mark.parametrize("bad", ["infra_402", "OK", "", "429", 3])
def test_fallback_reason_unknown_cause_raises(bad):
    with pytest.raises(ValueError):
        a2_log.fallback_reason(bad)


def test_fallback_reason_labels_are_the_four_of_the_spec():
    assert set(MAPPING.values()) | {a2_log.fallback_reason(None)} == {"none", "rate_limit_429", "quota_exhausted",
                                                                  "timeout_or_error"}


# ------------------------------------------------------------------------------------------------ 2. fraction
def rec(error=None, status=None, lat_ms=100.0, cached=False):
    return {"error": error, "http_status": status, "inference_latency_ms": lat_ms, "cached": cached}


def test_infra_fraction_numerator_and_denominator():
    log = [rec(), rec(lat_ms=1500.0),  # ok, discard (not infra, in denominator)
           rec("OSError", 429), rec("TimeoutError"), rec("RuntimeError"),  # three infra
           rec("budget_cap", lat_ms=0.0),  # refused: in neither
           rec(cached=True)]  # cached: in neither
    assert a2_log.infra_fraction(log) == pytest.approx(3 / 5)


def test_infra_fraction_discard_and_budget_cap_are_not_infrastructure():
    log = [rec(lat_ms=2000.0), rec("budget_cap", lat_ms=0.0), rec()]
    assert a2_log.infra_fraction(log) == 0.0


def test_infra_fraction_empty_denominator_returns_none():
    assert a2_log.infra_fraction([]) is None
    assert a2_log.infra_fraction([rec("budget_cap", lat_ms=0.0), rec(cached=True)]) is None


def test_not_measured_is_strictly_above_half():
    half = [rec("OSError", 429), rec()]
    assert a2_log.infra_fraction(half) == 0.5 and a2_log.not_measured(half) is False
    assert a2_log.not_measured(half + [rec("TimeoutError")]) is True  # 2/3
    assert a2_log.not_measured([]) is False


# ------------------------------------------------------------------------------------------------ 3. slot records
def client_429():
    exc = OSError("429")
    exc.response = type("R", (), {"status_code": 429})()

    def tr(url, headers, payload, timeout):
        raise exc

    clk = iter(x * 0.1 for x in range(10**6))
    return OpenAICompatClient("https://example.invalid/v1", "k", "m", transport=tr, clock=lambda: next(clk),
                              sleep=lambda s: None)


def run_with(client, seeds=SEEDS[:1], ci=None, run_id="r0", wrap=True):
    """Returns (rows, raw slots, annotated slots, wrapper, call_index)."""
    ci = a2_log.CallIndex() if ci is None else ci
    wrapped = a2_log.IndexedClient(client, ci, run_id) if wrap else client
    e, lrn = setup()
    arb = M4LLMArbiter(wrapped, RULE, ttl_hint=2, reference=REF)
    rows, raw = run_m4_episodes(e, lrn, seeds, ALWAYS, arb, RULE)
    ann = a2_log.annotate_slots(raw, wrapped, run_id) if wrap else None
    return rows, raw, ann, wrapped, ci


def reasons(slots):
    return {s["fallback_reason"] for s in slots if s["fired"]}


def test_success_slots_are_none_and_non_trigger_slots_are_none():
    _r, _raw, slots, _w, _ci = run_with(MockLLMClient(0.4))
    assert set(causes(slots)) == {"ok"} and reasons(slots) == {"none"}
    assert all(s["fallback_reason"] == "none" for s in slots if not s["fired"])  # spec: no call -> none


def test_injected_429_gives_rate_limit_429_and_cause_is_kept():
    _r, _raw, slots, _w, _ci = run_with(client_429())
    assert set(causes(slots)) == {"infra_429"} and reasons(slots) == {"rate_limit_429"}


def test_budget_refusal_gives_quota_exhausted(tmp_path):
    client, _T = fake_client(0, tmp_path)
    _r, _raw, slots, _w, _ci = run_with(client)
    assert set(causes(slots)) == {"budget_cap"} and reasons(slots) == {"quota_exhausted"}


def test_discard_gives_timeout_or_error():
    _r, _raw, slots, _w, _ci = run_with(MockLLMClient(1.001))
    assert set(causes(slots)) == {"discard"} and reasons(slots) == {"timeout_or_error"}


def test_invalid_json_gives_timeout_or_error():
    _r, _raw, slots, _w, _ci = run_with(MockLLMClient(0.4, invalid_rate=1.0))
    assert set(causes(slots)) == {"invalid_json"} and reasons(slots) == {"timeout_or_error"}


def test_fallback_reason_is_the_function_of_cause_on_every_slot(tmp_path):
    client, _T = fake_client(2, tmp_path)  # two answered calls then refusals
    _r, _raw, slots, _w, _ci = run_with(client, seeds=SEEDS[:2])
    assert {s["cause"] for s in slots} >= {None, "ok", "budget_cap"}
    assert all(s["fallback_reason"] == a2_log.fallback_reason(s["cause"]) for s in slots)


# ------------------------------------------------------------------------------------------------ 4. run_id, index
def test_run_id_is_stored_on_every_slot():
    _r, _raw, slots, _w, _ci = run_with(MockLLMClient(0.4), run_id=("ckpt1", "O2"))
    assert all(s["run_id"] == ("ckpt1", "O2") for s in slots)


def test_global_call_index_counts_requests_in_order():
    ci = a2_log.CallIndex()
    assert ci.count == 0 and ci.next() == 0 and ci.next() == 1 and ci.count == 2
    ci = a2_log.CallIndex()
    _r, _raw, slots, w, _ci = run_with(MockLLMClient(0.4), ci=ci)
    idx = [s["global_call_index"] for s in slots if s["fired"]]
    assert idx == list(range(len(idx))) and len(idx) > 1 and ci.count == len(idx) == len(w.records)
    assert all(s["global_call_index"] is None for s in slots if not s["fired"])


def test_global_call_index_is_shared_across_runs():
    ci = a2_log.CallIndex()
    run_with(MockLLMClient(0.4), ci=ci, run_id="a")
    n_a = ci.count
    _r, _raw, b, _w, _ci = run_with(MockLLMClient(0.4), ci=ci, run_id="b")
    ib = [s["global_call_index"] for s in b if s["fired"]]
    assert ib[0] == n_a and ib == list(range(n_a, n_a + len(ib))) and ci.count == n_a + len(ib)
    assert all(s["run_id"] == "b" for s in b)


def test_failed_requests_count_but_refusals_do_not(tmp_path):
    _r, _raw, slots, _w, ci = run_with(client_429())  # a 429 is a request actually sent
    n = sum(s["fired"] for s in slots)
    assert [s["global_call_index"] for s in slots if s["fired"]] == list(range(n)) and ci.count == n
    client, T = fake_client(2, tmp_path)
    _r, _raw, slots, _w, ci2 = run_with(client, seeds=SEEDS[:2])
    fired = [s for s in slots if s["fired"]]
    assert T.calls == 2 and ci2.count == 2
    assert [s["global_call_index"] for s in fired if s["cause"] != "budget_cap"] == [0, 1]
    assert all(s["global_call_index"] is None for s in fired if s["cause"] == "budget_cap")


# ------------------------------------------------------------------------------------------------ 5. wrapper, guards
def _same(a, b):
    """Strict equality, except that two float NaNs count as equal (NaN != NaN, e.g. window_success_E with no E window)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def test_wrapper_is_transparent_for_episode_metrics(tmp_path):
    rows_w, raw_w, _a, _w, _ci = run_with(MockLLMClient(0.4))
    rows_p, raw_p, _a2, _w2, _ci2 = run_with(MockLLMClient(0.4), wrap=False)
    assert _same(rows_w, rows_p) and _same(raw_w, raw_p)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    c1, _T = fake_client(2, tmp_path / "a")
    c2, _T = fake_client(2, tmp_path / "b")
    rows_w, raw_w, _a, w, _ci = run_with(c1, seeds=SEEDS[:2])
    rows_p, raw_p, _a2, _w2, _ci2 = run_with(c2, seeds=SEEDS[:2], wrap=False)
    assert _same(rows_w, rows_p) and _same(raw_w, raw_p)
    assert w.log is c1.log  # attributes are delegated


def test_wrapper_returns_same_values_and_exceptions():
    ci = a2_log.CallIndex()
    w = a2_log.IndexedClient(MockLLMClient(0.4), ci, "x")
    assert w.complete("p") == MockLLMClient(0.4).complete("p")

    class Boom:
        def complete(self, prompt):
            raise RuntimeError("boom")

    wb = a2_log.IndexedClient(Boom(), ci, "x")
    with pytest.raises(RuntimeError, match="boom"):
        wb.complete("p")


def test_annotate_does_not_mutate_input():
    _r, raw, ann, w, _ci = run_with(MockLLMClient(0.4))
    before = copy.deepcopy(raw)
    out = a2_log.annotate_slots(raw, w, "r0")
    assert raw == before and out is not raw and all("run_id" not in s for s in raw)
    assert out == ann and all(o is not r for o, r in zip(out, raw))


def test_annotate_count_mismatch_raises():
    _r, raw, _ann, w, _ci = run_with(MockLLMClient(0.4))
    w.records.pop()
    with pytest.raises(ValueError):
        a2_log.annotate_slots(raw, w, "r0")
    w.records.extend([{"run_id": "r0", "global_call_index": 99}] * 2)
    with pytest.raises(ValueError):
        a2_log.annotate_slots(raw, w, "r0")


def test_m4_run_signature_is_frozen_head():
    params = inspect.signature(m4.run_m4_episodes).parameters
    assert "run_id" not in params and "call_index" not in params
