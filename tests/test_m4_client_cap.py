"""M4 upgrade, spec 19.6b (c), (e) and tests (k)(8)-(11), (14): persistent call cap, refusal, separate latency/wait
logging, failure-cause classification. Fake clock and fake transport only (no network, no .env)."""

import json

import pytest

from uavmec.control.llm_client import BudgetRefusal, OpenAICompatClient
from uavmec.control.m4 import failure_cause, is_infrastructure, latency_discarded

KEY = "sk-test-SECRET-123"
ANSWER = {"alpha_cap": [2.5, 1.0, 0.5], "reserved_subcarriers": [], "class_first": False, "ttl_slots": 3,
          "source": "llm"}


class FakeTime:
    def __init__(self):
        self.t, self.slept = 0.0, []

    def clock(self):
        return self.t

    def sleep(self, dt):
        self.slept.append(dt)
        self.t += dt


class Transport:
    """Each attempt takes `dur` fake seconds; the first `n429` attempts (of this transport) answer HTTP 429."""

    def __init__(self, ft, dur=0.1, n429=0, exc=None):
        self.ft, self.dur, self.n429, self.exc, self.calls = ft, dur, n429, exc, 0

    def __call__(self, url, headers, payload, timeout):
        self.calls += 1
        self.ft.t += self.dur
        if self.exc is not None:
            raise self.exc
        if self.calls <= self.n429:
            e = OSError("429")
            e.response = type("R", (), {"status_code": 429})()
            raise e
        return {"model": "m", "choices": [{"message": {"content": json.dumps(ANSWER)}}],
                "usage": {"prompt_tokens": 400, "completion_tokens": 40, "total_tokens": 440}}


def mk(tmp_path, ft, tr, name="a", **kw):
    return OpenAICompatClient("https://example.invalid/v1", KEY, "m", transport=tr, clock=ft.clock, sleep=ft.sleep,
                              **{"cache_dir": None, **kw})


# ------------------------------------------------------------------------------------------------ (8) cap
def test_call_2500_is_sent_and_2501_is_refused_without_request(tmp_path):
    ft = FakeTime()
    tr = Transport(ft, dur=0.0)
    c = mk(tmp_path, ft, tr, lock_path=tmp_path / "l.lock", counter_path=tmp_path / "l.count", call_cap=2500)
    for i in range(2500):
        res = c.complete(f"p{i}")
        assert res[0] and not isinstance(res, BudgetRefusal)
    assert tr.calls == 2500
    res = c.complete("p-over")
    assert isinstance(res, BudgetRefusal) and tuple(res) == ("", 0.0)
    assert tr.calls == 2500  # no request sent
    assert c.log[-1]["error"] == "budget_cap" and c.log[-1]["cached"] is False
    st = c.stats()
    assert st["budget_count"] == 2500 and st["budget_refused"] == 1
    assert st["failures"] == 0 and st["http_429_failures"] == 0 and st["network_attempts"] == 2500


def test_counter_persists_and_is_read_at_start(tmp_path):
    ft = FakeTime()
    cnt = tmp_path / "x.count"
    tr = Transport(ft)
    a = mk(tmp_path, ft, tr, lock_path=tmp_path / "x.lock", counter_path=cnt, call_cap=3)
    a.complete("1")
    a.complete("2")
    b = mk(tmp_path, ft, tr, lock_path=tmp_path / "x.lock", counter_path=cnt, call_cap=3)  # a new process
    assert b.stats()["budget_count"] == 2
    b.complete("3")
    assert isinstance(b.complete("4"), BudgetRefusal) and tr.calls == 3
    assert cnt.read_text().strip() == "3"


def test_default_counter_file_sits_next_to_the_lock(tmp_path):
    ft = FakeTime()
    c = mk(tmp_path, ft, Transport(ft), lock_path=tmp_path / "run" / "llm.lock", call_cap=5)
    c.complete("1")
    files = sorted(p.name for p in (tmp_path / "run").iterdir())
    assert "llm.lock" in files and any(f.startswith("llm.lock") and f != "llm.lock" for f in files)
    assert c.stats()["budget_count"] == 1


def test_two_clients_sharing_one_counter_never_exceed_cap(tmp_path):
    ft = FakeTime()
    kw = {"lock_path": tmp_path / "s.lock", "counter_path": tmp_path / "s.count", "call_cap": 10}
    t1, t2 = Transport(ft, dur=0.0), Transport(ft, dur=0.0)
    a, b = mk(tmp_path, ft, t1, **kw), mk(tmp_path, ft, t2, **kw)
    refused = 0
    for i in range(25):
        r = (a if i % 2 == 0 else b).complete(f"p{i}")
        refused += isinstance(r, BudgetRefusal)
    assert t1.calls + t2.calls == 10 and refused == 15
    assert (tmp_path / "s.count").read_text().strip() == "10"


def test_cached_replay_is_not_counted_and_is_served_after_cap(tmp_path):
    ft = FakeTime()
    c = mk(tmp_path, ft, Transport(ft), cache_dir=tmp_path / "cache", counter_path=tmp_path / "c.count",
           call_cap=1)
    first = c.complete("same")
    assert c.complete("same") == first  # cached replay: no count, served although the cap is reached
    assert c.stats()["budget_count"] == 1 and c.stats()["cached"] == 1
    assert isinstance(c.complete("other"), BudgetRefusal)


def test_no_cap_means_no_refusal_and_no_counter_file_needed(tmp_path):
    ft = FakeTime()
    c = mk(tmp_path, ft, Transport(ft))
    for i in range(5):
        assert not isinstance(c.complete(f"p{i}"), BudgetRefusal)


# ------------------------------------------------------------------------------------------------ (10), (11)
def test_429_retries_count_against_cap_and_refusal_is_not_a_failure(tmp_path):
    ft = FakeTime()
    tr = Transport(ft, dur=0.3, n429=99)
    c = mk(tmp_path, ft, tr, counter_path=tmp_path / "r.count", call_cap=3, retry_429_s=(1.0, 2.0))
    text, _lat = c.complete("x")  # attempts 1, 2 (retry), 3 (retry) all 429 -> real failure after retries
    assert text == "" and tr.calls == 3 and c.stats()["budget_count"] == 3
    assert c.stats()["failures"] == 1 and c.stats()["http_429_failures"] == 1
    res = c.complete("y")  # the cap is reached: refused, no request
    assert isinstance(res, BudgetRefusal) and tr.calls == 3
    assert c.stats()["failures"] == 1 and c.stats()["http_429_failures"] == 1  # unchanged
    assert c.log[-1]["error"] == "budget_cap"


def test_cap_is_checked_inside_the_retry_loop(tmp_path):
    ft = FakeTime()
    tr = Transport(ft, dur=0.3, n429=99)
    c = mk(tmp_path, ft, tr, counter_path=tmp_path / "r.count", call_cap=2, retry_429_s=(0.5, 0.5, 0.5))
    res = c.complete("x")  # attempt 1 (429), retry -> attempt 2 (429), retry 3 would exceed the cap
    assert isinstance(res, BudgetRefusal) and tr.calls == 2
    rec = c.log[-1]
    assert rec["error"] == "budget_cap" and rec["retries"] == 1 and rec["rate_limit_wait_ms"] > 0
    s = c.stats()
    assert s["failures"] == 0 and s["http_429_failures"] == 0 and s["budget_refused"] == 1
    assert s["budget_count"] == 2 and s["network_attempts"] == 2


# ------------------------------------------------------------------------------------------------ (9) latency
def test_latency_and_wait_logged_separately_and_waits_never_enter_discard(tmp_path):
    ft = FakeTime()
    c = mk(tmp_path, ft, Transport(ft, dur=0.9, n429=1), min_interval_s=2.0, retry_429_s=(1.5,))
    _text, lat = c.complete("a")  # one 429 (0.9 s), back-off 1.5 s, then answer in 0.9 s
    rec = c.log[-1]
    assert lat == pytest.approx(0.9) and rec["inference_latency_ms"] == pytest.approx(900.0)
    assert rec["rate_limit_wait_ms"] == pytest.approx(1500.0)
    assert not latency_discarded(lat)  # 0.9 + 1.5 > 1 s, but waits are not part of L
    _t, lat2 = c.complete("b")  # pacing wait before the start
    assert c.log[-1]["rate_limit_wait_ms"] > 0 and c.log[-1]["inference_latency_ms"] == pytest.approx(900.0)
    assert not latency_discarded(lat2)


@pytest.mark.parametrize("ms,discard", [(999.0, False), (1000.0, False), (1000.5, True), (1001.0, True),
                                        (2500.0, True), (0.0, False)])
def test_discard_rule_is_the_ceil_rule(ms, discard):
    assert latency_discarded(ms / 1000.0) is discard
    rec = {"error": None, "inference_latency_ms": ms, "cached": False}
    assert (failure_cause(rec) == "discard") is discard


def test_is_infrastructure():
    for c in ("infra_429", "infra_timeout", "infra_other"):
        assert is_infrastructure(c)
    for c in ("ok", "discard", "budget_cap", "invalid_json", None):
        assert not is_infrastructure(c)


# ------------------------------------------------------------------------------------------------ (14) causes
def test_failure_cause_infrastructure_even_when_latency_over_one_second(tmp_path):
    ft = FakeTime()
    c = mk(tmp_path, ft, Transport(ft, dur=2.5, exc=TimeoutError("slow")))
    c.complete("t")
    rec = c.log[-1]
    assert rec["inference_latency_ms"] == pytest.approx(2500.0, abs=1.0) and rec["error"] == "TimeoutError"
    assert failure_cause(rec) == "infra_timeout"  # latency > 1 s, but error != None: not a discard
    c2 = mk(tmp_path, ft, Transport(ft, dur=0.3, n429=99), retry_429_s=(0.1,))
    c2.complete("t")
    assert failure_cause(c2.log[-1]) == "infra_429" and c2.log[-1]["http_status"] == 429
    c6 = mk(tmp_path, ft, Transport(ft, dur=0.2, exc=RuntimeError("500")))
    c6.complete("t")
    assert failure_cause(c6.log[-1]) == "infra_other"
    c3 = mk(tmp_path, ft, Transport(ft, dur=1.5))
    c3.complete("t")
    assert c3.log[-1]["error"] is None and failure_cause(c3.log[-1]) == "discard"
    c4 = mk(tmp_path, ft, Transport(ft, dur=0.2))
    c4.complete("t")
    assert failure_cause(c4.log[-1]) == "ok"
    c5 = mk(tmp_path, ft, Transport(ft), counter_path=tmp_path / "z.count", call_cap=0)
    assert isinstance(c5.complete("t"), BudgetRefusal) and failure_cause(c5.log[-1]) == "budget_cap"
