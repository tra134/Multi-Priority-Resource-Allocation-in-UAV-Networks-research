"""Real-LLM client (spec 18.8): serialization, disk cache, timeout/error fallback. Mock transport only (no API call)."""

import json

import pytest

from uavmec.control.arbiter import DEFAULT_DIRECTIVE, ArbiterRuntime, RuleArbiter
from uavmec.control.llm_client import OpenAICompatClient, RealLLMArbiter, load_env_file

KEY = "sk-test-SECRET-123"
ANSWER = {"alpha_cap": [2.5, 1.0, 0.5], "reserved_subcarriers": [3], "class_first": False, "ttl_slots": 3,
          "source": "llm"}
SUMMARY = {"slot": 2, "slots_left": 8, "n_slots": 10, "n_sensors": 8, "n_uavs": 2, "n_subcarriers": 4,
           "uav_prev_arrivals": [1.0, 2.0], "uav_prev_missed": [0.0, 1.0], "tasks_now_by_class": [2, 2, 4],
           "energy_frac_by_class": [0.5, 0.5, 0.5], "last_slot_tasks_success_by_class": [[1, 0], [2, 1], [5, 4]],
           "cycle_tasks_success_by_class": [[3, 1], [5, 3], [8, 7]], "uncertainty": 0.1}


class Transport:
    def __init__(self, content=None, exc=None):
        self.calls, self.content, self.exc = [], json.dumps(ANSWER) if content is None else content, exc

    def __call__(self, url, headers, payload, timeout):
        self.calls.append((url, headers, payload, timeout))
        if self.exc is not None:
            raise self.exc
        return {"model": "served-model-id", "choices": [{"message": {"content": self.content}}],
                "usage": {"prompt_tokens": 400, "completion_tokens": 40, "total_tokens": 440}}


class Clock:
    def __init__(self, step):
        self.t, self.step = 0.0, step

    def __call__(self):
        self.t += self.step
        return self.t


def client(tmp_path, tr, step=0.6):
    return OpenAICompatClient("https://example.invalid/v1", KEY, "cfg-model", cache_dir=tmp_path / "cache",
                              transport=tr, clock=Clock(step))


def test_serialization(tmp_path):
    tr = Transport()
    text, lat = client(tmp_path, tr).complete("hello")
    assert json.loads(text) == ANSWER and lat == pytest.approx(0.6)
    url, headers, payload, timeout = tr.calls[0]
    assert url == "https://example.invalid/v1/chat/completions" and timeout == 2.5
    assert headers["Authorization"] == f"Bearer {KEY}"
    assert payload["model"] == "cfg-model" and payload["temperature"] == 0
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["messages"][-1] == {"role": "user", "content": "hello"}


def test_disk_cache_no_duplicate_call_and_no_key_on_disk(tmp_path):
    tr = Transport()
    c = client(tmp_path, tr)
    first = c.complete("same prompt")
    c2 = client(tmp_path, tr)  # a new process would see the same cache
    assert c2.complete("same prompt") == first and len(tr.calls) == 1
    assert c2.log[-1]["cached"] is True and c.log[-1]["served_model"] == "served-model-id"
    assert c.log[-1]["total_tokens"] == 440
    for f in (tmp_path / "cache").iterdir():
        assert KEY not in f.read_text()
    assert KEY not in repr(c) and KEY not in str(c.log)
    client(tmp_path, tr).complete("other prompt")
    assert len(tr.calls) == 2


@pytest.mark.parametrize("exc", [TimeoutError("slow"), ConnectionError("down"), RuntimeError("500")])
def test_errors_and_timeouts_fall_back_to_rule(tmp_path, exc):
    tr = Transport(exc=exc)
    rule = RuleArbiter(a_I=1.0, a_N=0.5, r=1, class_first=False)
    arb = RealLLMArbiter(client(tmp_path, tr), rule)
    raw, lat = arb.decide(SUMMARY)
    rt = ArbiterRuntime(fallback_rule=rule, force_edf=True)
    rt.submit(raw, t_issue=2, latency_s=lat, summary=SUMMARY)
    eff = 4 if isinstance(exc, TimeoutError) else 3  # timeout: latency = 2.5 s -> detected at t + 2
    assert all(rt.directive_for_slot(t) == DEFAULT_DIRECTIVE for t in range(2, eff))
    assert rt.directive_for_slot(eff).source == "fallback_rule"
    assert not list((tmp_path / "cache").glob("*.json"))  # failures are not cached


def test_invalid_json_falls_back_and_valid_answer_is_applied_with_edf(tmp_path):
    rule = RuleArbiter(a_I=1.0, a_N=0.5, r=1, class_first=False)
    bad = RealLLMArbiter(client(tmp_path, Transport(content="sure! {")), rule)
    rt = ArbiterRuntime(fallback_rule=rule, force_edf=True)
    raw, lat = bad.decide(SUMMARY)
    rt.submit(raw, t_issue=0, latency_s=lat, summary=SUMMARY)
    assert rt.directive_for_slot(1).source == "fallback_rule"
    good = RealLLMArbiter(client(tmp_path / "g", Transport(content=json.dumps({**ANSWER, "class_first": True}))),
                          rule)
    rt = ArbiterRuntime(fallback_rule=rule, force_edf=True)
    raw, lat = good.decide(SUMMARY)
    rt.submit(raw, t_issue=0, latency_s=lat, summary=SUMMARY)
    d = rt.directive_for_slot(1)
    assert d.source == "llm" and d.alpha_cap == (2.5, 1.0, 0.5) and d.class_first is False  # forced EDF


def test_load_env_file_does_not_leak(tmp_path):
    p = tmp_path / ".env"
    p.write_text(f"LLM_BASE_URL=https://x.invalid/v1\nLLM_API_KEY={KEY}\nLLM_MODEL=m-1\n# comment\n")
    env = load_env_file(p)
    assert env["LLM_MODEL"] == "m-1" and env["LLM_API_KEY"] == KEY
    c = OpenAICompatClient.from_env(p, cache_dir=tmp_path / "c", transport=Transport())
    assert KEY not in repr(c)


def test_http_status_is_logged(tmp_path):
    class HTTPError(OSError):
        def __init__(self):
            super().__init__("429 Too Many Requests")
            self.response = type("R", (), {"status_code": 429})()

    c = client(tmp_path, Transport(exc=HTTPError()))
    assert c.complete("p") == ("", pytest.approx(0.6))
    assert c.log[-1]["error"] == "HTTPError" and c.log[-1]["http_status"] == 429


class FakeTime:
    def __init__(self):
        self.t, self.slept = 0.0, []

    def clock(self):
        return self.t

    def sleep(self, dt):
        self.slept.append(dt)
        self.t += dt


class TimedTransport(Transport):
    """Each attempt takes `dur` seconds of fake time; the first `n429` attempts answer HTTP 429."""

    def __init__(self, ft, dur=0.3, n429=0):
        super().__init__()
        self.ft, self.dur, self.n429 = ft, dur, n429

    def __call__(self, url, headers, payload, timeout):
        self.ft.t += self.dur
        if len(self.calls) < self.n429:
            self.calls.append(payload)
            e = OSError("429")
            e.response = type("R", (), {"status_code": 429})()
            raise e
        return super().__call__(url, headers, payload, timeout)


def paced(tmp_path, ft, tr):
    return OpenAICompatClient("https://example.invalid/v1", KEY, "m", cache_dir=tmp_path / "c", transport=tr,
                              clock=ft.clock, sleep=ft.sleep, min_interval_s=0.5, retry_429_s=(1.0, 2.0))


def test_min_interval_pacing_not_counted_in_latency(tmp_path):
    ft = FakeTime()
    c = paced(tmp_path, ft, TimedTransport(ft, dur=0.1))
    _t, lat1 = c.complete("a")
    _t, lat2 = c.complete("b")  # starts 0.1 s after the first start -> waits 0.4 s
    assert lat1 == pytest.approx(0.1) and lat2 == pytest.approx(0.1)
    assert ft.slept == [pytest.approx(0.4)] and c.log[-1]["wait_s"] == pytest.approx(0.4)


def test_429_retried_and_backoff_excluded_from_latency(tmp_path):
    ft = FakeTime()
    tr = TimedTransport(ft, dur=0.3, n429=2)
    c = paced(tmp_path, ft, tr)
    text, lat = c.complete("x")
    assert json.loads(text) == ANSWER and lat == pytest.approx(0.3)
    assert c.log[-1]["retries"] == 2 and c.log[-1]["error"] is None
    assert 1.0 in [pytest.approx(s) for s in ft.slept] and 2.0 in [pytest.approx(s) for s in ft.slept]


def test_429_after_retries_is_a_failure(tmp_path):
    ft = FakeTime()
    c = paced(tmp_path, ft, TimedTransport(ft, dur=0.3, n429=5))
    text, lat = c.complete("x")
    assert text == "" and lat == pytest.approx(0.3)
    assert c.log[-1]["http_status"] == 429 and c.log[-1]["retries"] == 2


# ---- spec 19.3 / P-045: exponential back-off, log fields, stats, cross-process lock (fake clock, no network) ----

def exp_client(tmp_path, ft, tr, **kw):
    kw = {"min_interval_s": 0.0, "backoff_base_s": 1.0, "backoff_max_s": 5.0, "max_retries": 4, **kw}
    return OpenAICompatClient("https://example.invalid/v1", KEY, "m", cache_dir=tmp_path / "c", transport=tr,
                              clock=ft.clock, sleep=ft.sleep, **kw)


def test_pacing_between_request_starts_new_params(tmp_path):
    ft = FakeTime()
    c = exp_client(tmp_path, ft, TimedTransport(ft, dur=0.1), min_interval_s=2.0)
    c.complete("a")
    c.complete("b")
    c.complete("c")
    assert ft.slept == [pytest.approx(1.9), pytest.approx(1.9)]  # start-to-start spacing is 2.0 s


def test_exponential_backoff_sequence_capped(tmp_path):
    ft = FakeTime()
    c = exp_client(tmp_path, ft, TimedTransport(ft, dur=0.3, n429=4))
    text, lat = c.complete("x")
    assert json.loads(text) == ANSWER and lat == pytest.approx(0.3)
    assert ft.slept == [1.0, 2.0, 4.0, 5.0]  # min(5, 1 * 2**r), r = 0..3
    assert c.log[-1]["retries"] == 4 and c.log[-1]["error"] is None


def test_failure_after_max_retries_returns_empty_and_logs_429(tmp_path):
    ft = FakeTime()
    tr = TimedTransport(ft, dur=0.3, n429=99)
    c = exp_client(tmp_path, ft, tr, max_retries=3)
    text, lat = c.complete("x")
    assert text == "" and lat == pytest.approx(0.3)
    assert ft.slept == [1.0, 2.0, 4.0] and len(tr.calls) == 4  # 1 try + 3 retries
    assert c.log[-1]["http_status"] == 429 and c.log[-1]["retries"] == 3


def test_retry_429_s_given_keeps_fixed_waits_over_exponential(tmp_path):
    ft = FakeTime()
    c = exp_client(tmp_path, ft, TimedTransport(ft, dur=0.3, n429=2), retry_429_s=(0.7, 0.8))
    c.complete("x")
    assert ft.slept == [0.7, 0.8]


def test_new_log_fields(tmp_path):
    ft = FakeTime()
    c = exp_client(tmp_path, ft, TimedTransport(ft, dur=0.3, n429=2), min_interval_s=0.5)
    c.complete("x")
    rec = c.log[-1]
    assert rec["inference_latency_ms"] == pytest.approx(300.0)  # final attempt only
    assert rec["rate_limit_wait_ms"] == pytest.approx(3000.0)  # back-off 1.0 + 2.0; start spacing already > 0.5
    assert rec["latency_s"] == pytest.approx(0.3) and rec["wait_s"] == pytest.approx(3.0)
    c.complete("y")  # pacing wait: previous start was 0.3 s ago -> waits 0.2 s
    assert c.log[-1]["rate_limit_wait_ms"] == pytest.approx(200.0)
    ft2 = FakeTime()
    f = exp_client(tmp_path / "f", ft2, TimedTransport(ft2, dur=0.3, n429=99), max_retries=1)
    f.complete("z")
    assert f.log[-1]["inference_latency_ms"] == pytest.approx(300.0)
    assert f.log[-1]["rate_limit_wait_ms"] == pytest.approx(1000.0)


def test_stats(tmp_path):
    ft = FakeTime()
    tr = TimedTransport(ft, dur=0.1, n429=2)
    c = exp_client(tmp_path, ft, tr, max_retries=1)
    c.complete("a")  # attempts 1,2 -> 429 -> failure
    c.complete("b")  # 3rd attempt succeeds
    c.complete("b")  # cached
    s = c.stats()
    assert s["calls"] == 3 and s["cached"] == 1 and s["network_attempts"] == 3
    assert s["successes"] == 1 and s["failures"] == 1 and s["http_429_failures"] == 1
    assert s["failure_rate"] == pytest.approx(0.5)
    assert KEY not in str(s)


def test_lock_serialises_clients_and_shares_last_start(tmp_path):
    import fcntl

    ft = FakeTime()
    lock = tmp_path / "llm.lock"
    held = []

    class Probe(TimedTransport):
        def __call__(self, url, headers, payload, timeout):
            with open(lock, "a") as f:  # another open file description must not get the lock mid-request
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    held.append(False)
                    fcntl.flock(f, fcntl.LOCK_UN)
                except BlockingIOError:
                    held.append(True)
            return super().__call__(url, headers, payload, timeout)

    a = exp_client(tmp_path / "a", ft, Probe(ft, dur=0.1), min_interval_s=2.0, lock_path=lock)
    b = exp_client(tmp_path / "b", ft, Probe(ft, dur=0.1), min_interval_s=2.0, lock_path=lock)
    a.complete("p")
    b.complete("q")  # a different client object must wait for a's start time (read from the lock file)
    assert held == [True, True]
    assert ft.slept == [pytest.approx(1.9)]
    assert b.log[-1]["rate_limit_wait_ms"] == pytest.approx(1900.0)
    with open(lock, "a") as f:  # released after the calls
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_stale_lock_file_wait_is_capped(tmp_path):
    """R1: a stored start time from another boot/clock (far in the future) must not hang the client."""
    ft = FakeTime()
    ft.t = 100.0
    lock = tmp_path / "llm.lock"
    lock.write_text(repr(1e6))
    c = exp_client(tmp_path / "a", ft, TimedTransport(ft, dur=0.1), min_interval_s=2.0, lock_path=lock)
    c.complete("p")
    assert sum(ft.slept) <= 2.0 + 1e-9
    # a stored value from the future is ignored entirely
    assert ft.slept == []
