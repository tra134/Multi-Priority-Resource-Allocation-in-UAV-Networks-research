"""Spec 19.7c (b), (c), (a), A-64/A-65: no retry after HTTP 429, adaptive pacing, cap. Fake clock, fake transport
(no network, no .env, no API).

API chosen for the new behaviour (OpenAICompatClient constructor, all keyword-only, default None = old behaviour):
  p_base_s: float | None = None   adaptive pacing is ON iff p_base_s is not None; p starts at p_base_s and replaces
                                  `min_interval_s` as the minimum gap between request starts (wait = min(last + p - now, p))
  p_max_s: float = 8.0            p <- min(p_max_s, 2 p) after an HTTP 429 (streak reset to 0)
  halve_after: int = 5            after this many consecutive client-level successes p <- max(p_base_s, p / 2), streak 0
A client-level success = a response with no client error (even if the text is invalid JSON; the client never parses it).
A non-429 failure keeps p and resets the streak. A refused call (budget_cap) changes nothing. Retry-After is ignored.
Call log entries (every non-cached entry, also failures and refusals) get:
  "p_s"     : p in force when that call was paced (before the update caused by its own outcome)
  "streak"  : the success streak after the call's outcome was applied
client.stats() gets: "p_s" (current p), "doublings", "halvings" (counted only when p actually changes).
Retries stay available (retry_429_s / backoff_base_s) but the 19.7c client uses neither, so one request per call."""

import json

from uavmec.control.llm_client import BudgetRefusal, OpenAICompatClient

KEY = "sk-test-SECRET-123"
GOOD = json.dumps({"alpha_cap": [2.5, 1.0, 0.5], "reserved_subcarriers": [], "class_first": False, "ttl_slots": 3,
                   "source": "llm"})


class FakeTime:
    def __init__(self):
        self.t, self.slept = 0.0, []

    def clock(self):
        return self.t

    def sleep(self, dt):
        self.slept.append(dt)
        self.t += dt


class Scripted:
    """Outcome per request: 'ok', 'bad' (200 with non-JSON text), '429', '429ra' (429 with Retry-After: 30), '500'."""

    def __init__(self, ft, script, dur=0.1):
        self.ft, self.script, self.dur, self.calls = ft, list(script), dur, 0

    def __call__(self, url, headers, payload, timeout):
        i = self.calls
        self.calls += 1
        self.ft.t += self.dur
        kind = self.script[i] if i < len(self.script) else self.script[-1]
        if kind in ("429", "429ra", "500"):
            e = OSError(kind)
            hdr = {"Retry-After": "30"} if kind == "429ra" else {}
            e.response = type("R", (), {"status_code": 500 if kind == "500" else 429, "headers": hdr})()
            raise e
        text = "this is not json" if kind == "bad" else GOOD
        return {"model": "m", "choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 400, "completion_tokens": 40, "total_tokens": 440}}


def mk(ft, tr, **kw):
    kw = {"cache_dir": None, "p_base_s": 1.0, "p_max_s": 8.0, "halve_after": 5, **kw}
    return OpenAICompatClient("https://example.invalid/v1", KEY, "m", transport=tr, clock=ft.clock, sleep=ft.sleep,
                              **kw)


def run(c, ft, n, gap=0.0):
    for i in range(n):
        ft.t += gap
        c.complete(f"p{i}")


def ps(c):
    return [e["p_s"] for e in c.log]


# ------------------------------------------------------------------------------------ 1. no retry after a 429
def test_429_makes_exactly_one_request_and_logs_status():
    ft = FakeTime()
    tr = Scripted(ft, ["429"])
    c = mk(ft, tr, retry_429_s=(), backoff_base_s=None)
    res = c.complete("x")
    assert tr.calls == 1
    assert res[0] == "" and not isinstance(res, BudgetRefusal)
    e = c.log[-1]
    assert e["http_status"] == 429 and e["error"] is not None and e["retries"] == 0 and e["cached"] is False
    assert not ft.slept  # no back-off sleep and no pacing sleep on the first call
    st = c.stats()
    assert st["failures"] == 1 and st["http_429_failures"] == 1 and st["network_attempts"] == 1


# ------------------------------------------------------------------------------------ 2. adaptive pacing
def test_p_starts_at_base_and_doubles_on_429_up_to_max():
    ft = FakeTime()
    c = mk(ft, Scripted(ft, ["429"]))
    run(c, ft, 6)
    assert ps(c) == [1.0, 2.0, 4.0, 8.0, 8.0, 8.0]
    assert c.stats()["p_s"] == 8.0


def test_halves_after_five_consecutive_successes_not_below_base():
    ft = FakeTime()
    c = mk(ft, Scripted(ft, ["429", "429", "429"] + ["ok"] * 20))  # p 1 -> 8 after three 429
    run(c, ft, 3 + 10)
    # successes 1..5 at p=8 -> 4 for call 9; successes 6..10 at p=4 -> 2 for call 14
    assert ps(c)[3:] == [8.0] * 5 + [4.0] * 5
    assert c.stats()["p_s"] == 2.0 and c.stats()["halvings"] == 2
    run(c, ft, 5)
    assert c.stats()["p_s"] == 1.0
    run(c, ft, 10)  # never below p_base
    assert c.stats()["p_s"] == 1.0 and c.stats()["halvings"] == 3


def test_success_streak_resets_on_429():
    ft = FakeTime()
    c = mk(ft, Scripted(ft, ["429"] + ["ok"] * 4 + ["429"] + ["ok"] * 4 + ["ok"] * 5))
    run(c, ft, 10)  # p after: 2 (first 429), 4 successes, 429 -> 4, 4 successes: still 4 (no halving)
    assert c.stats()["p_s"] == 4.0 and c.stats()["halvings"] == 0
    assert c.log[-1]["streak"] == 4
    run(c, ft, 1)  # fifth success after the second 429 -> halve
    assert c.stats()["p_s"] == 2.0 and c.stats()["halvings"] == 1 and c.log[-1]["streak"] == 0


def test_invalid_json_answer_counts_as_client_level_success():
    ft = FakeTime()
    c = mk(ft, Scripted(ft, ["429"] + ["bad", "ok", "bad", "ok", "bad"]))  # p -> 2, then five successes
    run(c, ft, 6)
    assert c.stats()["p_s"] == 1.0 and c.stats()["halvings"] == 1
    assert c.stats()["failures"] == 1 and c.stats()["successes"] == 5


def test_non_429_failure_keeps_p_and_resets_streak():
    ft = FakeTime()
    c = mk(ft, Scripted(ft, ["429", "ok", "ok", "500", "ok", "ok", "ok", "ok"]))
    run(c, ft, 8)
    # 429 -> p 2; 2 successes; a 500 (p stays 2, streak 0); only 4 successes after it -> no halving yet
    assert c.stats()["p_s"] == 2.0 and c.stats()["halvings"] == 0 and c.log[-1]["streak"] == 4
    assert ps(c)[3:5] == [2.0, 2.0]


# ------------------------------------------------------------------------------------ 3. pacing wait semantics
def test_pacing_is_min_gap_between_request_starts_and_wait_is_not_latency():
    ft = FakeTime()
    c = mk(ft, Scripted(ft, ["ok"], dur=0.9))  # 900 ms response, p = 1.0
    c.complete("a")  # first call: no wait
    assert c.log[0]["rate_limit_wait_ms"] == 0.0
    c.complete("b")  # starts at t=0.9, last start 0.0 -> waits 0.1 (gap measured from the previous START)
    assert abs(sum(ft.slept) - 0.1) < 1e-9
    e = c.log[1]
    assert abs(e["rate_limit_wait_ms"] - 100.0) < 1e-6
    assert abs(e["inference_latency_ms"] - 900.0) < 1e-6  # the wait is never part of the latency


def test_no_wait_when_enough_time_already_passed():
    ft = FakeTime()
    c = mk(ft, Scripted(ft, ["ok"], dur=0.1))
    c.complete("a")
    ft.t += 5.0
    c.complete("b")
    assert not ft.slept and c.log[1]["rate_limit_wait_ms"] == 0.0


def test_wait_uses_current_p_after_a_429():
    ft = FakeTime()
    c = mk(ft, Scripted(ft, ["429", "ok"], dur=0.1))
    c.complete("a")  # 429 at t0=0 -> p=2
    c.complete("b")  # now=0.1, wait = 2.0 - 0.1
    assert abs(sum(ft.slept) - 1.9) < 1e-9
    assert abs(c.log[1]["rate_limit_wait_ms"] - 1900.0) < 1e-6 and c.log[1]["inference_latency_ms"] < 150.0


# ------------------------------------------------------------------------------------ 4. logging and counting
def test_p_logged_per_call_and_doubling_counted_only_on_change():
    ft = FakeTime()
    c = mk(ft, Scripted(ft, ["429"]))
    run(c, ft, 5)  # 429 at p=1,2,4 change p; at 8 and 8 do not
    assert ps(c) == [1.0, 2.0, 4.0, 8.0, 8.0]
    assert c.stats()["doublings"] == 3
    assert all("streak" in e for e in c.log)


def test_refused_call_logs_p_and_changes_nothing(tmp_path):
    ft = FakeTime()
    c = mk(ft, Scripted(ft, ["429"]), call_cap=1, counter_path=tmp_path / "c.count")
    run(c, ft, 3)
    assert c.log[-1]["error"] == "budget_cap" and c.log[-1]["p_s"] == 2.0
    st = c.stats()
    assert st["p_s"] == 2.0 and st["doublings"] == 1 and st["halvings"] == 0


# ------------------------------------------------------------------------------------ 5. cap
def test_cap_refuses_n_plus_1_without_request_and_429_counts_toward_cap(tmp_path):
    ft = FakeTime()
    tr = Scripted(ft, ["429"])
    cnt = tmp_path / "a2.count"
    c = mk(ft, tr, call_cap=3, counter_path=cnt)
    for i in range(3):
        res = c.complete(f"p{i}")
        assert res[0] == "" and not isinstance(res, BudgetRefusal)
    assert tr.calls == 3 and c.stats()["budget_count"] == 3  # one counted request per 429 call, no retry
    res = c.complete("over")
    assert isinstance(res, BudgetRefusal) and tuple(res) == ("", 0.0)
    assert tr.calls == 3  # no HTTP request
    assert c.log[-1]["error"] == "budget_cap" and c.log[-1]["cached"] is False
    st = c.stats()
    assert st["budget_refused"] == 1 and st["failures"] == 3 and st["http_429_failures"] == 3
    assert cnt.read_text().strip() == "3"


# ------------------------------------------------------------------------------------ 6. Retry-After ignored
def test_retry_after_header_is_ignored():
    ft = FakeTime()
    tr = Scripted(ft, ["429ra", "ok"], dur=0.1)
    c = mk(ft, tr)
    c.complete("a")
    assert tr.calls == 1 and not ft.slept  # no sleep of 30 s and no retry
    c.complete("b")
    assert max(ft.slept) <= 2.0 + 1e-9  # waits at most p = 2, not 30
    assert c.log[1]["p_s"] == 2.0 and c.stats()["p_s"] == 2.0


# ------------------------------------------------------------------------------------ A-65 constructor defaults
def test_constructor_defaults_p_max_8_and_halve_after_5():
    """Spec 19.7c A-65: p_max_s defaults to 8.0 (not 16) and halve_after to 5; only p_base_s is passed."""
    def bare(ft, tr):
        return OpenAICompatClient("https://example.invalid/v1", KEY, "m", transport=tr, clock=ft.clock,
                                  sleep=ft.sleep, cache_dir=None, p_base_s=1.0)

    ft = FakeTime()
    c = bare(ft, Scripted(ft, ["429"]))
    run(c, ft, 7)
    assert ps(c) == [1.0, 2.0, 4.0, 8.0, 8.0, 8.0, 8.0]  # capped at 8.0, never 16.0
    assert c.stats()["p_s"] == 8.0

    ft = FakeTime()
    c = bare(ft, Scripted(ft, ["429", "429", "429"] + ["ok"] * 20))  # p 1 -> 8
    run(c, ft, 3 + 5)
    assert c.stats()["p_s"] == 4.0 and c.stats()["halvings"] == 1  # halved after exactly 5 successes
    ft2 = FakeTime()
    c2 = bare(ft2, Scripted(ft2, ["429", "429", "429"] + ["ok"] * 20))
    run(c2, ft2, 3 + 4)
    assert c2.stats()["p_s"] == 8.0 and c2.stats()["halvings"] == 0  # not after 4
