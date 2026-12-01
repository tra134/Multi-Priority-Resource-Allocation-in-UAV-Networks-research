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
