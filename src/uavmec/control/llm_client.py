"""Real-LLM client for the slow-loop arbiter (spec 18.8; design 14.4).

OpenAI-compatible chat-completions endpoint configured by `.env` (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL). The key is
never printed, logged, cached or put in repr. temperature 0, JSON-object output, HTTP timeout 2.5 s: a timeout is
reported with latency = timeout, which the ArbiterRuntime treats as a failure (L = 3 > 2 slots) and replaces by the
rule arbiter. Successful answers are cached on disk under sha256(model, system, prompt, parameters), so a repeated
state never triggers a second paid call; the cached latency is returned so that the simulated delay is unchanged.
Every call (cached or not) is appended to `log` with the served model id, token usage, latency and error type.

Spec 19.3 / P-045: optional exponential back-off on HTTP 429, per-call log fields `inference_latency_ms` and
`rate_limit_wait_ms`, `stats()` (calls, cached, network attempts, successes, failures, 429 failures, failure rate) and a
`lock_path` file lock (fcntl.flock) that keeps one request in flight across all clients/processes sharing the file and
stores the last request start there, so `min_interval_s` pacing holds across processes.
"""

from __future__ import annotations

import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path

from uavmec.control.arbiter import LLMArbiter

SYSTEM = ("You are the slow-loop arbiter of a UAV edge-computing network. You only output hard limits as one JSON "
          "object. Never add text outside the JSON object.")


def load_env_file(path) -> dict:
    """Parse KEY=VALUE lines of a .env file (no shell expansion). Values are never printed."""
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _requests_transport(url, headers, payload, timeout):
    import requests

    try:
        r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    except requests.Timeout as e:
        raise TimeoutError(str(e)) from None
    r.raise_for_status()
    return r.json()


class BudgetRefusal(tuple):
    """Result of a call refused by the call cap (spec 19.6b (0)): equal to ("", 0.0) so that tuple
    unpacking and the runtime still work (empty text -> rule fallback), but distinguishable by isinstance."""

    def __new__(cls):
        return super().__new__(cls, ("", 0.0))


class OpenAICompatClient:
    def __init__(self, base_url: str, api_key: str, model: str, *, timeout_s: float = 2.5, max_tokens: int = 200,
                 temperature: float = 0.0, cache_dir=None, transport=None, clock=time.perf_counter,
                 system: str = SYSTEM, sleep=time.sleep, min_interval_s: float = 0.0, retry_429_s=(),
                 backoff_base_s: float | None = None, backoff_max_s: float = 60.0, max_retries: int = 5,
                 lock_path=None, call_cap: int | None = None, counter_path=None, p_base_s: float | None = None,
                 p_max_s: float = 8.0, halve_after: int = 5):
        """min_interval_s: wall-clock pacing between request starts; retry_429_s: fixed back-off waits before each
        retry after HTTP 429 (spec 18.9: 0.5 s and (1.0, 2.0)). Waits are not part of the returned latency.

        Back-off precedence (spec 19.3): if `retry_429_s` is non-empty it is used as given (fixed waits, retries =
        its length) and the exponential parameters are ignored. Otherwise, if `backoff_base_s` is given, retry r
        (r = 0..max_retries-1) waits min(backoff_max_s, backoff_base_s * 2**r) and at most `max_retries` retries are
        made. Otherwise there is no retry. lock_path: lock file shared by all clients of one run (any process); a
        request (pacing wait + attempt) holds an flock on it and its start time is kept in it. Across processes the
        stored time is only comparable if `clock` is system-wide: the default time.perf_counter is CLOCK_MONOTONIC
        on Linux (this machine); pass clock=time.monotonic elsewhere.

        call_cap (spec 19.6b (0)): hard cap on HTTP requests actually sent (retries after 429 included; cached replays
        excluded). The count lives in `counter_path` (default: next to lock_path, "<lock name>.count"; with neither,
        in memory), is read and incremented under the same flock as the pacer, and is shared by all processes. A
        request beyond the cap is never sent: complete() returns a BudgetRefusal and logs error "budget_cap". A corrupt
        counter file raises (ValueError): stop rather than overspend the cap."""
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._key = api_key
        self.model, self.timeout, self.max_tokens, self.temperature = model, float(timeout_s), int(max_tokens), \
            float(temperature)
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.transport = transport or _requests_transport
        self.clock, self.system, self.sleep = clock, system, sleep
        self.min_interval, self.retry_429 = float(min_interval_s), tuple(float(x) for x in retry_429_s)
        if self.retry_429:
            self._waits = self.retry_429
        elif backoff_base_s is not None:
            self._waits = tuple(min(float(backoff_max_s), float(backoff_base_s) * 2 ** r)
                                for r in range(int(max_retries)))
        else:
            self._waits = ()
        self.lock_path = None if lock_path is None else Path(lock_path)
        if self.lock_path is not None:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        # Adaptive pacing (spec 19.7c, A-65): on iff p_base_s is given; p replaces min_interval_s as the minimum gap
        # between request starts, doubles (max p_max_s) after an HTTP 429, halves (min p_base_s) after halve_after
        # consecutive client-level successes; a non-429 failure keeps p and resets the streak; Retry-After is ignored.
        self.p_base = None if p_base_s is None else float(p_base_s)
        self.p_max, self.halve_after = float(p_max_s), int(halve_after)
        self._p = self.p_base
        self._streak = 0
        self.call_cap = None if call_cap is None else int(call_cap)
        if counter_path is None and self.lock_path is not None and self.call_cap is not None:
            counter_path = self.lock_path.with_name(self.lock_path.name + ".count")  # next to the lock (19.6b (0))
        self.counter_path = None if counter_path is None else Path(counter_path)
        if self.counter_path is not None:
            self.counter_path.parent.mkdir(parents=True, exist_ok=True)
        self._mem_count = 0
        self._last_start: float | None = None
        self._n = {"calls": 0, "cached": 0, "network_attempts": 0, "successes": 0, "failures": 0,
                   "http_429_failures": 0, "budget_refused": 0, "doublings": 0, "halvings": 0}
        self.log: list[dict] = []

    @classmethod
    def from_env(cls, env_path=".env", **kw):
        env = load_env_file(env_path)
        return cls(env["LLM_BASE_URL"], env["LLM_API_KEY"], env["LLM_MODEL"], **kw)

    def __repr__(self) -> str:
        return f"OpenAICompatClient(url={self.url!r}, model=<from config>, timeout_s={self.timeout})"

    def _payload(self, prompt: str) -> dict:
        return {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": self.system}, {"role": "user", "content": prompt}]}

    def cache_key(self, prompt: str) -> str:
        return hashlib.sha256(json.dumps(self._payload(prompt), sort_keys=True).encode()).hexdigest()

    def stats(self) -> dict:
        """Counts over this client's calls; failure_rate = failures / (successes + failures) (cached excluded)."""
        n = dict(self._n)
        done = n["successes"] + n["failures"]
        n["failure_rate"] = n["failures"] / done if done else 0.0
        n["budget_count"] = self._read_count()
        n["call_cap"] = self.call_cap
        n["p_s"] = self._p
        return n

    def _read_count(self) -> int:
        if self.counter_path is None:
            return self._mem_count
        try:
            txt = self.counter_path.read_text().strip()
        except FileNotFoundError:
            return 0
        return int(txt) if txt else 0

    def _write_count(self, n: int) -> None:
        if self.counter_path is None:
            self._mem_count = int(n)
        else:
            self.counter_path.write_text(str(int(n)))

    @contextmanager
    def _slot(self):
        """One request slot: flock on lock_path (if any) and the last-start time read from / written to it."""
        if self.lock_path is None:
            yield self._get_last, self._set_last
            return
        import fcntl

        with open(self.lock_path, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                def get():
                    f.seek(0)
                    txt = f.read().strip()
                    return float(txt) if txt else None

                def put(t):
                    f.seek(0)
                    f.truncate()
                    f.write(repr(float(t)))
                    f.flush()

                yield get, put
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def _adapt(self, outcome: str) -> None:
        """Update p and the success streak after a call outcome: "ok", "429" or "fail" (no-op if not adaptive)."""
        if self._p is None:
            return
        if outcome == "ok":
            self._streak += 1
            if self._streak >= self.halve_after:
                new = max(self.p_base, self._p / 2)
                self._n["halvings"] += new != self._p
                self._p, self._streak = new, 0
        elif outcome == "429":
            new = min(self.p_max, 2 * self._p)
            self._n["doublings"] += new != self._p
            self._p, self._streak = new, 0
        else:
            self._streak = 0

    def _adapt_fields(self, p_call) -> dict:
        return {} if p_call is None else {"p_s": p_call, "streak": self._streak}

    def _get_last(self):
        return self._last_start

    def _set_last(self, t):
        self._last_start = t

    def complete(self, prompt: str) -> tuple[str, float]:
        self._n["calls"] += 1
        key = self.cache_key(prompt)
        path = None if self.cache_dir is None else self.cache_dir / f"{key}.json"
        if path is not None and path.exists():
            rec = json.loads(path.read_text())
            self.log.append({**{k: rec[k] for k in ("served_model", "prompt_tokens", "completion_tokens",
                                                    "total_tokens", "latency_s")}, "cached": True, "error": None,
                             "key": key, "inference_latency_ms": 1000.0 * float(rec["latency_s"]),
                             "rate_limit_wait_ms": 0.0})
            self._n["cached"] += 1
            return rec["text"], float(rec["latency_s"])
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        waited, retries, sent, refused = 0.0, 0, 0, False
        p_call = self._p  # p in force when this call is paced
        gap = self.min_interval if self._p is None else self._p
        while True:
            with self._slot() as (get_last, set_last):
                if self.call_cap is not None:  # checked under the flock before every HTTP attempt (retries too)
                    used = self._read_count()
                    if used >= self.call_cap:
                        refused = True
                        break
                    self._write_count(used + 1)
                sent += 1
                last = get_last()
                now = self.clock()
                if last is not None and last > now:
                    last = None  # R1: stored by another boot/clock (a start in the future): ignore it
                if last is not None and gap > 0:
                    w = min(last + gap - now, gap)
                    if w > 0:
                        self.sleep(w)
                        waited += w
                t0 = self.clock()
                set_last(t0)
                self._n["network_attempts"] += 1
                err = None
                try:
                    resp = self.transport(self.url, headers, self._payload(prompt), self.timeout)
                    lat = self.clock() - t0
                    text = resp["choices"][0]["message"]["content"] or ""
                    usage = resp.get("usage") or {}
                except TimeoutError:
                    err, lat, status = "TimeoutError", self.timeout, None
                except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as e:  # failed -> rule
                    # requests' errors are OSError subclasses; malformed responses raise KeyError/IndexError/TypeError
                    lat = self.clock() - t0
                    err, status = type(e).__name__, getattr(getattr(e, "response", None), "status_code", None)
            if err is None:
                break
            if status == 429 and retries < len(self._waits):  # P-043; the lock is released while backing off
                self.sleep(self._waits[retries])
                waited += self._waits[retries]
                retries += 1
                continue
            self._n["failures"] += 1
            self._n["http_429_failures"] += status == 429
            self._adapt("429" if status == 429 else "fail")
            self.log.append({**self._adapt_fields(p_call), "cached": False, "error": err, "http_status": status, "latency_s": lat,
                             "wait_s": waited, "retries": retries, "key": key,
                             "inference_latency_ms": 1000.0 * lat, "rate_limit_wait_ms": 1000.0 * waited})
            return "", lat
        if refused:  # the cap is reached: no request was sent; not a failure (spec 19.6b (0), tests (8), (10), (11))
            self._n["budget_refused"] += 1
            self.log.append({**self._adapt_fields(p_call), "cached": False, "error": "budget_cap", "http_status": None, "latency_s": 0.0,
                             "wait_s": waited, "retries": max(0, sent - 1), "key": key,
                             "inference_latency_ms": 0.0, "rate_limit_wait_ms": 1000.0 * waited})
            return BudgetRefusal()
        rec = {"text": text, "latency_s": lat, "served_model": resp.get("model"),
               "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
               "total_tokens": usage.get("total_tokens")}
        if path is not None:
            path.write_text(json.dumps(rec))
        self._adapt("ok")
        self.log.append({**{k: v for k, v in rec.items() if k != "text"}, **self._adapt_fields(p_call),
                         "cached": False, "error": None,
                         "http_status": None, "wait_s": waited, "retries": retries, "key": key,
                         "inference_latency_ms": 1000.0 * lat, "rate_limit_wait_ms": 1000.0 * waited})
        self._n["successes"] += 1
        return text, lat


class RealLLMArbiter(LLMArbiter):
    """LLM slow loop with a real client; validation, TTL and the rule fallback are done by ArbiterRuntime."""

    def __init__(self, client, rule, variant: str = "P2", ttl_hint: int = 3, reference: dict | None = None):
        super().__init__(client, rule)
        self.variant, self.ttl_hint, self.reference = variant, int(ttl_hint), reference

    def decide(self, summary: dict) -> tuple[str, float]:
        from uavmec.control.arbiter import build_prompt

        return self.client.complete(build_prompt(summary, self.variant, self.ttl_hint, self.reference))
