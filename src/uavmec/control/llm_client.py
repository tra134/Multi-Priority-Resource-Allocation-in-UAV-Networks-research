"""Real-LLM client for the slow-loop arbiter (spec 18.8; design 14.4).

OpenAI-compatible chat-completions endpoint configured by `.env` (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL). The key is
never printed, logged, cached or put in repr. temperature 0, JSON-object output, HTTP timeout 2.5 s: a timeout is
reported with latency = timeout, which the ArbiterRuntime treats as a failure (L = 3 > 2 slots) and replaces by the
rule arbiter. Successful answers are cached on disk under sha256(model, system, prompt, parameters), so a repeated
state never triggers a second paid call; the cached latency is returned so that the simulated delay is unchanged.
Every call (cached or not) is appended to `log` with the served model id, token usage, latency and error type.
"""

from __future__ import annotations

import hashlib
import json
import time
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


class OpenAICompatClient:
    def __init__(self, base_url: str, api_key: str, model: str, *, timeout_s: float = 2.5, max_tokens: int = 200,
                 temperature: float = 0.0, cache_dir=None, transport=None, clock=time.perf_counter,
                 system: str = SYSTEM):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._key = api_key
        self.model, self.timeout, self.max_tokens, self.temperature = model, float(timeout_s), int(max_tokens), \
            float(temperature)
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.transport = transport or _requests_transport
        self.clock, self.system = clock, system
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

    def complete(self, prompt: str) -> tuple[str, float]:
        key = self.cache_key(prompt)
        path = None if self.cache_dir is None else self.cache_dir / f"{key}.json"
        if path is not None and path.exists():
            rec = json.loads(path.read_text())
            self.log.append({**{k: rec[k] for k in ("served_model", "prompt_tokens", "completion_tokens",
                                                    "total_tokens", "latency_s")}, "cached": True, "error": None,
                             "key": key})
            return rec["text"], float(rec["latency_s"])
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        t0 = self.clock()
        try:
            resp = self.transport(self.url, headers, self._payload(prompt), self.timeout)
            lat = self.clock() - t0
            text = resp["choices"][0]["message"]["content"] or ""
            usage = resp.get("usage") or {}
        except TimeoutError:
            self.log.append({"cached": False, "error": "TimeoutError", "latency_s": self.timeout, "key": key})
            return "", self.timeout
        except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as e:  # failed decision -> rule
            # requests' errors are OSError subclasses; malformed responses raise KeyError/IndexError/TypeError
            lat = self.clock() - t0
            status = getattr(getattr(e, "response", None), "status_code", None)  # e.g. 429 (P-043)
            self.log.append({"cached": False, "error": type(e).__name__, "http_status": status, "latency_s": lat,
                             "key": key})
            return "", lat
        rec = {"text": text, "latency_s": lat, "served_model": resp.get("model"),
               "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
               "total_tokens": usage.get("total_tokens")}
        if path is not None:
            path.write_text(json.dumps(rec))
        self.log.append({**{k: v for k, v in rec.items() if k != "text"}, "cached": False, "error": None,
                         "key": key})
        return text, lat


class RealLLMArbiter(LLMArbiter):
    """LLM slow loop with a real client; validation, TTL and the rule fallback are done by ArbiterRuntime."""

    def __init__(self, client, rule, variant: str = "P2", ttl_hint: int = 3, reference: dict | None = None):
        super().__init__(client, rule)
        self.variant, self.ttl_hint, self.reference = variant, int(ttl_hint), reference

    def decide(self, summary: dict) -> tuple[str, float]:
        from uavmec.control.arbiter import build_prompt

        return self.client.complete(build_prompt(summary, self.variant, self.ttl_hint, self.reference))
