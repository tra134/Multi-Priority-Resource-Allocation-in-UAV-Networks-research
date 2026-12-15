"""Local GGUF client for the M4'-LocalLLM arm, dev slice only (A-83): llama.cpp (llama-cpp-python) on CPU.

Same interface as `residual_m2.LocalQwenClient`: complete(prompt) -> (text, latency_s), one record per call in `log`.
Greedy decoding (temperature 0), max_new_tokens = 64, the prompt as the only user message (the model's own chat
template, as the transformers client does). The KV cache is reset before each call so that the latency of one call
does not depend on the previous one. Any failure returns ("", latency) and is logged, so the runtime falls back to the
rule. `llama` may be injected (tests); otherwise the model is loaded from `model_path`.
"""

from __future__ import annotations

import time

MAX_NEW_TOKENS = 64


class LocalGGUFClient:
    def __init__(self, model_path=None, llama=None, max_new_tokens: int = MAX_NEW_TOKENS, n_threads: int = 4,
                 n_ctx: int = 2048, clock=time.perf_counter):
        if llama is None:
            if model_path is None:
                raise ValueError("need model_path or an injected llama backend")
            from llama_cpp import Llama

            llama = Llama(model_path=str(model_path), n_ctx=int(n_ctx), n_threads=int(n_threads), seed=0, verbose=False)
        self.llama, self.max_new_tokens, self._clock, self.log = llama, int(max_new_tokens), clock, []

    def complete(self, prompt: str):
        reset = getattr(self.llama, "reset", None)
        t0 = self._clock()
        try:
            if reset is not None:
                reset()
            out = self.llama.create_chat_completion(messages=[{"role": "user", "content": prompt}], temperature=0.0,
                                                    max_tokens=self.max_new_tokens)
            text = out["choices"][0]["message"]["content"] or ""
            usage = out.get("usage") or {}
            err, n_in, n_out = None, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        except Exception as e:  # noqa: BLE001 (backend error): reported, runtime falls back
            text, err, n_in, n_out = "", type(e).__name__, 0, 0
        lat = self._clock() - t0
        self.log.append({"prompt": prompt, "text": text, "inference_latency_ms": lat * 1000.0, "error": err,
                         "tokens_in": n_in, "tokens_out": n_out})
        return text, lat
