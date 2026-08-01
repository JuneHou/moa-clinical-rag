"""
OpenRouter API client — drop-in replacement for GPTClient/ARCClient.

OpenRouter (https://openrouter.ai/api/v1) is a pay-per-token, OpenAI-SDK-compatible
serverless inference API (NOT GPU rental). This wrapper exposes the same
`.generate(prompt, max_tokens, temperature) -> str` interface as
KARE/gpt/src/gpt_utils.py:GPTClient and DAIH/experiments/arc_client.py:ARCClient,
so process_sample_condition_a() and the single-agent loop accept it unchanged.

Unlike ARCClient it is THREAD-SAFE (the OpenAI SDK handles concurrent .create()
calls; the call counter is lock-guarded), so callers can drive it from a thread
pool to parallelize generation across samples — the whole point of using a hosted
API instead of one local GPU.

Model: qwen/qwen-2.5-7b-instruct  (≈$0.04/1M input, $0.10/1M output).

Auth: export OPENROUTER_API_KEY=...   (or pass api_key=...).

Provider pinning (optional, for scientific consistency): pass a `provider` dict
that becomes extra_body["provider"], e.g. {"order": ["DeepInfra"],
"allow_fallbacks": False} to pin one host, or {"quantizations": ["fp16","bf16"]}
to forbid quantized variants. If None, OpenRouter routes by its default policy.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Optional

from openai import OpenAI

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OR_MODEL = "qwen/qwen-2.5-7b-instruct"


class OpenRouterClient:
    """Thread-safe .generate()-compatible client for OpenRouter."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_OR_MODEL,
        max_retries: int = 6,
        base_url: str = OPENROUTER_BASE_URL,
        provider: Optional[dict] = None,
        timeout: float = 180.0,
        max_output_tokens: int = 8192,
    ):
        # qwen-2.5-7b context is 32768 total. Callers (run_condition_A) hardcode
        # max_tokens=32768, which OpenRouter treats as an OUTPUT reservation ->
        # input+32768 > 32768 -> 400. Cap the output budget; observed inputs are
        # only ~2-4k tokens and outputs ~0.5-1.5k, so 8192 is safe and generous.
        self.max_output_tokens = max_output_tokens
        self.api_key = (api_key or os.environ.get("OPENROUTER_API_KEY")
                        or os.environ.get("OPENROUTER_KEY"))
        if not self.api_key:
            raise ValueError("OpenRouter API key not set (OPENROUTER_API_KEY env var or api_key=).")
        masked = self.api_key[:8] + "..." + self.api_key[-4:] if len(self.api_key) > 12 else "***"
        print(f"[OpenRouterClient] key={masked} model={model} provider={provider}", flush=True)

        self.model = model
        self.max_retries = max_retries
        self.provider = provider
        self.client = OpenAI(api_key=self.api_key, base_url=base_url, timeout=timeout)
        self._lock = threading.Lock()
        self._n = 0

    @property
    def n_calls(self) -> int:
        with self._lock:
            return self._n

    def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: float = 0.7,
    ) -> str:
        """Single-turn completion. Thread-safe. Returns "" on terminal failure
        (matches GPTClient so downstream None/empty checks still work)."""
        messages = [{"role": "user", "content": prompt}]
        kw = dict(model=self.model, messages=messages, temperature=temperature)
        # Clamp output to fit the context window (see __init__ note).
        kw["max_tokens"] = min(max_tokens or self.max_output_tokens, self.max_output_tokens)
        if self.provider:
            kw["extra_body"] = {"provider": self.provider}

        last_err = None
        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(**kw)
                content = (resp.choices[0].message.content or "") if resp.choices else ""
                with self._lock:
                    self._n += 1
                if not content.strip():
                    finish = getattr(resp.choices[0], "finish_reason", "?") if resp.choices else "no-choices"
                    print(f"[OpenRouterClient WARN] empty content (finish={finish}) "
                          f"attempt {attempt + 1}; prompt_len={len(prompt)}", flush=True)
                    # treat empty as a soft failure worth one retry, then accept
                    if attempt < self.max_retries - 1:
                        time.sleep(min(30, 2 ** attempt))
                        continue
                return content
            except Exception as e:
                last_err = e
                backoff = min(60, 2 ** attempt)
                print(f"[OpenRouterClient retry {attempt + 1}/{self.max_retries}] "
                      f"{type(e).__name__}: {str(e)[:200]} — sleeping {backoff}s", flush=True)
                time.sleep(backoff)
        print(f"[OpenRouterClient FAILED] after {self.max_retries} retries: {last_err}", flush=True)
        return ""


if __name__ == "__main__":
    c = OpenRouterClient()
    print("response:", repr(c.generate("Say 'hello' in one word.", max_tokens=16, temperature=0.0)))
    print(f"total calls: {c.n_calls}")
