"""Minimal client for any OpenAI-compatible chat endpoint. Standard library only.

Configured entirely by environment variables (or .env), so switching between a
hosted model and a local one needs no code change:

    # Hosted (default): NVIDIA's free endpoint
    NVIDIA_API_KEY=nvapi-...

    # Local: Ollama, vLLM, or anything else that speaks the OpenAI API
    NAVIGATOR_LLM_BASE=http://127.0.0.1:11434/v1
    NAVIGATOR_LLM_KEY=ollama
    NAVIGATOR_LLM_MODEL=gemma3:12b

Model IDs on the NVIDIA endpoint get renamed to dated variants, so
NAVIGATOR_LLM_MODEL is treated as a prefix and resolved against /v1/models
on first use (an exact match wins). Local servers should set it exactly.

Run: python -m navigator.llm    (prints the resolved model and a one-word test reply)
"""
import json
import os
import time
import urllib.error
import urllib.request

from navigator import config

config.load_dotenv()

BASE = os.environ.get("NAVIGATOR_LLM_BASE", "https://integrate.api.nvidia.com/v1").rstrip("/")
KEY = os.environ.get("NAVIGATOR_LLM_KEY") or os.environ.get("NVIDIA_API_KEY", "")
# kimi-k3 answered in ~3 s when measured on 2026-10-14; other hosted ids hung or 404'd.
MODEL_PREFIX = os.environ.get("NAVIGATOR_LLM_MODEL", "moonshotai/kimi-k3")

# Reasoning models spend 30-40 s thinking before answering a 1,500-token evidence
# prompt; with thinking off, kimi-k3 answers in ~3.5 s. NAVIGATOR_LLM_THINKING=1 turns it back on.
NO_THINKING = {} if os.environ.get("NAVIGATOR_LLM_THINKING") == "1" else {"thinking": {"type": "disabled"}}

RETRY_STATUSES = (429, 500, 502, 503, 529)
MAX_ATTEMPTS = 4

_resolved_model = None


def _request(path, payload=None, timeout=120):
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        f"{BASE}{path}", data=data, method="POST" if data else "GET",
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    for attempt in range(MAX_ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code in RETRY_STATUSES and attempt < MAX_ATTEMPTS - 1:
                time.sleep(2 ** attempt)  # 1, 2, 4 s backoff
                continue
            raise RuntimeError(f"LLM HTTP {error.code}: {error.read()[:300]!r}") from None


def model():
    """The model ID to use: an exact match for MODEL_PREFIX, else the newest ID starting with it."""
    global _resolved_model
    if _resolved_model is None:
        ids = [m["id"] for m in _request("/models")["data"]]
        if MODEL_PREFIX in ids:
            _resolved_model = MODEL_PREFIX
        else:
            matches = sorted(i for i in ids if i.startswith(MODEL_PREFIX))
            if not matches:
                raise RuntimeError(f"No model matches {MODEL_PREFIX!r}; set NAVIGATOR_LLM_MODEL.")
            _resolved_model = matches[-1]
    return _resolved_model


def use_model(prefix):
    """Switch models for the rest of the process (used by the eval judge)."""
    global MODEL_PREFIX, _resolved_model
    MODEL_PREFIX, _resolved_model = prefix, None


def chat(messages, temperature=0.0, max_tokens=1500):
    """messages: [{"role": "system" | "user" | "assistant", "content": str}] -> reply text."""
    if not KEY:
        raise RuntimeError("Set NVIDIA_API_KEY or NAVIGATOR_LLM_KEY (see .env.example).")
    body = {"model": model(), "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    try:
        reply = _request("/chat/completions", {**body, **NO_THINKING})
    except RuntimeError as error:
        # Local servers may reject the vendor-specific "thinking" field; retry without it.
        if "HTTP 400" not in str(error) or not NO_THINKING:
            raise
        reply = _request("/chat/completions", body)
    return (reply["choices"][0]["message"].get("content") or "").strip()


if __name__ == "__main__":
    print("model:", model())
    print(chat([{"role": "user", "content": "Reply with the single word READY."}], max_tokens=5))
