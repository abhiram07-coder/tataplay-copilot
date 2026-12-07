"""llm_client.py -- one reliable function for chat-completion calls.

Default: the offline mock (mock_llm.post). Set LLM_MODE=live to send the same payload with requests.post to a real
OpenRouter-style endpoint; the key is read from the environment variable LLM_API_KEY (keep it in an untracked .env file,
never in code). Optional: LLM_URL to override the live URL.
"""
import os
import time

import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"
STATS = {"rate_limited": 0, "length": 0}        # counters the demos and reports read


class LLMError(RuntimeError):
    """Raised for a non-retryable HTTP error (400, 401, 404, ...) or when retries are exhausted."""

    def __init__(self, status_code, message):
        super().__init__(f"LLM request failed with status {status_code}: {message}")
        self.status_code = status_code


def reset_stats():
    """Zero the rate-limit and length counters."""
    STATS["rate_limited"] = 0
    STATS["length"] = 0


def _transport():
    """Return (post_function, url, api_key) for the current mode (mock by default, live if LLM_MODE=live)."""
    if os.environ.get("LLM_MODE", "mock").lower() == "live":
        import requests                                     # only needed in live mode
        key = os.environ.get("LLM_API_KEY", "")
        if not key:
            raise LLMError(401, "LLM_MODE=live but LLM_API_KEY is not set")
        return requests.post, os.environ.get("LLM_URL", LIVE_URL), key
    return mock_llm.post, mock_llm.URL, "mock-key"


def call_llm(messages, temperature=0.0, max_tokens=300, url=None, api_key=None):
    """Send a chat-completion request and return the reply text.

    messages: list of {"role": ..., "content": ...}. Retries only on 429 (at most 3 retries, waiting
    BASE_DELAY * 2**n seconds before retry n). Raises LLMError at once for 400/401/404 and other errors.
    url/api_key override the configured values (used by the demos; api_key="" sends no Authorization header)."""
    post, default_url, default_key = _transport()
    url = url or default_url
    key = default_key if api_key is None else api_key
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    payload = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    for n in range(MAX_RETRIES + 1):
        resp = post(url, headers=headers, json=payload, timeout=60)
        if resp.status_code == 200:
            choice = resp.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                STATS["length"] += 1
                print(f"[llm_client] note: reply cut off at max_tokens={max_tokens} (finish_reason=length)")
            return choice["message"]["content"]
        if resp.status_code == 429 and n < MAX_RETRIES:
            STATS["rate_limited"] += 1
            time.sleep(BASE_DELAY * 2 ** n)
            continue
        try:
            msg = resp.json().get("error", {}).get("message", "")
        except Exception:
            msg = resp.text
        raise LLMError(resp.status_code, msg)
    raise LLMError(429, "rate limited after all retries")


def lc_messages_to_dicts(prompt_value):
    """Convert a LangChain prompt value into the role/content dicts call_llm expects."""
    roles = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": roles[m.type], "content": m.content} for m in prompt_value.to_messages()]


def llm_runnable(prompt_value):
    """Plain function for LangChain pipes: prompt value in, reply text out."""
    return call_llm(lc_messages_to_dicts(prompt_value))
