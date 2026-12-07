"""Part D task 1 -- demonstrations of call_llm against the offline mock. Run: python part_d1_client_demo.py"""
import mock_llm
from llm_client import STATS, LLMError, call_llm, reset_stats


def status_of(**kw):
    """Return the HTTP status a call ends with (200 on success)."""
    try:
        call_llm([{"role": "user", "content": "hello"}], **kw)
        return 200
    except LLMError as e:
        return e.status_code


def main():
    """Run demos (a)-(d)."""
    mock_llm.reset()
    print("(a) no Authorization header ->", status_of(api_key=""))
    mock_llm.reset()
    print("(a) wrong URL ->", status_of(url="https://example.com/v1/chat"))

    mock_llm.reset()
    resp = mock_llm.post(mock_llm.URL, headers={"Authorization": "Bearer x"},
                         json={"model": "m", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 3})
    text = call_llm([{"role": "user", "content": "hello"}], max_tokens=3)
    print(f"(b) max_tokens=3 -> finish_reason={resp.json()['choices'][0]['finish_reason']!r}, text={text!r}")

    mock_llm.reset()
    print("(c) alone:", call_llm([{"role": "user", "content": "What is my name?"}]))
    print("(c) with history:", call_llm([{"role": "user", "content": "My name is Asha."},
                                         {"role": "assistant", "content": "Nice to meet you, Asha."},
                                         {"role": "user", "content": "What is my name?"}]))

    mock_llm.reset()
    reset_stats()
    for i in range(30):
        call_llm([{"role": "user", "content": f"hello {i}"}])
    print(f"(d) 30 calls -> rate-limited and recovered: {STATS['rate_limited']}, total calls to post: {mock_llm._state['calls']}")


if __name__ == "__main__":
    main()
