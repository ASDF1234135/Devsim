"""OpenAI-compatible chat client shared by the model scripts: local servers (vLLM, Ollama) and hosted LLM APIs.

Hosted APIs differ in which optional parameters they accept, so a request rejected for one of them is
adjusted and resent; the adjustment is remembered and recorded.
"""
import json, os, sys
from urllib.parse import urlparse
from openai import BadRequestError, OpenAI

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
OPTIONAL = ("temperature", "seed", "response_format", "reasoning_effort")
REFUSED = ("unsupported", "not supported", "does not support", "unrecognized", "unknown parameter",
           "extra inputs are not permitted", "not permitted", "deprecated")
adjusted = set()  # parameter changes this endpoint forced on us


def require_consent(url):
    """SWE-chat is gated, user-written data: never send it off this machine by accident."""
    if urlparse(url).hostname not in LOCAL_HOSTS and os.environ.get("ALLOW_REMOTE_DATA") != "1":
        sys.exit(f"{url} is not a local address. Prompts contain gated SWE-chat user text (only regex-masked). "
                 "Check the dataset's access terms and the provider's data retention, then set ALLOW_REMOTE_DATA=1.")


def make_client():
    url = os.environ["GOAL_CARD_BASE_URL"]
    require_consent(url)
    return OpenAI(base_url=url, api_key=os.environ.get("GOAL_CARD_API_KEY") or "local",
                  timeout=float(os.environ.get("GOAL_CARD_TIMEOUT_S", 900)),
                  max_retries=int(os.environ.get("GOAL_CARD_MAX_RETRIES", 6)))  # hosted APIs rate-limit


def too_long(e):
    """The "prompt exceeds the context window" error, as worded by vLLM, OpenAI and Anthropic."""
    return any(k in str(e).lower() for k in ("context length", "context_length", "context window", "prompt is too long"))


def _request(params):
    p = dict(params)
    if "max_completion_tokens" in adjusted and "max_tokens" in p:
        p["max_completion_tokens"] = p.pop("max_tokens")
    for name in OPTIONAL:
        if "-" + name in adjusted:
            p.pop(name, None)
    effort = p.pop("reasoning_effort", None) or (os.environ.get("GOAL_CARD_REASONING_EFFORT")
                                                 if "-reasoning_effort" not in adjusted else None)
    if effort:
        p["extra_body"] = {"reasoning_effort": effort}
    return p


def _adjust(message, sent):
    """Record a fix for a parameter the endpoint rejected. False if there is nothing left to change."""
    m = message.lower()
    if "max_completion_tokens" in m and "max_tokens" in sent:
        adjusted.add("max_completion_tokens")
        return True
    if any(w in m for w in REFUSED):
        present = set(sent) | set(sent.get("extra_body", {}))
        for name in OPTIONAL:
            if name in m and name in present:
                adjusted.add("-" + name)
                return True
    return False


def chat(client, **params):
    while True:
        sent = _request(params)
        try:
            return client.chat.completions.create(**sent)
        except BadRequestError as e:
            if too_long(e) or not _adjust(str(e), sent):
                raise
            print(f"endpoint rejected a parameter; now using adjustments {sorted(adjusted)}", flush=True)


def extract_json(text):
    """The JSON object in a reply; hosted models may wrap it in prose or a code fence."""
    text = text or ""
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


if __name__ == "__main__":
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert _adjust("Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead.", {"max_tokens": 1})
    assert _request({"max_tokens": 5}) == {"max_completion_tokens": 5}
    assert _adjust("Unsupported value: 'temperature' does not support 0", {"temperature": 0})
    assert "temperature" not in _request({"temperature": 0})
    assert not _adjust("Unsupported value: 'temperature' does not support 0", {})  # already dropped: no loop
    assert not _adjust("invalid model name", {"seed": 0})
    adjusted.clear()
    os.environ.pop("ALLOW_REMOTE_DATA", None)
    require_consent("http://127.0.0.1:8000/v1")
    try:
        require_consent("https://api.openai.com/v1")
        raise AssertionError("remote endpoint allowed without consent")
    except SystemExit:
        pass
    print("ok")
