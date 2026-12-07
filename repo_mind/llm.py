"""LLM providers. Pick one with LLM_PROVIDER=openrouter|anthropic (no code change)."""
import json
import os
import urllib.error
import urllib.request

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def pick_provider() -> str:
    """LLM_PROVIDER wins; otherwise whichever API key is set, OpenRouter first."""
    provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if provider:
        if provider not in PROVIDERS:
            raise RuntimeError(f"Unknown LLM_PROVIDER '{provider}'. Use: {', '.join(PROVIDERS)}")
        return provider
    if os.environ.get("OPENROUTER_API_KEY"):
        return "openrouter"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    raise RuntimeError("Set OPENROUTER_API_KEY or ANTHROPIC_API_KEY.")


def call_openrouter(messages: list) -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY env var (get a free key at openrouter.ai).")

    body = json.dumps({
        "model": os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free"),
        "messages": messages,
    }).encode()

    req = urllib.request.Request(
        OPENROUTER_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"OpenRouter error {e.code}: {e.read().decode()}") from None
    return data["choices"][0]["message"]["content"]


# models that accept server-side refusal fallback; others (e.g. Haiku) are sent without it
FALLBACK_MODELS = ("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2")


def call_anthropic(messages: list) -> str:
    import anthropic  # imported here so OpenRouter users don't need it loaded

    model = os.environ.get("ANTHROPIC_MODEL", "claude-opus-5-5")
    extra = {}
    if model.startswith(FALLBACK_MODELS):
        # if the safety classifier declines, the API retries on a fallback model
        extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    try:
        response = anthropic.Anthropic().beta.messages.create(
            model=model, max_tokens=16000, messages=messages, **extra
        )
    except anthropic.APIError as e:
        raise RuntimeError(f"Anthropic error: {e.message}") from None
    if response.stop_reason == "refusal":
        raise RuntimeError("Anthropic declined to answer this request.")
    return "".join(b.text for b in response.content if b.type == "text")


PROVIDERS = {"openrouter": call_openrouter, "anthropic": call_anthropic}


def call_llm(messages: list) -> str:
    return PROVIDERS[pick_provider()](messages)
