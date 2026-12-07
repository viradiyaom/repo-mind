"""Self-check for provider switching: python test_llm.py (no network)."""
import os

from repo_mind.llm import pick_provider


def run(**env):
    for key in ("LLM_PROVIDER", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
        os.environ.pop(key, None)
    os.environ.update(env)
    try:
        return pick_provider()
    except RuntimeError:
        return "error"


assert run(OPENROUTER_API_KEY="a") == "openrouter"
assert run(ANTHROPIC_API_KEY="b") == "anthropic"
assert run(OPENROUTER_API_KEY="a", ANTHROPIC_API_KEY="b") == "openrouter"
assert run(OPENROUTER_API_KEY="a", LLM_PROVIDER="Anthropic") == "anthropic"
assert run(LLM_PROVIDER="nope") == "error"
assert run() == "error"
print("OK")
