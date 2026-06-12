"""Judge backends: offline heuristic, real LLM APIs, and a caching wrapper.

Real backends share one ``Judge`` interface, so any LLM works:

* ``anthropic`` — Claude via the Anthropic Messages API.
* ``openai`` — any OpenAI-compatible endpoint: OpenAI itself, or open-weight
  models (Llama, Qwen, …) served by vLLM / Ollama / llama.cpp / Together.
"""

from .base import Judge
from .cached import CachedJudge
from .heuristic import HeuristicJudge, extract_features

__all__ = ["Judge", "HeuristicJudge", "CachedJudge", "extract_features", "get_judge"]

#: Aliases for the Ollama default endpoint.
_OLLAMA_BASE_URL = "http://localhost:11434/v1"


def get_judge(name: str = "heuristic", **kwargs) -> Judge:
    """Factory for judges by name.

    ``heuristic`` | ``anthropic`` | ``openai`` (alias ``gpt``, ``vllm``,
    ``ollama``, ``local``). API backends are imported lazily so their SDK is
    only required when actually requested. Extra ``kwargs`` (``model``,
    ``base_url``, ``api_key``, …) are forwarded to the backend.
    """
    name = name.lower()
    if name in ("heuristic", "offline", "rule_judge"):
        return HeuristicJudge(**kwargs)
    if name in ("anthropic", "claude", "llm"):
        from .anthropic_judge import AnthropicJudge  # lazy optional dependency

        return AnthropicJudge(**kwargs)
    if name in ("openai", "openai-compatible", "gpt", "vllm", "ollama", "local"):
        from .openai_compat import OpenAICompatibleJudge  # lazy optional dependency

        if name == "ollama":
            kwargs.setdefault("base_url", _OLLAMA_BASE_URL)
            kwargs.setdefault("response_format", "json_object")
        return OpenAICompatibleJudge(**kwargs)
    raise ValueError(f"unknown judge backend: {name!r}")
