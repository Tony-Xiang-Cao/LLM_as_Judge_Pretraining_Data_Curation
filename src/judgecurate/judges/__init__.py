"""Judge backends: offline heuristic, real Claude API, and a caching wrapper."""

from .base import Judge
from .cached import CachedJudge
from .heuristic import HeuristicJudge, extract_features

__all__ = ["Judge", "HeuristicJudge", "CachedJudge", "extract_features", "get_judge"]


def get_judge(name: str = "heuristic", **kwargs) -> Judge:
    """Factory for judges by name: ``heuristic`` | ``anthropic``.

    The ``anthropic`` backend is imported lazily so the SDK is only required
    when it is actually requested.
    """
    name = name.lower()
    if name in ("heuristic", "offline", "rule_judge"):
        return HeuristicJudge(**kwargs)
    if name in ("anthropic", "claude", "llm"):
        from .anthropic_judge import AnthropicJudge  # lazy optional dependency

        return AnthropicJudge(**kwargs)
    raise ValueError(f"unknown judge backend: {name!r}")
