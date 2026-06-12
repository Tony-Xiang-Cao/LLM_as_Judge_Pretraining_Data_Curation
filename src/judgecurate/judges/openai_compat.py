"""OpenAICompatibleJudge — an LLM-as-Judge for any OpenAI-compatible API.

The OpenAI Chat Completions protocol has become the lingua franca of LLM
serving: besides OpenAI itself, open-weight models served by vLLM, Ollama,
llama.cpp, Together, Fireworks, etc. all expose the same endpoint. This one
backend therefore covers both closed models (e.g. ``gpt-4o-mini``) and
open-weight judges (e.g. ``Llama-3.1-70B-Instruct``, ``Qwen2.5-72B-Instruct``)
— just point ``base_url`` at the server.

Examples::

    OpenAICompatibleJudge()                                   # OpenAI, gpt-4o-mini
    OpenAICompatibleJudge(model="llama3.1:70b",
                          base_url="http://localhost:11434/v1",
                          response_format="json_object")      # Ollama
    OpenAICompatibleJudge(model="Qwen/Qwen2.5-72B-Instruct",
                          base_url="http://localhost:8000/v1")  # vLLM

Design choices mirror :class:`~judgecurate.judges.anthropic_judge.AnthropicJudge`:

* **Structured output** — by default the response is constrained with a strict
  ``json_schema`` response format built from the taxonomy. Servers that only
  support JSON mode can pass ``response_format="json_object"`` (the rubric
  prompt already names every field), or ``"none"`` to rely on prompting alone;
  a tolerant extractor strips code fences either way.
* **Range clamping** — schema constraints do not enforce numeric bounds, so
  scores are re-clamped to ``0..5`` in :class:`~judgecurate.schema.JudgeScores`.
* **Consistency calibration** — a per-round nonce keeps multi-round sampling
  from collapsing to byte-identical requests on deterministic serving paths.

``openai`` is imported lazily, so importing :mod:`judgecurate` never requires
the SDK to be installed, and injecting a fake ``client`` needs no SDK at all.
"""

from __future__ import annotations

import json
from typing import Optional

from ..prompts import SYSTEM_PROMPT, build_user_prompt, judge_json_schema
from ..schema import JudgeOutput, JudgeScores
from .base import Judge

DEFAULT_MODEL = "gpt-4o-mini"


def _extract_json(raw: str) -> str:
    """Return the JSON object embedded in ``raw`` (tolerates code fences)."""
    s = raw.strip()
    if s.startswith("```"):
        s = s.split("```")[1]
        if s.startswith("json"):
            s = s[4:]
        s = s.strip()
    start, end = s.find("{"), s.rfind("}")
    if start >= 0 and end > start:
        return s[start:end + 1]
    return s


class OpenAICompatibleJudge(Judge):
    """LLM-as-Judge over the OpenAI Chat Completions protocol.

    Works against api.openai.com and any OpenAI-compatible server
    (vLLM, Ollama, llama.cpp, Together, …) via ``base_url``.
    """

    name = "openai-compatible"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 512,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.7,
        response_format: str = "json_schema",
        client: Optional[object] = None,
    ) -> None:
        if response_format not in ("json_schema", "json_object", "none"):
            raise ValueError(f"unknown response_format: {response_format!r}")
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.response_format = response_format
        self._schema = judge_json_schema()
        if client is not None:
            self._client = client
        else:
            try:
                import openai  # noqa: WPS433 (lazy, optional dependency)
            except ImportError as exc:  # pragma: no cover - exercised only without SDK
                raise ImportError(
                    "OpenAICompatibleJudge requires the 'openai' package. "
                    "Install it with: pip install judgecurate[openai]"
                ) from exc
            # Local servers ignore the key but the SDK requires a non-empty one.
            if api_key is None and base_url is not None:
                api_key = "not-needed"
            self._client = openai.OpenAI(api_key=api_key, base_url=base_url)

    def score_once(self, text: str, round_idx: int = 0) -> JudgeOutput:
        user = build_user_prompt(text)
        if round_idx > 0:
            user += f"\n\n(Independent re-assessment, pass {round_idx + 1}.)"
        kwargs = {}
        if self.response_format == "json_schema":
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "judge_scores", "strict": True, "schema": self._schema},
            }
        elif self.response_format == "json_object":
            kwargs["response_format"] = {"type": "json_object"}
        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            **kwargs,
        )
        raw = response.choices[0].message.content or ""
        data = json.loads(_extract_json(raw))
        scores = JudgeScores.from_dict(data)
        return JudgeOutput(
            scores=scores,
            rationale=str(data.get("rationale", "")),
            raw=raw,
            model=self.model,
        )
