"""AnthropicJudge — a real LLM-as-Judge backed by the Claude API.

This backend plugs a production LLM into the *exact same* pipeline the offline
:class:`~judgecurate.judges.heuristic.HeuristicJudge` runs, so you can develop
and test for free offline and then flip to a real judge by changing one line.

Design choices (see the Claude API reference):

* **Structured output** — the response is constrained to
  :func:`judgecurate.prompts.judge_json_schema` via ``output_config.format``,
  guaranteeing parseable JSON. We still clamp to ``0..5`` in code because the
  Structured Outputs feature does not enforce numeric bounds.
* **Default model** ``claude-haiku-4-5`` — judging is a cheap, high-volume
  classification task; Haiku is the cost/latency-appropriate default. Pass any
  model id to override.
* **Prompt caching** — the (large, fixed) rubric system prompt is marked
  ``cache_control: ephemeral`` so repeated judging reuses the cached prefix.
* **Consistency calibration** — multiple rounds rely on the model's natural
  sampling variance (sampling params are not used on current models).

``anthropic`` is imported lazily, so importing :mod:`judgecurate` never requires
the SDK to be installed.
"""

from __future__ import annotations

import json
from typing import Optional

from ..prompts import SYSTEM_PROMPT, build_user_prompt, judge_json_schema
from ..schema import JudgeOutput, JudgeScores
from .base import Judge

DEFAULT_MODEL = "claude-haiku-4-5"


class AnthropicJudge(Judge):
    """LLM-as-Judge using the Anthropic Messages API with structured output."""

    name = "anthropic"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 512,
        api_key: Optional[str] = None,
        client: Optional[object] = None,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self._schema = judge_json_schema()
        if client is not None:
            self._client = client
        else:
            try:
                import anthropic  # noqa: WPS433 (lazy, optional dependency)
            except ImportError as exc:  # pragma: no cover - exercised only without SDK
                raise ImportError(
                    "AnthropicJudge requires the 'anthropic' package. "
                    "Install it with: pip install judgecurate[judge]"
                ) from exc
            self._client = anthropic.Anthropic(api_key=api_key)

    def score_once(self, text: str, round_idx: int = 0) -> JudgeOutput:
        # Vary the user turn per round: byte-identical requests can return
        # byte-identical scores on deterministic serving paths, which would make
        # multi-round consistency calibration a no-op. The nonce sits *after*
        # the cached system prefix, so prompt caching is unaffected.
        user = build_user_prompt(text)
        if round_idx > 0:
            user += f"\n\n(Independent re-assessment, pass {round_idx + 1}.)"
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[{
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }],
            messages=[{"role": "user", "content": user}],
            output_config={"format": {"type": "json_schema", "schema": self._schema}},
        )
        raw = next((b.text for b in response.content if getattr(b, "type", None) == "text"), "")
        data = json.loads(raw)
        scores = JudgeScores.from_dict(data)
        return JudgeOutput(
            scores=scores,
            rationale=str(data.get("rationale", "")),
            raw=raw,
            model=self.model,
        )
