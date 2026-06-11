"""CachedJudge — memoise judge calls to a JSONL file.

Wrap any judge to persist its per-round outputs keyed by a stable hash of
``(text, round_idx)``. This makes expensive API-backed runs resumable, lets you
ship a small cache of real judge outputs so tests/CI run offline, and keeps
repeated experiments cheap and deterministic.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Dict

from ..schema import JudgeOutput, JudgeScores
from .base import Judge


def _key(text: str, round_idx: int) -> str:
    h = hashlib.blake2b(f"{round_idx}␟{text}".encode("utf-8"), digest_size=16)
    return h.hexdigest()


class CachedJudge(Judge):
    """Caching decorator around any :class:`Judge`."""

    def __init__(self, inner: Judge, path: str, read_only: bool = False) -> None:
        self.inner = inner
        self.name = f"cached:{inner.name}"
        self.path = path
        self.read_only = read_only
        self._cache: Dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                self._cache[rec["key"]] = rec

    def _append(self, rec: dict) -> None:
        if self.read_only:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    def score_once(self, text: str, round_idx: int = 0) -> JudgeOutput:
        k = _key(text, round_idx)
        rec = self._cache.get(k)
        if rec is not None:
            return JudgeOutput(
                scores=JudgeScores.from_dict(rec["scores"]),
                rationale=rec.get("rationale", ""),
                model=rec.get("model", self.inner.name),
            )
        if self.read_only:
            raise KeyError(f"cache miss for key {k} in read-only CachedJudge")

        out = self.inner.score_once(text, round_idx)
        rec = {
            "key": k,
            "round": round_idx,
            "scores": out.scores.to_dict(),
            "rationale": out.rationale,
            "model": out.model,
        }
        self._cache[k] = rec
        self._append(rec)
        return out
