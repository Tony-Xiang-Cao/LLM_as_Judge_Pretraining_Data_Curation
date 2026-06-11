#!/usr/bin/env python3
"""Generate the mini-curation benchmark + taxonomy artifacts.

Writes:
  data/mini_corpus.jsonl     gold-labelled corpus (all splits, with a `split` field)
  data/taxonomy.json         the five-attribute taxonomy (machine-readable)
  docs/taxonomy.json         same, for the docs site
  huggingface/mini_corpus.jsonl, huggingface/taxonomy.json   upload-ready copies

Everything is deterministic given the seed.
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from judgecurate.datagen import generate_corpus, split_corpus  # noqa: E402
from judgecurate.schema import LABEL_NAMES  # noqa: E402
from judgecurate.taxonomy import to_records  # noqa: E402

SEED = 7
N = 3000


def write_jsonl(path: str, rows) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    corpus = generate_corpus(n=N, seed=SEED)
    splits = split_corpus(corpus)
    split_of = {}
    for name, samples in splits.items():
        for s in samples:
            split_of[s.id] = name

    rows = []
    for s in corpus:
        rows.append({
            "id": s.id,
            "source": s.source,
            "split": split_of[s.id],
            "text": s.text,
            "gold_label": s.gold_label,
            "gold_label_name": LABEL_NAMES[s.gold_label],
            "gold_high_value": bool(s.gold_high_value),
            "gold_attributes": {k: round(v, 1) for k, v in s.gold_attributes.items()},
        })

    taxonomy = to_records()

    write_jsonl(os.path.join(ROOT, "data", "mini_corpus.jsonl"), rows)
    for tax_path in ("data/taxonomy.json", "docs/taxonomy.json"):
        p = os.path.join(ROOT, tax_path)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(taxonomy, fh, indent=2, ensure_ascii=False)

    # Upload-ready Hugging Face copies.
    write_jsonl(os.path.join(ROOT, "huggingface", "mini_corpus.jsonl"), rows)
    with open(os.path.join(ROOT, "huggingface", "taxonomy.json"), "w", encoding="utf-8") as fh:
        json.dump(taxonomy, fh, indent=2, ensure_ascii=False)

    from collections import Counter
    print(f"Wrote {len(rows)} samples (seed={SEED}).")
    print("  splits:", {k: len(v) for k, v in splits.items()})
    print("  sources:", dict(Counter(r["source"] for r in rows)))
    print("  labels:", dict(Counter(r["gold_label_name"] for r in rows)))
    print("  high_value:", sum(r["gold_high_value"] for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
