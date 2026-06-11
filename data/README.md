# data/

`mini_corpus.jsonl` — the gold-labelled controlled benchmark used by the
experiments (3000 samples, seed 7). Regenerate with:

```bash
python scripts/generate_dataset.py
```

Each line has: `id`, `source`, `split` (governance/validation/test), `text`,
`gold_label` (0/1/2), `gold_label_name`, `gold_high_value`, and `gold_attributes`
(latent 0–5 scores). `taxonomy.json` is the machine-readable five-attribute
taxonomy.

⚠️ **A constructed benchmark, for pipeline validation only** — not real web text
and not for training language models. See [`huggingface/README.md`](../huggingface/README.md)
for the dataset card and intended-use notes.
