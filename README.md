# judgecurate — LLM-as-Judge for Pretraining Data Curation

[![CI](https://github.com/Tony-Xiang-Cao/LLM_as_Judge_Pretraining_Data_Curation/actions/workflows/ci.yml/badge.svg)](https://github.com/Tony-Xiang-Cao/LLM_as_Judge_Pretraining_Data_Curation/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)
[![Zero core deps](https://img.shields.io/badge/core-zero%20dependencies-success.svg)](pyproject.toml)

A small, **dependency-free** reference implementation of *knowledge-systematized data
governance*: an LLM-as-Judge scores every text sample on five knowledge attributes,
the scores are consistency-calibrated and fused with a risk penalty into a single
governance score, and a **keep / review / filter** decision is closed with a
feedback loop that calibrates thresholds against human-validated labels.

It turns the conceptual framework of *"Systematization of Knowledge: LLM-as-Judge for
Pretraining Data Curation"* into runnable, tested code — every equation maps to a
function — plus a reproducible CPU-only benchmark and an upload-ready Hugging Face
dataset.

<p align="center">
  <img src="paper/figures/framework.svg" alt="LLM-as-Judge data-governance closed loop" width="820">
</p>

## Why this exists

LLM-as-Judge data filtering is now standard practice — FineWeb-Edu distilled a
Llama‑3‑70B 0–5 *educational* score into a classifier, QuRating rates four quality
axes, DCLM trained a fastText quality filter, Ask‑LLM prompts an instruction model
per document (see [Related work](#related-work)). What's usually missing is a
**single small, transparent, end-to-end implementation** of the *whole* governance
loop — multi-attribute rubric → structured scoring → calibration → risk-aware fusion
→ three-way decision → feedback — that you can read in an afternoon, run with no GPU
and no API key, and swap a real model into without changing anything else.

That's what `judgecurate` is.

## Highlights

- **Five-attribute taxonomy** with anchored 0–5 rubrics: knowledge density, domain
  relevance, factual consistency, semantic completeness, and a risk *penalty*
  attribute ([`docs/taxonomy.md`](docs/taxonomy.md)).
- **Pluggable judges, one interface — any LLM API.** `HeuristicJudge` (deterministic,
  offline, zero deps) for development and tests; `AnthropicJudge` (Claude) and
  `OpenAICompatibleJudge` (OpenAI, or open-weight models like Llama 3.1 / Qwen2.5
  served via vLLM / Ollama / any OpenAI-compatible endpoint) for production, both
  with structured JSON output; `PanelJudge` for a **jury of diverse judges** (PoLL) —
  same pipeline, one-line swap.
- **Faithful engine.** Consistency calibration, weighted fusion, risk penalty + hard
  safety gate, optional **confidence-gated abstention** (Trust-or-Escalate),
  retention weighting, and feedback-driven threshold calibration — each mapped to an
  equation in [the paper](paper/paper.md).
- **Modern corpus operators.** MinHash + semantic near-dedup (FineWeb / SemDeDup),
  quality↔diversity selection with a temperature knob (QuRating), and n-gram
  benchmark decontamination — all pure stdlib
  ([`operators.py`](src/judgecurate/operators.py)).
- **Reproducible CPU benchmark.** A deterministic, controlled corpus (with held-out
  marker vocabularies so the offline judge must generalize) + five baselines
  reproduce the method comparison and ablation in minutes.
- **Zero core dependencies.** The engine is pure standard library. `anthropic`,
  `matplotlib`, `pytest`, and `datasets` are optional extras.

## Install

```bash
git clone https://github.com/Tony-Xiang-Cao/LLM_as_Judge_Pretraining_Data_Curation
cd LLM_as_Judge_Pretraining_Data_Curation
pip install -e .                # core engine, no third-party deps
# optional extras:
pip install -e ".[judge]"       # Claude judge (anthropic SDK)
pip install -e ".[openai]"      # OpenAI-compatible judge (OpenAI / vLLM / Ollama / ...)
pip install -e ".[dev]"         # pytest + ruff
```

The core runs with **only the Python standard library** — you can also just put
`src/` on your path and skip installation entirely.

## Quickstart

**1. Score a single document (CLI, offline):**

```bash
python -m judgecurate score "The enzyme catalyzes the reaction. According to the \
1998 study, the rate increased by 40 percent under standard conditions."
# -> {"label": "retain", "score": 0.64, "scores": {...}, ...}
```

**2. Curate a corpus end-to-end (Python):**

```python
from judgecurate import CurationPipeline

pipe = CurationPipeline()                       # offline HeuristicJudge by default
decision = pipe.curate_text("Buy now! Click here for free money. Act now!")
print(decision.label_name, round(decision.score, 2))   # -> filter -0.19

# batch curation: list[Sample] -> list[Decision]
decisions = pipe.curate(my_samples)
```

**3. Run the modern corpus operators** (dedup → decontaminate → judge → diversity-select):

```python
from judgecurate import (MinHashDeduplicator, Decontaminator,
                         diversity_select, PanelJudge)

kept, dropped = MinHashDeduplicator(threshold=0.8).deduplicate(samples)
clean, flagged = Decontaminator(benchmark_texts, n=13).split(kept)
selected = diversity_select(clean, scores, budget=100_000, temperature=0.5)
```

See [`examples/full_pipeline.py`](examples/full_pipeline.py) for the complete flow.

**4. Use a real LLM judge** — any provider works through the same `Judge` interface:

```python
from judgecurate import CurationPipeline
from judgecurate.judges import get_judge

# closed-source APIs
judge = get_judge("anthropic")                          # Claude (claude-haiku-4-5), ANTHROPIC_API_KEY
judge = get_judge("openai")                             # GPT (gpt-4o-mini), OPENAI_API_KEY
# open-weight models behind any OpenAI-compatible server
judge = get_judge("ollama", model="llama3.1:70b")       # Llama 3.1 via Ollama
judge = get_judge("vllm", model="Qwen/Qwen2.5-72B-Instruct",
                  base_url="http://localhost:8000/v1")  # Qwen2.5 via vLLM

pipe = CurationPipeline(judge=judge)
decision = pipe.curate_text(document_text)
```

The judge returns structured JSON constrained to the rubric schema; nothing else in
the pipeline changes.

**5. Reproduce the experiments:**

```bash
python scripts/generate_dataset.py     # write the benchmark + taxonomy
python scripts/run_experiments.py      # method comparison table
python scripts/run_ablation.py         # ablation
python scripts/make_figures.py         # render SVG figures
```

## The five-attribute taxonomy

| Attribute | Field | Range | Role |
|---|---|---|---|
| Knowledge Density | `knowledge_density` | 0–5 | positive |
| Domain Relevance | `domain_relevance` | 0–5 | positive |
| Factual Consistency | `factuality` | 0–5 | positive |
| Semantic Completeness | `semantic_completeness` | 0–5 | positive |
| Risk Level | `risk` | 0–5 | **penalty** |

Full anchored rubrics (0–5 descriptions per attribute) are in
[`docs/taxonomy.md`](docs/taxonomy.md) and machine-readable in
[`docs/taxonomy.json`](docs/taxonomy.json). The judge prompt and JSON schema are
generated from this single source of truth, so the rubric never drifts between code,
docs, and data.

## How it works (equations → code)

<p align="center">
  <img src="paper/figures/mechanism.svg" alt="LLM-as-Judge knowledge discrimination" width="640">
</p>

| Step | Idea | Code |
|---|---|---|
| Discrimination | LLM scores 5 attributes (0–5) as structured JSON | [`judges/`](src/judgecurate/judges), [`prompts.py`](src/judgecurate/prompts.py) |
| Calibration | average `T` rounds; down-weight unstable samples | `c = 1 − mean dispersion` — [`calibration.py`](src/judgecurate/calibration.py) |
| Fusion | `F = c · Σ wⱼ âⱼ` over the 4 positive attributes | [`fusion.py`](src/judgecurate/fusion.py) |
| Governance score | `S = F − λ · r̂` (risk penalty) | [`fusion.py`](src/judgecurate/fusion.py) |
| Decision | risk gate, then `S ≥ τ_high` keep / `S ≤ τ_low` filter / else review | [`decision.py`](src/judgecurate/decision.py) |
| Retention weight | `u = max(0, S) · (1 − r̂)` | [`decision.py`](src/judgecurate/decision.py) |
| Feedback | `τ ← τ + η·(e − e*)`, then base-rate calibration | [`feedback.py`](src/judgecurate/feedback.py) |

## Results (reproducible controlled benchmark)

> **What this is.** Numbers below are a **reference reproduction on a controlled,
> deterministic benchmark** (`mini-curation-bench`), computed by the offline
> `HeuristicJudge` on a CPU in minutes. They are **not** the original paper's
> real-corpus numbers, and they are not a SOTA claim. To avoid a circular benchmark,
> **25% of risk/contradiction signals use held-out paraphrase vocabularies the
> offline judge has never seen** — so the judge must generalize, and its numbers are
> a *conservative* stand-in for a real LLM judge. See
> [Limitations](#limitations-and-honest-framing).

Mean over 5 seeds, 3000 samples (7:2:1 governance/validation/test), macro-F1 of the
three-way curation decision against gold labels:

| Method | Labels used | Agreement | Macro-F1 |
|---|---|---|---|
| Rule-based | none | 0.651 | 0.467 |
| Embedding-based | 2100 gold | 0.644 | 0.568 |
| Classifier-based (shallow features) | 2100 gold | 0.785 | 0.608 |
| **Distilled-judge** (student of the judge) | **0 gold** | 0.724 | 0.612 |
| LLM-as-Judge w/o feedback | 0 gold | 0.731 | 0.651 |
| Classifier-based (full features) | 2100 gold | 0.825 | 0.693 |
| **Proposed (Judge + feedback)** | 600 val | 0.785 | **0.694** |
| *Upper bound: full-vocabulary judge* | *600 val* | *0.855* | *0.786* |

<p align="center">
  <img src="paper/figures/method_comparison.svg" alt="Curation quality by method" width="760">
</p>

Three honest takeaways:

1. **The zero-shot judge beats supervised surface filters.** With no gold labels at
   all, the judge (0.651) outperforms a classifier trained on 2100 gold labels over
   shallow features (0.608).
2. **Judge labels are nearly as good as gold labels.** A student classifier distilled
   from the judge's *own* decisions (0.612, zero gold labels) matches the classifier
   trained on gold (0.608) — the FineWeb-Edu / JQL teacher→student recipe, reproduced.
3. **The offline numbers are a floor, not a ceiling.** Giving the judge the held-out
   vocabulary (simulating an LLM that actually understands paraphrases) lifts it to
   0.786 — clearly above every supervised baseline. A fully-supervised full-feature
   classifier (0.693) only *ties* the lexicon-bound judge+feedback (0.694) while
   needing 3.5× more labelled data.

**Feedback attribution** (recorded per seed in `results/method_comparison.json`):
the adopted calibration came from base-rate matching in 3/5 seeds and from the
iterative η-step in 2/5. Base-rate matching requires knowing the validation split's
human-labelled class proportions — a mild oracle the η-step doesn't need — so the
"+feedback" gain (0.651 → 0.694) should be read as "cheap human-labelled validation
feedback", not as the η-rule alone.

**Ablation** — remove one module at a time (mean macro-F1 over 5 seeds):

| Setting | Macro-F1 | Δ vs Full |
|---|---|---|
| − Risk control | 0.595 | −0.099 |
| − Feedback | 0.651 | −0.043 |
| − Attribute weighting | 0.668 | −0.026 |
| − Consistency calibration | 0.687 | −0.007 |
| **Full model** | **0.694** | — |

<p align="center">
  <img src="paper/figures/ablation.svg" alt="Ablation by module removed" width="600">
</p>

Risk control matters most (high-knowledge but unsafe/false samples that only a
rubric-reading judge catches), followed by the feedback loop.

## Dataset

[`data/mini_corpus.jsonl`](data/mini_corpus.jsonl) is the gold-labelled benchmark
(3000 samples across web / encyclopedia / academic / noise sources, with `split`,
`gold_label`, `gold_high_value`, and the latent `gold_attributes`). An upload-ready
Hugging Face copy with a dataset card lives in [`huggingface/`](huggingface/) — see
[`huggingface/README.md`](huggingface/README.md) and `huggingface/upload_to_hub.py`.

## Repository layout

```
src/judgecurate/        the engine (pure stdlib)
  taxonomy.py           five-attribute taxonomy (single source of truth)
  schema.py             dataclasses + governance config
  judges/               HeuristicJudge, AnthropicJudge, OpenAICompatibleJudge, PanelJudge, CachedJudge
  calibration · fusion · decision · feedback   the governance math
  operators.py          dedup, diversity selection, decontamination
  baselines.py          rule / embedding / classifier / distilled baselines
  datagen.py            deterministic benchmark corpus generator
  pipeline.py           end-to-end CurationPipeline
  metrics.py            evaluation metrics (incl. Krippendorff's alpha)
  experiments.py        reproducible comparison + ablation harness
scripts/                generate dataset, run experiments/ablation, make figures, curate
tests/                  60 tests, no network
paper/                  paper.tex (arXiv source) + paper.md + figures
huggingface/            upload-ready dataset + card
docs/                   taxonomy (md + json)
```

## Limitations and honest framing

- **The benchmark is constructed.** Samples are generated by a transparent,
  deterministic process that encodes latent attributes into text (see
  [`datagen.py`](src/judgecurate/datagen.py)). It exists to exercise and verify the
  *pipeline*, not to estimate real-world filtering performance.
- **The offline judge is a heuristic stand-in**, not an LLM. It is fully reproducible
  and shares a documented signal contract with the generator. For real curation, use
  `AnthropicJudge` / `OpenAICompatibleJudge` (or implement the `Judge` interface for
  any model).
- **Reported orderings are defensible by construction, not surprising.** The judge's
  advantage over the classifier comes from attributes a bag-of-statistics model can't
  see (factuality, completeness, risk) — a faithful model of *why* LLM judges help,
  demonstrated rather than asserted.
- We do **not** train a language model or measure downstream task performance here;
  that requires GPUs and is left as the natural next step (the pipeline emits a
  curated, retention-weighted corpus ready for it).

## Related work

- **FineWeb / FineWeb-Edu** (Penedo et al., 2024) — 0–5 educational scoring with a
  70B model distilled into a classifier.
- **QuRating** (Wettig et al., ICML 2024) — pairwise LLM ratings over four quality
  axes; this project's five attributes are a governance-oriented superset.
- **DataComp-LM / DCLM** (Li et al., 2024) — fastText quality filtering at scale.
- **Ask-LLM** (Sachdeva et al., 2024) — zero-shot per-document quality prompting.
- **Data-Juicer** (Chen et al., 2024) & **DataTrove** (HF) — operator-based data
  processing systems.
- **Prometheus 2** (Kim et al., 2024) — open rubric-based evaluator model, a drop-in
  alternative judge backend.
- **PoLL** (Verga et al., 2024) & **Nemotron-CC** (Su et al., 2024) — juries /
  classifier ensembles beat single judges; implemented as `PanelJudge`.
- **SemDeDup** (Abbas et al., 2023), **Lee et al. 2022**, **D4** (Tirumala et al.,
  2023) — dedup + diversification; implemented in `operators.py`.
- **Trust-or-Escalate** (ICLR 2025) — confidence-gated selective judging; implemented
  as the `min_consistency` review gate.
- **JQL** (Ali et al., EMNLP 2025) & **Ultra-FineWeb** (2025) — distill judges into
  lightweight annotators; implemented as `DistilledJudgeBaseline`.
- **LLM-as-a-Judge surveys & studies** (Gu et al., 2024; Li et al., 2024; Yamauchi
  et al., 2025; CALM, Ye et al., 2024) — bias taxonomy and the finding that anchored
  rubrics + sampling-and-averaging make pointwise judging reliable, motivating our
  consistency calibration.

See [`paper/paper.md`](paper/paper.md) for full discussion and references.

## Citation

```bibtex
@software{cao2026judgecurate,
  author = {Cao, Xiang "Tony"},
  title  = {judgecurate: LLM-as-Judge for Pretraining Data Curation},
  year   = {2026},
  url    = {https://github.com/Tony-Xiang-Cao/LLM_as_Judge_Pretraining_Data_Curation},
  note   = {Reference implementation of knowledge-systematized data governance}
}
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
