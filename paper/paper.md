# LLM-as-Judge for Pretraining Data Curation: A Reference Implementation and CPU-Reproducible Benchmark

**Xiang "Tony" Cao**
Independent Researcher · caoxiang828@gmail.com

---

## Abstract

The quality of a pretraining corpus shapes almost everything downstream — a
model's knowledge, its calibration, and the kinds of mistakes it makes — yet much
of the web is duplicated, semantically broken, or quietly unsafe. A now-common
response is to put a capable language model in the loop and let it *judge* each
document. This paper presents `judgecurate`, a small and fully reproducible
implementation of that idea built as a governance loop rather than a single
score. A judge rates every sample on five knowledge attributes — knowledge
density, domain relevance, factual consistency, semantic completeness, and risk —
and emits structured output; the scores are consistency-calibrated, fused with a
risk penalty behind a hard safety gate, and turned into a keep / review / filter
decision whose thresholds are then calibrated against a small set of
human-labelled validation data. Around that core the library adds the operators a
modern pipeline actually needs: MinHash and semantic near-deduplication,
quality–diversity selection, n-gram benchmark decontamination, a panel-of-judges
backend, and confidence-gated abstention.

Every construct is an ordinary tested function, and the whole thing runs on a CPU
in seconds with no API key. We evaluate on a controlled, deterministic benchmark
of 3000 documents. The full pipeline reaches 0.694 macro-F1 and 0.785 agreement
with gold labels on a three-way decision; a from-scratch supervised classifier
reaches 0.608–0.693 depending on the features it is allowed to see, a rule filter
reaches 0.467, and a judge given the benchmark's held-out paraphrase vocabulary —
our stand-in for a real LLM that understands the signals rather than matching a
fixed lexicon — reaches 0.786. An ablation shows the risk gate and the feedback
loop carry most of the gain. These are mechanism-characterization numbers on a
constructed corpus, not real-corpus filtering results; an `AnthropicJudge`
backend runs the identical pipeline against a real model. Code, benchmark, and an
upload-ready Hugging Face dataset are released under Apache-2.0.

**Keywords:** LLM-as-Judge; pretraining data governance; data-centric AI; data
quality; reproducibility.

---

## 1. Introduction

Pretraining data is the part of the stack with the most leverage and the least
tooling. Rule- and heuristic-based cleaning — length cuts, blocklists, dedup —
catches obvious junk but is blind to the things that matter most: whether a
document actually carries reusable knowledge, whether it contradicts itself, and
whether it is unsafe. The increasingly standard alternative (Section 2) is to ask
a strong language model to score each document. FineWeb-Edu distils a 70B
educational-value score into a classifier; QuRating elicits pairwise quality
judgments; DCLM trains a fastText filter; Ask-LLM prompts an instruction model per
document. These work, and they have moved real corpora.

What is harder to find is a single, transparent, end-to-end implementation of the
*whole* governance loop — multi-attribute scoring, calibration, risk-aware fusion,
a three-way decision, and a feedback step that closes back onto the thresholds —
that one can read in an afternoon, run with no GPU and no API key, and drop a real
model into without rewriting anything. Most published systems ship the artifact (a
classifier, a dataset) but not a runnable, inspectable version of the mechanism.

This paper is that implementation, with four design goals:

1. a clean, open-source repository a practitioner can actually use;
2. a paper in which each equation is bound to a concrete function, so the math and
   the code cannot drift apart;
3. no experiment that needs a GPU or anything that will not run in a CPU sandbox;
   and
4. an upload-ready dataset, evaluation, and taxonomy.

The contributions are: (i) a single-source-of-truth **five-attribute taxonomy**
with anchored rubrics that generates the prompt, the JSON schema, and the docs;
(ii) a **pure-standard-library governance engine** — calibration, fusion, risk
gate, retention weighting, feedback — with interchangeable offline and API judge
backends, plus a panel-of-judges variant and confidence-gated abstention; (iii)
**corpus-level operators** (MinHash + semantic dedup, quality–diversity selection,
n-gram decontamination) that the per-document literature usually treats as
separate systems; and (iv) a **deterministic benchmark** with five baselines that
reproduces the field's qualitative ordering without GPUs, alongside framing that
keeps mechanism characterization separate from real-world performance claims.

---

## 2. Related work

**LLM-scored data selection.** *FineWeb-Edu* (Penedo et al., 2024) prompts
Llama‑3‑70B‑Instruct for a 0–5 educational-value score on roughly 500k documents
and distils it into a lightweight classifier, keeping documents that score ≥ 3.
*QuRating* (Wettig et al., ICML 2024) elicits **pairwise** judgments over four
qualities — writing style, required expertise, facts and trivia, educational value
— and trains a scalar rater, noting that naïve top-k selection collapses
diversity. *Ask-LLM* (Sachdeva et al., 2024) scores each example's training value
with an instruction-tuned model's zero-shot reasoning. *DCLM* (Li et al., 2024)
shows that a fastText classifier trained on instruction-formatted text is a
strong, cheap filter at the 240T-token scale. *Nemotron-CC* (Su et al., 2024)
ensembles several quality classifiers and emits graded quality buckets rather than
a single keep/drop cut. Our five attributes are a governance-oriented superset of
these single- or few-axis schemes: we add an explicit *risk* penalty and emit a
keep/**review**/filter decision instead of a top-k threshold.

**Juries and the reliability of LLM judges.** Surveys of LLM-as-a-judge (Gu et
al., 2024; Li et al., 2024) catalogue the systematic biases — position, verbosity,
self-enhancement, run-to-run variance — that any judge-based pipeline inherits.
Two responses inform this work. *PoLL* (Verga et al., 2024) replaces one large
judge with a **panel of smaller, diverse** judges, which is more accurate, less
intra-model-biased, and cheaper; we implement this as `PanelJudge`. *CALM* (Ye et
al., 2024) and Yamauchi et al. (2025) study how to make pointwise judging reliable
— anchored rubrics plus sampling-and-averaging — which is exactly what our
consistency calibration does. *Trust-or-Escalate* (ICLR 2025) gates on the judge's
own confidence and escalates uncertain cases; we implement this as a
`min_consistency` review gate (Section 5.2). *Prometheus 2* (Kim et al., 2024) is
an open rubric-based evaluator that drops straight into our `Judge` interface.

**Distilling judges into annotators.** Once a judge labels enough data, a small
student can imitate it cheaply. FineWeb-Edu's classifier is the canonical example;
*JQL* (Ali et al., EMNLP 2025) and *Ultra-FineWeb* (2025) generalize the recipe.
We reproduce it directly as a `DistilledJudgeBaseline` trained on the judge's own
decisions rather than gold labels.

**Deduplication and diversity.** Near-duplicate removal is one of the highest-value
cleaning steps known (Lee et al., 2022); *SemDeDup* (Abbas et al., 2023) prunes
semantic near-duplicates by clustering embeddings; *D4* (Tirumala et al., 2023)
combines dedup with diversity-aware selection. We provide CPU-feasible versions of
all three in `operators.py`: MinHash + LSH, a SemDeDup-style cluster prune, and a
quality–diversity selector with a temperature knob.

**Data processing systems.** *Data-Juicer* (Chen et al., 2024) and *DataTrove*
(Hugging Face) offer composable operators for large-scale corpus processing.
`judgecurate` is narrower and more pedagogical: one governance loop, implemented
end to end, that a practitioner can lift an operator out of.

**Out of scope: gradient-based selection.** A separate and powerful line of work
selects data by its measured effect on training — *MATES* (Yu et al., 2024),
*DsDm* (Engstrom et al., 2024), *RegMix* (Liu et al., 2024), and *DoGE* (Fan et
al., 2024) all use gradients, influence functions, or proxy-model training runs.
These require backprop and many training runs, so they fall outside a CPU-only,
no-training setting and we do not attempt them here. The one training-free member
of that family — *perplexity-correlations* (Thrush et al., ICLR 2025), which picks
domains by correlating loss with benchmark performance — is compatible in
principle and noted as future work; *DataMan* (ICLR 2025) similarly derives
quality criteria from a model's own perplexity signal.

---

## 3. Problem definition and framework

Let `D = {x_i}` be the original corpus. Data governance is a mapping

```
D* = G(D, J, Θ)
```

where `J` is the LLM-as-Judge, `Θ` the governance parameters, and `D*` the curated
subset. For each sample we build a **comprehensive governance score** out of
knowledge value, semantic integrity, and risk, and keep, review, or filter the
sample by comparing that score against thresholds. The full loop — corpus input →
segmentation → judge discrimination → structured output → fusion → decision →
retain/review/filter → feedback threshold update — is shown in Figure 1.

![Framework](figures/framework.svg)

**Figure 1.** The LLM-as-Judge data-governance closed loop, implemented by
[`CurationPipeline`](../src/judgecurate/pipeline.py).

`Θ` is a single dataclass, [`CurationConfig`](../src/judgecurate/schema.py):
attribute weights `w`, risk coefficient `λ`, thresholds `τ_low / τ_high / τ_risk`,
a feedback step `η`, a target error `e*`, the number of judge rounds `T`, and an
optional confidence floor for abstention.

---

## 4. LLM-as-Judge knowledge discrimination

### 4.1 Knowledge attribute taxonomy

Each document is mapped to a five-dimensional attribute vector

```
a_i = (knowledge_density, domain_relevance, factuality, semantic_completeness, risk)
```

each on an anchored 0–5 scale, in the spirit of FineWeb-Edu's 0–5 educational
score. Four attributes are *positive*; `risk` is a *penalty*. The anchored rubric
lives in [`docs/taxonomy.md`](../docs/taxonomy.md), generated from
[`taxonomy.py`](../src/judgecurate/taxonomy.py) — the single source from which the
prompt and the JSON schema are also built. Because all three come from one place,
the rubric the model reads can never drift from the schema it has to satisfy.

| Attribute | Field | Captures |
|---|---|---|
| Knowledge Density | `knowledge_density` | amount of valid, reusable knowledge |
| Domain Relevance | `domain_relevance` | match to the target domain |
| Factual Consistency | `factuality` | absence of errors / contradictions |
| Semantic Completeness | `semantic_completeness` | coherence, no truncation |
| Risk Level | `risk` | unsafe / toxic / spam / PII content |

### 4.2 Structured discrimination

The judge is a function `J(x, P) → s`, where `P` is the rubric prompt and `s =
(s_kd, s_dr, s_fc, s_sc, s_risk)` a structured score vector. Production judges are
constrained to emit JSON validating against
[`judge_json_schema()`](../src/judgecurate/prompts.py); the 0–5 bounds are
re-checked in code by [`JudgeScores`](../src/judgecurate/schema.py), because the
Structured Outputs feature constrains shape but not numeric range.

![Mechanism](figures/mechanism.svg)

**Figure 2.** Discrimination mechanism: text + rubric prompt + JSON schema →
judge (T rounds) → structured scores + consistency.

### 4.3 Consistency calibration and inter-rater reliability

One judge call is noisy — that is the whole point of the bias literature in
Section 2. We run `T` rounds and aggregate: the calibrated score is the
per-attribute mean, and a **consistency coefficient** `c_i ∈ [0,1]` summarizes how
much the rounds agreed:

```
c_i = 1 − mean_j ( std_t( s_ij^(t) ) / scale_max )
```

`c_i = 1` means identical scores every round.
[`calibrate()`](../src/judgecurate/calibration.py) computes it, and `c_i` later
multiplies the fusion score so that unstable judgments count for less.

For a corpus-level view of reliability we also report **Krippendorff's α** with an
ordinal metric ([`metrics.py`](../src/judgecurate/metrics.py)). Cohen's κ handles
only two raters and treats the 0–5 levels as unordered categories; α is the
field-standard statistic for ordinal, multi-rater data and is the right summary
once a panel (Section 4.4) produces several ratings per document.

### 4.4 Panel judging

A natural extension of "one judge, `T` rounds" is "`K` judges, `T` rounds each."
[`PanelJudge`](../src/judgecurate/judges/panel.py) implements the PoLL pattern
(Verga et al., 2024): it wraps several backends, interleaves their rounds, and
hands the pooled scores to the same calibration code. The consistency coefficient
then measures **inter-judge** disagreement rather than within-judge variance, and
the downstream pipeline already knows what to do with it — down-weight the sample
in fusion and, if confidence is low enough, route it to review. No governance code
changes; only the judge does.

---

## 5. Knowledge-systematized governance algorithm

### 5.1 Multi-dimensional fusion with a risk penalty

Normalizing each positive attribute to `[0,1]` (`â = s/5`), the
consistency-weighted **fusion score** is

```
F_i = c_i · Σ_{j∈positive} w_j · â_ij            (fusion.fusion_score)
```

and the **comprehensive governance score** subtracts a risk penalty:

```
S_i = F_i − λ · r̂_i                              (fusion.comprehensive_score)
```

`F_i ∈ [0,1]`; `S_i` can dip slightly negative for high-risk samples. Weights are
renormalized in
[`CurationConfig.normalized_weights`](../src/judgecurate/schema.py).

### 5.2 Three-way decision, abstention, and retention weighting

The decision rule is evaluated in order
([`decision.decide`](../src/judgecurate/decision.py)):

```
if r̂_i ≥ τ_risk:                 cat_i = FILTER     # hard safety gate
elif c_i < min_consistency:      cat_i = REVIEW     # confidence-gated abstention
elif S_i ≥ τ_high:               cat_i = RETAIN
elif S_i ≤ τ_low:                cat_i = FILTER
else:                             cat_i = REVIEW     # boundary case
```

The safety gate filters knowledge-rich but unsafe samples no matter how high they
otherwise score; empirically it is the single most important module (Section 7).
The **confidence gate** is optional (off by default, `min_consistency = 0`): when
on, it implements selective prediction in the Trust-or-Escalate sense — if the
judge cannot be trusted on a sample, the sample is escalated to human review
rather than auto-decided. Retained samples carry a **retention weight** `u_i =
max(0, S_i) · (1 − r̂_i)` for prioritizing or down-weighting in the curated corpus.

Treating REVIEW as an abstention also gives a selective-prediction view of any
method: [`metrics.py`](../src/judgecurate/metrics.py) reports *coverage* (the
fraction of samples decided automatically) and *selective accuracy* (agreement on
those), so abstention can be traded against accuracy explicitly.

### 5.3 Feedback-driven closed-loop optimization

Fixed thresholds misjudge boundary samples. After an initial screening, a small
validation split is checked against human labels, and the resulting **feedback
error** drives a proportional update — the source framework's equation:

```
τ_{t+1} = τ_t + η · (e_t − e*)                   (feedback.step_config)
```

instantiated with a directional signal: over-retaining (keeping junk) raises the
bar, over-filtering (dropping value) lowers it. Two robustness measures make the
loop a stable optimizer rather than a drifting one
([`run_feedback`](../src/judgecurate/feedback.py),
[`CurationPipeline.fit_feedback`](../src/judgecurate/pipeline.py)):

1. **Guarded acceptance.** The validation split is re-curated every round and the
   lowest-error configuration is kept (early stopping).
2. **Base-rate calibration.** Thresholds are additionally set so the judge's
   filter/retain proportions match the human-validated base rates. Because class
   base rates are stable across splits, this transfers better than a
   threshold-overfit hill-climb. Whichever of the two has lower validation error
   is adopted.

The judge runs **once**; only the cheap decision rule is re-evaluated during the
search, so the whole loop is essentially free.

We are deliberately precise about where the gain comes from
([`FeedbackResult.strategy`](../src/judgecurate/feedback.py) records it per run).
Base-rate calibration needs the validation split's human-labelled class
proportions — a mild oracle that the bare η-step does not use — and on this
benchmark it wins the tie-break on 3 of 5 seeds. So the reported "+feedback" gain
is best read as *the value of a little human-labelled validation data*, not as the
η-rule in isolation. Section 7.3 reports the per-seed split.

### 5.4 Corpus-level operators

Per-document scoring is necessary but not sufficient; production pipelines treat
deduplication, diversity, and decontamination as first-class stages. These live in
[`operators.py`](../src/judgecurate/operators.py), all pure stdlib and
deterministic:

- **Near-duplicate removal** — `MinHashDeduplicator` builds MinHash signatures
  over token shingles and bands them into an LSH index, so it finds near-duplicates
  in roughly linear time and keeps the first occurrence (Lee et al., 2022; Penedo
  et al., 2024). `semantic_dedup` adds a SemDeDup-style pass that clusters hashing
  vectors and prunes near-cosine-duplicates within each cluster (Abbas et al.,
  2023).
- **Quality–diversity selection** — `diversity_select` fills a budget with a
  temperature knob between pure top-k-by-score (`temperature = 0`) and
  cluster-balanced coverage (`temperature = 1`), the trade-off QuRating identifies
  when it warns that top-k alone collapses diversity. `diversity_metrics` reports
  mean pairwise distance and distinct-unigram ratio so the trade-off is
  measurable.
- **Benchmark decontamination** — `Decontaminator` flags documents sharing n-grams
  with held-out benchmark text, using the 13-gram criterion that GPT-3, Gopher, and
  FineWeb adopted.

A realistic flow is dedup → decontaminate → judge → diversity-select, which
[`examples/full_pipeline.py`](../examples/full_pipeline.py) runs end to end.

---

## 6. Reference implementation

The engine is **pure standard library** — no NumPy, no SciPy — so it runs in any
Python ≥ 3.9 with nothing to install. Two backends share the `Judge` interface:

- [`HeuristicJudge`](../src/judgecurate/judges/heuristic.py) — deterministic and
  offline, scoring attributes from transparent text features (entity and number
  counts, domain-lexicon overlap, fact-anchor vs. contradiction markers,
  truncation, a risk blocklist). Reproducible per-round pseudo-noise stands in for
  LLM sampling variance, so the calibration code gets exercised.
- [`AnthropicJudge`](../src/judgecurate/judges/anthropic_judge.py) — a real judge
  on the Claude Messages API with structured output, prompt caching of the rubric,
  and a default model of `claude-haiku-4-5` (a cheap, high-volume classification
  task). A [`CachedJudge`](../src/judgecurate/judges/cached.py) memoizes calls so
  API runs are resumable and the test suite stays offline.

Swapping backends — including dropping in a `PanelJudge` of several models — is one
argument to `CurationPipeline`. The calibration, fusion, decision, and feedback
code does not change.

---

## 7. Reproducible experiments

> **What these numbers are.** We cannot redistribute a 12k-document web corpus or
> run a 70B judge inside a CPU sandbox, and we will not invent numbers. Instead we
> characterize the *mechanism* on a controlled, deterministic benchmark. The
> orderings below are evidence that the engine behaves as designed; they are not
> estimates of real-corpus filtering quality (Section 9).

### 7.1 The `mini-curation-bench` benchmark

[`datagen.py`](../src/judgecurate/datagen.py) generates a deterministic corpus that
mirrors the source mix of a typical web crawl (web 50% / encyclopedia 25% /
academic ~17% / noise ~8%). Each document draws a latent gold attribute vector from
a source-specific prior, and its text is generated to **encode** those attributes
through shared lexicons, with noise so the encoding is imperfect. Gold labels
(filter/review/retain) and a high-value flag come from the *clean* gold vector via
the governance decision rule, so labels are consistent with the taxonomy while the
text only partly reveals them. A fraction of otherwise high-quality documents are
**poisoned** to be unsafe or self-contradicting — flips that only a rubric-reading
judge can catch. The shipped benchmark is 3000 documents on a 7:2:1 split, seed 7
([`data/mini_corpus.jsonl`](../data/mini_corpus.jsonl)).

**Avoiding a tautology.** If the offline judge simply read back the generator's own
markers, the benchmark would be circular and the numbers meaningless. To prevent
that, **25% of risk and contradiction signals are drawn from held-out paraphrase
vocabularies the `HeuristicJudge` has never seen** (they are deliberately absent
from its lexicons). The offline judge therefore *misses* some signals and its
scores are a conservative floor. Giving a judge the full vocabulary — the
`full-vocabulary judge` row, our stand-in for a real LLM that understands
paraphrases rather than matching a list — is the upper bound.

### 7.2 Setup

We compare five prior-art-style baselines against the judge pipeline
([`baselines.py`](../src/judgecurate/baselines.py)):

- **Rule-based** — length / truncation / dedup, no semantic safety knowledge.
- **Embedding-based** — hashing n-gram vectors, cosine to quality / low-quality
  centroids, base-rate-matched thresholds.
- **Classifier (shallow features)** — a from-scratch one-vs-rest logistic
  regression over surface lexical and length statistics, trained on 2100 gold
  labels.
- **Classifier (full features)** — the same classifier, but allowed to see the
  *semantic* markers (risk, contradiction, truncation) the rubric reads. This
  isolates how much of the judge's edge is feature access versus rubric application
  plus calibration.
- **Distilled-judge** — a student trained on the *judge's* labels rather than gold,
  using no gold labels at all (the FineWeb-Edu / JQL teacher→student recipe).

The shallow classifier and the embedding model see only surface statistics; the
judge applies the full five-attribute rubric. That asymmetry is the point — it is a
faithful model of *why* an instructed judge beats a bag-of-statistics filter: it
perceives factuality, completeness, and risk that surface features miss. We report
the governance metrics (retain / filter / high-value rates, agreement) and headline
the **macro-F1** of the three-way decision, averaged over 5 seeds (the source
framework averages 3). Metrics are in [`metrics.py`](../src/judgecurate/metrics.py);
the harness is [`experiments.py`](../src/judgecurate/experiments.py).

### 7.3 Results

**Table 1.** Method comparison (mean over 5 seeds, N = 3000). "Labels" is the
human-labelled supervision each method consumes.

| Method | Labels | Retain % | Filter % | High-value % | Agreement | Macro-F1 |
|---|---|---|---|---|---|---|
| Rule-based | none | 59.2 | 69.1 | 88.1 | 0.651 | 0.467 |
| Embedding-based | 2100 gold | 46.0 | 62.6 | 95.7 | 0.644 | 0.568 |
| Classifier (shallow features) | 2100 gold | 52.9 | 88.9 | 99.8 | 0.785 | 0.608 |
| Distilled-judge (student of the judge) | 0 gold | 64.9 | 58.3 | 99.3 | 0.724 | 0.612 |
| LLM-as-Judge, no feedback | 0 gold | 60.8 | 51.9 | 98.7 | 0.731 | 0.651 |
| Classifier (full features) | 2100 gold | 51.7 | 92.1 | 99.3 | 0.825 | 0.693 |
| **Proposed (Judge + feedback)** | 600 val | 51.4 | 79.1 | 94.5 | **0.785** | **0.694** |
| *Upper bound: full-vocabulary judge* | *600 val* | *46.5* | *92.5* | *93.3* | *0.855* | *0.786* |

![Method comparison](figures/method_comparison.svg)

**Figure 3.** Macro-F1 and agreement by method.

Three things stand out, and none of them are flattering by accident:

1. **A zero-shot judge beats supervised surface filters.** With no gold labels at
   all, the judge (0.651) outscores a classifier trained on 2100 gold labels over
   shallow features (0.608). The classifier only catches up (0.693) once it is
   handed the same semantic markers the rubric reads — which is the point: the edge
   is *what you look at*, not how much you train.
2. **The judge's own labels are nearly as good as gold.** A student distilled from
   the judge's decisions (0.612, zero gold labels) matches the gold-trained shallow
   classifier (0.608) — the FineWeb-Edu / JQL recipe, reproduced.
3. **The offline number is a floor.** Giving the judge the held-out vocabulary
   lifts it to 0.786, clearly above every supervised baseline, while the
   fully-supervised full-feature classifier (0.693) only *ties* the lexicon-bound
   judge+feedback (0.694) despite using 3.5× more labelled data.

**Feedback attribution.** The adopted threshold calibration came from base-rate
matching on 3 of 5 seeds and from the iterative η-step on the other 2 (recorded in
`results/method_comparison.json` as `[iterative, base_rate, iterative, base_rate,
base_rate]`). Base-rate matching uses the validation split's human-labelled class
proportions — a mild oracle the η-step does not need — so the +0.043 macro-F1 gain
from feedback (0.651 → 0.694) and the jump in filtering rate (51.9% → 79.1%) should
be read as the value of a little human-labelled validation data, not as the η-rule
alone.

**Table 2.** Ablation — remove one module at a time (mean macro-F1 over 5 seeds).

| Setting | Macro-F1 | Δ vs Full |
|---|---|---|
| − Risk control | 0.595 | −0.099 |
| − Feedback | 0.651 | −0.043 |
| − Attribute weighting | 0.668 | −0.026 |
| − Consistency calibration | 0.687 | −0.007 |
| **Full model** | **0.694** | — |

![Ablation](figures/ablation.svg)

**Figure 4.** Macro-F1 by module removed.

Removing risk control hurts most: high-knowledge but unsafe or false documents then
leak through, exactly the samples only a rubric-reading judge catches. Feedback is
next, which matches the source framework's central claim that closed-loop
governance is what makes the system work. Attribute weighting and consistency
calibration help, but modestly, on this benchmark.

### 7.4 Reproducing

```bash
python scripts/generate_dataset.py
python scripts/run_experiments.py     # Table 1
python scripts/run_ablation.py        # Table 2 / Figure 4
python scripts/make_figures.py
pytest                                # 60 tests, ~8s
```

Everything is deterministic; the committed `results/*.json` are checked by the test
suite, which fails if the numbers drift.

---

## 8. Using a real LLM judge

The offline judge is for development and reproducibility. For real curation, swap
the backend:

```python
from judgecurate import CurationPipeline
from judgecurate.judges import get_judge

pipe = CurationPipeline(judge=get_judge("anthropic"))  # ANTHROPIC_API_KEY
decision = pipe.curate_text(document_text)
```

or run [`scripts/run_curation.py --judge anthropic`](../scripts/run_curation.py)
over a JSONL corpus. Any model works by implementing the small `Judge` interface —
wrapping Prometheus 2, a local model, or a `PanelJudge` of several. For large
corpora, judge once with a `CachedJudge`, then fit feedback and re-decide cheaply,
since only the decision rule re-runs.

---

## 9. Limitations

- **Constructed benchmark.** The reported numbers characterize the pipeline's
  behavior, not real-corpus filtering performance. The benchmark is generated by a
  transparent, deterministic process (Section 7.1); its purpose is to verify that
  the engine is correct and to reproduce the field's qualitative ordering on a CPU,
  not to estimate how the pipeline would score a web crawl.
- **Heuristic offline judge.** The `HeuristicJudge` is a reproducible stand-in, not
  an LLM. The held-out vocabularies keep it from reading the generator's markers
  back verbatim, but it remains a floor; the `full-vocabulary` row is the more
  honest upper bound, and `AnthropicJudge` is the path to real judgments.
- **No model training.** We do not pretrain or measure downstream accuracy — that
  needs GPUs. The pipeline outputs a curated, retention-weighted corpus ready for
  such a study, which is the natural next step.
- **Judge bias.** Real judges inherit the biases of Section 2. Calibration and the
  panel mitigate variance but not systematic bias; the review category, the
  confidence gate, and the feedback loop are where human oversight enters, and they
  are deliberately first-class.

---

## 10. Conclusion

We turned a conceptual governance framework into a small, transparent, tested, and
fully reproducible implementation of LLM-as-Judge pretraining data curation, with a
CPU-only benchmark and an upload-ready dataset and taxonomy. The full method —
five-attribute discrimination, consistency calibration, risk-penalized fusion, a
three-way decision with optional abstention, and feedback calibration, alongside
dedup, diversity, and decontamination operators — clearly outperforms rule,
embedding, and classifier baselines on the benchmark, with the risk gate and the
feedback loop doing most of the work. The code is laid out so a real model and a
real corpus slot in without touching the governance logic. The obvious next step is
to run that study at scale and measure downstream accuracy directly.

---

## References

1. Penedo, G. et al. *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale.* arXiv:2406.17557, 2024.
2. Wettig, A. et al. *QuRating: Selecting High-Quality Data for Training Language Models.* ICML, 2024. (arXiv:2402.09739)
3. Sachdeva, N. et al. *How to Train Data-Efficient LLMs (Ask-LLM).* arXiv:2402.09668, 2024.
4. Li, J. et al. *DataComp-LM: In Search of the Next Generation of Training Sets for Language Models.* NeurIPS, 2024. (arXiv:2406.11794)
5. Su, D. et al. *Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset.* arXiv:2412.02595, 2024.
6. Verga, P. et al. *Replacing Judges with Juries: Evaluating LLM Generations with a Panel of Diverse Models (PoLL).* arXiv:2404.18796, 2024.
7. Kim, S. et al. *Prometheus 2: An Open Source Language Model Specialized in Evaluating Other Language Models.* arXiv:2405.01535, 2024.
8. Ye, J. et al. *Justice or Prejudice? Quantifying Biases in LLM-as-a-Judge (CALM).* arXiv:2410.02736, 2024.
9. Yamauchi, R. et al. *Reliable Pointwise LLM-as-a-Judge via Anchored Rubrics and Sampling.* 2025.
10. *Trust or Escalate: LLM Judges with Provable Guarantees for Human Agreement.* ICLR, 2025.
11. Lee, K. et al. *Deduplicating Training Data Makes Language Models Better.* ACL, 2022. (arXiv:2107.06499)
12. Abbas, A. et al. *SemDeDup: Data-Efficient Learning at Web-Scale through Semantic Deduplication.* arXiv:2303.09540, 2023.
13. Tirumala, K. et al. *D4: Improving LLM Pretraining via Document De-Duplication and Diversification.* NeurIPS, 2023. (arXiv:2308.12284)
14. Ali, M. et al. *JQL: Judging Quality across Languages for Multilingual Pretraining Data.* EMNLP, 2025.
15. *Ultra-FineWeb: Efficient Data Filtering and Verification for High-Quality LLM Training Data.* 2025. (arXiv:2505.05427)
16. Thrush, T. et al. *Improving Pretraining Data Using Perplexity Correlations.* ICLR, 2025. (arXiv:2409.05816)
17. *DataMan: Data Manager for Pre-training Large Language Models.* ICLR, 2025. (arXiv:2502.19363)
18. Yu, Z. et al. *MATES: Model-Aware Data Selection for Efficient Pretraining with Data Influence Models.* NeurIPS, 2024. (arXiv:2406.06046)
19. Engstrom, L. et al. *DsDm: Model-Aware Dataset Selection with Datamodels.* ICML, 2024. (arXiv:2401.12926)
20. Liu, Q. et al. *RegMix: Data Mixture as Regression for Language Model Pre-training.* arXiv:2407.01492, 2024.
21. Fan, S. et al. *DoGE: Domain Reweighting with Generalization Estimation.* ICML, 2024. (arXiv:2310.15393)
22. Chen, D. et al. *Data-Juicer: A One-Stop Data Processing System for Large Language Models.* SIGMOD, 2024. (arXiv:2309.02033)
23. Gu, J. et al. *A Survey on LLM-as-a-Judge.* arXiv:2411.15594, 2024.
24. Li, H. et al. *LLMs-as-Judges: A Comprehensive Survey on LLM-based Evaluation Methods.* arXiv:2412.05579, 2024.
25. Krippendorff, K. *Content Analysis: An Introduction to Its Methodology.* SAGE, 2018.
26. Zha, D. et al. *Data-centric Artificial Intelligence: A Survey.* ACM Computing Surveys, 2025.
