# Changelog

## 0.3.0 — arXiv paper + provider-agnostic judges

- **arXiv-ready LaTeX paper** (`paper/paper.tex` + `paper/references.bib`):
  proper author block, natbib references, booktabs tables, a full-pipeline
  overview figure (TikZ), and two new data figures — the decision space on the
  test split and the feedback-loop convergence trace (pgfplots, data exported
  by `scripts/make_paper_figdata.py`). Compiles standalone (e.g. with
  Tectonic); `paper/paper.pdf` is the built artifact.
- **`OpenAICompatibleJudge`** (`pip install judgecurate[openai]`) — one backend
  for any OpenAI-compatible endpoint: OpenAI itself (`gpt-4o-mini`) or
  open-weight judges (Llama 3.1, Qwen2.5) served by vLLM / Ollama /
  llama.cpp / Together. `get_judge` gains `openai` / `gpt` / `vllm` /
  `ollama` / `local` aliases, and `scripts/run_curation.py` gains `--model`
  and `--base-url`.
- Paper text: shorter abstract, consolidated limitations, and judge-backend
  framing generalized from Claude-only to any LLM API.

## 0.2.0 — SOTA review release

Driven by a two-track review: a correctness/validity audit of the code, paper,
and artifacts, and a survey of 2024–2026 state of the art in pretraining data
curation and LLM-as-judge methodology.

### New capabilities (all pure stdlib, CPU-only)

- **Corpus operators** (`judgecurate.operators`): MinHash + LSH near-duplicate
  removal (Lee et al. 2022; FineWeb), SemDeDup-style semantic dedup (Abbas et
  al. 2023), quality–diversity selection with a temperature knob (QuRating's
  quality↔diversity trade-off; D4), diversity metrics, and n-gram benchmark
  decontamination (the GPT-3/Gopher 13-gram standard).
- **`PanelJudge`** — a jury of diverse judges (PoLL, Verga et al. 2024;
  Nemotron-CC ensemble) that generalises consistency calibration from
  "one judge × T rounds" to "K judges × T rounds"; consistency now captures
  inter-judge agreement.
- **Confidence-gated abstention** — optional `min_consistency` gate escalates
  unstable samples to REVIEW (selective prediction; Trust-or-Escalate, ICLR
  2025), with new `coverage` / `selective_accuracy` metrics.
- **Krippendorff's α (ordinal)** — the field-standard multi-rater reliability
  statistic, alongside Cohen's κ.
- **Two new baselines**: a full-feature classifier (isolates feature access vs
  rubric application) and a **distilled judge** (student trained on the judge's
  own labels — the FineWeb-Edu / JQL teacher→student recipe).
- **Full-vocabulary upper-bound row** in the method comparison, quantifying the
  gap between a lexicon-bound offline judge and one that understands paraphrases
  (what a real LLM judge would see).

### Benchmark integrity (de-circularization)

- 25% of risk/contradiction marker insertions now draw from **held-out
  paraphrase vocabularies the offline judge has never seen**, converting the
  benchmark from a marker read-back into a (weak) generalization test. All
  headline numbers changed accordingly and are reported honestly.
- The heuristic judge's marker vocabularies are now parameterisable
  (`risk_markers=`, `contradiction_markers=`).

### Fixes from the audit

- README example scores corrected to live outputs.
- `macro_f1` now averages over the fixed three governance classes (constant
  denominator across methods/splits).
- One shared `quantile` implementation (pipeline and baselines previously used
  divergent conventions).
- `step_config` threshold update is now symmetric: both thresholds respond to
  the directional `over_retain − over_filter` signal.
- Feedback attribution: `FeedbackResult.strategy` records whether the adopted
  calibration came from the iterative η-step or base-rate matching, and the
  method-comparison artifact stores it per seed. The paper now attributes the
  "+feedback" gain accordingly.
- `AnthropicJudge` varies the user turn per round (after the cached prefix) so
  multi-round calibration is not a no-op on deterministic serving paths.

## 0.1.0 — initial release

Five-attribute taxonomy, offline + Claude judge backends, consistency
calibration, risk-penalised fusion, three-way decision, feedback threshold
calibration, controlled benchmark, baselines, experiments, paper, HF dataset.
