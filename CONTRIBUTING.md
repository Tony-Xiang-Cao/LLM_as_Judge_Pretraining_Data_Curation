# Contributing

Thanks for your interest! This is a small, focused reference implementation; the
guiding principles are **transparency, reproducibility, and zero core
dependencies**.

## Ground rules

- **Keep the core (`src/judgecurate/`, excluding the optional `anthropic_judge`)
  pure standard library.** Heavy dependencies belong in optional extras
  (`pyproject.toml`).
- **Determinism.** Anything random must be seeded; `pytest` must pass offline with
  no network and no API key.
- **Keep code and docs in sync.** The taxonomy lives in `taxonomy.py`; the prompt,
  JSON schema, `docs/taxonomy.md`, and the dataset card derive from it.

## Dev setup

```bash
pip install -e ".[dev]"
pytest -q          # 48 tests, ~8s
ruff check src tests scripts
```

## Making changes

1. Add or update tests for any behaviour change.
2. If you change the engine, re-run the experiments and commit refreshed results:
   ```bash
   python scripts/run_experiments.py && python scripts/run_ablation.py
   python scripts/make_figures.py
   ```
   (`tests/test_experiments.py` validates the committed `results/*.json`.)
3. Run `ruff` and `pytest` before opening a PR.

## Good first contributions

- A new `Judge` backend (e.g. an open evaluator model, or another API).
- Additional baselines or metrics.
- A real-text evaluation slice with human labels, to complement the controlled benchmark.
- Operators that plug a stage of the loop into Data-Juicer / DataTrove pipelines.

By contributing you agree your contributions are licensed under Apache-2.0.
