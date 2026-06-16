# CI

GitHub Actions workflow for A2A Shopping Guide.

## Pipeline

- Trigger: push / PR to `main` or `master`
- Matrix: Python 3.11 + 3.12
- Steps:
  1. `pytest tests/ -v` — 69 unit tests covering `a2a_core/` and `tools/`
  2. Compile check — import all core modules to surface syntax / import errors
- Does NOT run end-to-end pipeline (no Qdrant, no LLM API, no DashScope key in CI)
