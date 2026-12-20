# Contributing to RAGSQL

Thank you for your interest in contributing to **RAGSQL**! Bug reports, documentation improvements, benchmarks, and pull requests are all welcome.

---

## Before You Start

- **Small fixes** (typos, docs, clear bug fixes): feel free to open a Pull Request directly.
- **Larger changes** (new SQL syntax, query optimizer rules, storage backends, or new providers): please **open an Issue first** so we can align on design before writing code.
- **Keep it simple**: prefer minimal, focused changes without unnecessary abstractions.

---

## Development Setup

RAGSQL uses Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/<your-username>/ragsql.git
cd ragsql
uv sync --extra dev
```

Run tests and linter:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

---

## Pull Request Guidelines

1. Fork the repository and create a branch from `main` (e.g., `fix/cache-key` or `feat/pdf-loader`).
2. Follow Conventional Commits where practical (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`).
3. Add or update unit tests for your changes.
   - All tests **must run completely offline without external API keys** (use `MockEmbeddingProvider`, `MockRerankerProvider`, `MockLLMProvider`, or mocked HTTP transports).
4. Make sure every check passes before opening your PR:
   - `uv run pytest`
   - `uv run ruff check .`
   - `uv run ruff format --check .`
5. **Security & Privacy**:
   - Never commit API keys, tokens, `.env` files, `.duckdb` database files, or local absolute paths.

---

## Reporting Security Issues

If you discover a security vulnerability, please **do not** open a public issue. Use GitHub's **Private Vulnerability Reporting** in the Security tab of this repository.
