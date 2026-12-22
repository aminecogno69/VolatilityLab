.PHONY: check docs

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy
	uv run lint-imports
	uv run pytest -n auto
	uv run python scripts/run_readme.py

docs:
	uv run --group docs zensical build --strict
