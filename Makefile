.PHONY: install check test full

UV := UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv

install:
	$(UV) sync --extra dev --python 3.11

check:
	$(UV) run ruff format --check .
	$(UV) run ruff check .
	$(UV) run mypy src

test:
	$(UV) run pytest

full: check
	$(UV) run pytest --cov=targetbench --cov-branch --cov-report=term-missing --cov-fail-under=80
