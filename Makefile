.PHONY: setup lint format ingest

setup:
	uv sync --locked
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

ingest:
	uv run python scripts/ingest_rag.py

up:
	uv run python scripts/deploy_minikube.py

down:
	minikube stop
