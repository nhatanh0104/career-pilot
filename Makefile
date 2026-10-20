.PHONY: install db db-down migrate revision dev lint format test check

install:
	cd backend && uv sync
	uv --directory backend run pre-commit install

db:
	docker compose up -d --wait db

db-down:
	docker compose down

# Applies to whatever DATABASE_URL points at (backend/.env or the environment).
migrate:
	cd backend && uv run alembic upgrade head

# Usage: make revision m="add fit_analyses"
revision:
	cd backend && uv run alembic revision --autogenerate -m "$(m)"

dev:
	cd backend && uv run uvicorn app.main:app --reload --port 8000

lint:
	cd backend && uv run ruff check . && uv run ruff format --check .

format:
	cd backend && uv run ruff check --fix . && uv run ruff format .

test:
	cd backend && uv run pytest

check: lint test
