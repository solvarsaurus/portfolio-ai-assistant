check:
	ruff check .
	ruff format --check .
	pyright
	pytest

db-up:
	docker compose up -d --wait db

.PHONY: check db-up
