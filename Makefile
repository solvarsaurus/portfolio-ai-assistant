check:
	ruff check .
	ruff format --check .
	pyright
	pytest

eval:
	python -m eval.report

db-up:
	docker compose up -d --wait db

.PHONY: check eval db-up
