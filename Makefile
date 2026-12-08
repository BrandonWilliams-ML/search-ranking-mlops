.PHONY: install train evaluate test lint serve

install:
	python -m pip install --upgrade pip
	pip install -e ".[dev]"

train:
	python -m src.train

evaluate:
	python -m src.evaluate

test:
	pytest -q

lint:
	ruff check src tests

serve:
	uvicorn src.api.main:app --reload
