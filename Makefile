.PHONY: install test lint bench docker-up docker-down

install:
	pip install -e ".[dev,server]"

test:
	pytest tests/ -v --cov=daeg --cov-report=term-missing

lint:
	ruff check daeg api web client benchmarks tests
	mypy daeg

bench:
	python benchmarks/run_all.py

docker-up:
	docker compose -f docker/docker-compose.yml up -d --build

docker-down:
	docker compose -f docker/docker-compose.yml down
