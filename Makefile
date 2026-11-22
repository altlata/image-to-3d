.PHONY: help up down test lint gpu-check

help:
	@echo "make up | down | test | lint | gpu-check"

up:
	docker compose up --build

down:
	docker compose down

test:
	pytest tests -m "not gpu"

lint:
	ruff check backend gpu_worker tests

gpu-check:
	python gpu_worker/metrics/gpu_check.py
