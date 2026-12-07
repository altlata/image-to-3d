.PHONY: help setup api web test lint gpu-check gpu-check-modal up down

help:
	@echo "setup           create backend venv + install frontend deps"
	@echo "api             run FastAPI on :8000 (reload)"
	@echo "web             run Vite dev server on :5173"
	@echo "test            backend + frontend tests (no GPU)"
	@echo "lint            ruff"
	@echo "gpu-check       verify local CUDA GPU, write docs/logs/*.json"
	@echo "gpu-check-modal same check on a Modal cloud GPU"

setup:
	python3 -m venv .venv && .venv/bin/pip install -r backend/requirements.lock.txt
	cd frontend && npm ci

api:
	cd backend && ../.venv/bin/uvicorn app.main:app --reload --port 8000

web:
	cd frontend && npm run dev

test:
	.venv/bin/pytest -m "not gpu"
	cd frontend && npm test

lint:
	.venv/bin/ruff check backend gpu_worker tests benchmarks

gpu-check:
	python -m gpu_worker.metrics.gpu_check

gpu-check-modal:
	modal run gpu_worker/metrics/modal_gpu_check.py

up:
	docker compose up --build

down:
	docker compose down
