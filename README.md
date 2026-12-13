# Image-to-3D — GPU-Accelerated Image-to-3D Generation Platform

> Upload a single-object photo → queued GPU job → textured 3D model → interactive browser viewer → validated GLB download.

**Status:** 🚧 Week 3 — CV preprocessing pipeline (validation, EXIF, segmentation, crop/centre) + ablation tooling, on top of the week-2 TripoSR CLI. Real GPU runs pending.

📄 Project plan: [English (PDF)](docs/Image_to_3D_10_Week_Plan.en.pdf) · [中文](docs/project-plan.zh-CN.md)

## Architecture

```
Browser (React + R3F) ──► FastAPI ──► PostgreSQL (job metadata)
                            │    └──► input file store
                            ▼
                       Redis / RQ ──► GPU worker (PyTorch + CUDA) ──► output file store
                                                                          │
Browser viewer ◄── FastAPI validated GLB download ◄───────────────────────┘
```

See [architecture](docs/architecture/architecture.md) · [model selection](docs/architecture/model_selection.md) · [compatibility sheet](docs/architecture/compatibility.md).

| Layer | Stack |
|---|---|
| UI | React, TypeScript, Vite |
| 3D viewer | Three.js, React Three Fiber, drei |
| API | Python, FastAPI, Pydantic |
| Inference | PyTorch + CUDA (baseline: TripoSR; preferred: Stable Fast 3D) |
| CV preprocessing | Pillow, OpenCV, background segmentation |
| Async jobs | Redis + RQ |
| Metadata | PostgreSQL, SQLAlchemy, Alembic |
| Ops | Docker Compose, NVIDIA Container Toolkit, Nginx |

## Repository layout

```
frontend/        React + TS + Vite client (upload, job status, 3D viewer)
backend/         FastAPI service (jobs API, DB models, services, migrations)
gpu_worker/      RQ worker: preprocessing, model adapter, metrics, GLB export
tests/           unit / integration / e2e / fixtures
benchmarks/      evaluation datasets (manifests only), scripts, results
deployment/      Dockerfiles, Compose, Nginx
docs/            architecture, API, runbook, weekly retrospectives, reports
```

## Quick start (local dev)

Requires Python ≥ 3.11 and Node ≥ 20.

```bash
make setup          # .venv with pinned backend deps + frontend npm ci
make api            # http://localhost:8000/health
make web            # http://localhost:5173 (shows "API online")
make test           # pytest (no GPU) + vitest
```

GPU check (needs a CUDA host or a Modal account):

```bash
make gpu-check          # local GPU
make gpu-check-modal    # Modal cloud GPU
```

Generate meshes on an NVIDIA GPU (Windows: `scripts\setup_gpu_worker.ps1`, Linux: `scripts/setup_gpu_worker.sh`), see [GPU setup](docs/runbook/gpu_setup.md):

```bash
python -m gpu_worker.generate_3d --input photos/ --output outputs/run1 --results-csv benchmarks/results/week02.csv
python -m gpu_worker.generate_3d --input photo.jpg --output out --model fake --device cpu   # no GPU needed
python -m gpu_worker.preprocessing.pipeline --input photos/ --output prepped/                # preprocessing only
```

Full Docker stack (`docker compose up`) arrives in week 9.

## Roadmap

| Week | Milestone | Status |
|---|---|---|
| 1 | Environment, architecture, feasibility | 🟡 code done, GPU verification pending |
| 2 | First successful GPU reconstruction | 🟡 code done, GPU run pending |
| 3 | CV preprocessing pipeline | 🟡 pipeline + input-side ablation done, mesh ablation pending |
| 4 | REST API, persistence, async job queue | ⬜ |
| 5 | GPU profiling and optimization | ⬜ |
| 6 | Frontend upload and end-to-end workflow | ⬜ |
| 7 | Interactive 3D viewer and UX | ⬜ |
| 8 | Quality evaluation, integration tests, reliability | ⬜ |
| 9 | GPU deployment and operations | ⬜ |
| 10 | Final QA, evidence, docs, demo (`v1.0.0`) | ⬜ |

## Scope & limitations

Single image, single object. Not CAD-accurate; hidden surfaces are estimated by the model, not measured.
Transparent, reflective, very thin, occluded or multi-object inputs are out of scope.

## Licensing

Project code: MIT (see [LICENSE](LICENSE)). Third-party model weights keep their own licenses — see
[docs/third_party.md](docs/third_party.md). Model weights and generated assets are never committed to Git.
