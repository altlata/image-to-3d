# Week 01: Environment, architecture, and feasibility

Status: 🟡 code deliverables done. GPU verification, the photo set, and the model smoke test need a GPU and real photos.

## Exit criteria

| Criterion | Status | Evidence |
|---|---|---|
| `GET /health` returns 200 | ✅ | `tests/unit/test_health.py`, `curl localhost:8000/health` |
| Frontend renders and reaches backend | ✅ | screenshot below; CORS test in `test_health.py` |
| GPU visible from the worker runtime | ⬜ pending | run `make gpu-check` / `make gpu-check-modal`, commit `docs/logs/gpu_check_*.json` |
| Compatibility sheet committed | 🟡 dev column filled | `docs/architecture/compatibility.md` |

## Required artifacts

| Artifact | Status |
|---|---|
| `docs/architecture/architecture.md` (diagram, data flow, input contract, state machine) | ✅ |
| `docs/weekly/week01.md` | ✅ this file |
| backend `/health` (+ `/api/config` input contract) | ✅ |
| frontend skeleton (upload placeholder, API config, API status) | ✅ |
| `benchmarks/datasets/manifest.csv` | 🟡 20-row shot list; photos not taken yet |

## What was built

- **Backend.** FastAPI app factory. Settings come from env vars (`MAX_UPLOAD_MB`,
  `MIN_IMAGE_EDGE_PX`, `ALLOWED_MIME_TYPES`, `CORS_ORIGINS`). `GET /health` is liveness only.
  `GET /api/config` exposes the input contract, so the frontend doesn't hard-code limits.
  CORS allows configured origins only. Dependencies are pinned in `backend/pyproject.toml` with a
  full lock in `backend/requirements.lock.txt`.
- **Frontend.** Vite + React + TypeScript. Typed API client with `VITE_API_BASE_URL`, an API status
  badge, and a drag-and-drop or click upload placeholder with client-side pre-validation, preview
  and accessible errors. The submit button is disabled until week 6.
- **GPU check.** `gpu_worker/metrics/gpu_check.py` reports nvidia-smi, torch/CUDA build, devices
  and VRAM, plus a CUDA-event-timed matmul smoke test. It writes a JSON report and exits non-zero
  when no GPU is usable. `modal_gpu_check.py` runs the same check on a Modal GPU.
- **Model feasibility.** `docs/architecture/model_selection.md`: TripoSR is the baseline (MIT),
  SF3D the preferred textured path (Stability Community License, gated weights).
- **CI.** Ruff, pytest without GPU, frontend typecheck, vitest and build.

## Verification

```
$ pytest -q                       → 7 passed
$ npm test                        → 5 passed
$ npm run typecheck && npm run build   → ok
$ curl localhost:8000/health      → {"status":"ok","service":"Image-to-3D API","version":"0.1.0"}
$ curl -H "Origin: http://localhost:5173" -i localhost:8000/health
                                  → access-control-allow-origin: http://localhost:5173
$ python -m gpu_worker.metrics.gpu_check   (dev container, no GPU)
                                  → nvidia-smi MISSING, torch NOT INSTALLED, exit 2  (fails loudly, as designed)
```

![Frontend showing API online](assets/week01_frontend_api_online.png)

## Known limitations

- GPU not verified yet. The plan requires it before week-2 acceptance.
- Dataset photos not taken. The manifest is a shot list with 15 normal and 5 deliberate failure cases.
- Model not loaded yet. The TripoSR official `run.py` smoke test needs the GPU.
- Branch protection is a GitHub settings change, not code. Enable it manually: require PR + CI on `main`.
- `docker-compose.yml` is a sketch. Dockerfiles are stubs until week 9 (the plan suggests a GPU
  container smoke test by week 2).

## Next steps (to close week 1, then week 2)

1. `make gpu-check-modal` (or a local CUDA host), commit the JSON, fill the compatibility sheet GPU column.
2. Take the 20 photos and fill `manifest.csv`.
3. Clone TripoSR at a fixed commit and run its official example, recording commit and VRAM.
4. Accept the SF3D license on Hugging Face.
5. Week 2: `gpu_worker/models/adapter.py` and `generate_3d.py` CLI producing meshes for 5 images.
