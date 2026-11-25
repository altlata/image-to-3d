# Architecture

Status: week 1 design. Components marked *(planned)* do not exist yet.

## Component diagram

```mermaid
flowchart LR
    subgraph Client
        UI["React + TS (Vite)<br/>upload · status polling · R3F viewer"]
    end

    subgraph Server["API host"]
        API["FastAPI<br/>validation · job endpoints"]
        DB[("PostgreSQL<br/>generation_jobs, assets")]
        FS[("File store<br/>originals · preprocessed · GLB")]
        Q[("Redis / RQ<br/>job queue")]
    end

    subgraph GPU["GPU host"]
        W["GPU worker (1 process)<br/>preprocess → model adapter → GLB export<br/>timings + peak VRAM"]
    end

    UI -- "POST /api/jobs (multipart)" --> API
    UI -- "GET /api/jobs/{id} (poll)" --> API
    UI -- "GET /api/jobs/{id}/result" --> API
    API -- "1. validate + write original" --> FS
    API -- "2. insert job (queued)" --> DB
    API -- "3. enqueue job id (after commit)" --> Q
    Q -- "job id" --> W
    W -- "read original / write GLB (atomic rename)" --> FS
    W -- "queued → running → completed|failed" --> DB
```

Week 1 reality: only `UI → GET /health` and `UI → GET /api/config` exist.

## Data flow for one generation

1. **Upload.** Browser pre-checks type and size (`frontend/src/lib/validateFile.ts`) for fast
   feedback only. API re-validates MIME, magic bytes, size, decoded dimensions *(planned week 4)*.
2. **Persist before enqueue.** Original is written to a temp path, decoded, then atomically moved
   into the store. The `generation_jobs` row is committed with status `queued`. Only then is the
   job id pushed to Redis, so a queued id always has a DB row.
3. **Respond fast.** API returns `202 {id, status, created_at}`. No GPU work happens in the HTTP request.
4. **Worker.** Single RQ worker with the model loaded once per process: sets `running` +
   `started_at`, preprocesses (EXIF, RGB/RGBA, segmentation, crop, canvas), calls
   `run_model(input_image, output_dir, config)`, exports GLB to a temp name, validates it, renames
   it into place, then writes `completed` with timings and peak VRAM. Any exception means `failed`
   with a sanitized `error_code`.
5. **Poll and download.** Browser polls `GET /api/jobs/{id}` at a bounded interval. On
   `completed` it loads `GET /api/jobs/{id}/result` (validated GLB only, `409` if unfinished)
   into the viewer.

## Job state machine

```mermaid
stateDiagram-v2
    [*] --> queued: POST /api/jobs (after DB commit)
    queued --> running: worker picks up
    running --> completed: GLB validated + renamed
    running --> failed: error / timeout / OOM
    queued --> failed: reconciliation (expired in queue)
    running --> failed: reconciliation (heartbeat lost)
    completed --> [*]
    failed --> [*]
```

Invariants: every transition stores a UTC timestamp. `completed → running` never happens; a retry
is a new job. A worker crash is reconciled by timeout or heartbeat so no job stays `running` forever.

## Supported input contract (MVP)

| Rule | Default | Config var |
|---|---|---|
| Formats | PNG, JPEG | `ALLOWED_MIME_TYPES` |
| Max file size | 10 MB | `MAX_UPLOAD_MB` |
| Min shortest edge | 256 px | `MIN_IMAGE_EDGE_PX` |
| Content | one clearly visible object | not enforced, documented |

The API is the source of truth: the frontend reads `GET /api/config`, so limits are defined once.

## Out of scope

Training models, CAD accuracy, multi-view photogrammetry, scenes, real-time generation, mobile apps,
billing, accounts. Transparent, reflective, thin, occluded or multi-object inputs are accepted but
quality is not guaranteed. They are kept in the dataset to document failures.

## Deployment shape

- **Dev / week 1–8:** API, frontend, Postgres and Redis run locally. GPU work runs on a rented
  cloud GPU (Modal) or any CUDA host. `gpu_worker/metrics/modal_gpu_check.py` is the first
  remote smoke test.
- **Week 9:** Docker Compose on one GPU Linux host, Nginx with HTTPS in front, Postgres and Redis
  on the internal network only.
