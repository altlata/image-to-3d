# API contract

| Endpoint | Response | Rules |
|---|---|---|
| `POST /api/jobs` | 202 `{id, status, created_at}` | validate type/dimensions/size; enqueue after DB commit |
| `GET /api/jobs/{id}` | 200 job | sanitized errors; 404 unknown |
| `GET /api/jobs/{id}/result` | 200 `model/gltf-binary`; 409 unfinished | validated result only; no raw paths |
| `GET /api/jobs` | 200 `{items, next_cursor}` | limited page size; newest first |
| `DELETE /api/jobs/{id}` | 204 (optional) | safe deletion; no path traversal |
| `GET /health` | 200 `{status: "ok"}` | liveness only |
| `GET /ready` | 200 / 503 | DB, Redis, worker heartbeat |

TODO(week 4): request/response examples.
