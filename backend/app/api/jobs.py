"""Jobs endpoints.

POST   /api/jobs              multipart image -> 202 {id, status, created_at}
GET    /api/jobs/{id}         job status, timings, sanitized error
GET    /api/jobs/{id}/result  model/gltf-binary, 409 if unfinished
GET    /api/jobs              paginated {items, next_cursor}
DELETE /api/jobs/{id}         204 (optional for MVP)

Keep business logic in app.services, not here.
"""
# TODO(week 4)
