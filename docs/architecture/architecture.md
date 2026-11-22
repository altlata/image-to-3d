# Architecture

TODO(week 1): one-page diagram (browser / API / queue / GPU / DB / files) and data flow.

## Request path
Browser → FastAPI → PostgreSQL + input store → Redis/RQ → GPU worker → output store → validated download → R3F viewer.

## Job state machine
`queued → running → completed | failed` — every transition persisted with UTC timestamps;
no `completed → running` except via an explicit retry job; crashes reconciled by timeout/heartbeat.
