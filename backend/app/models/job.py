"""generation_jobs table.

id UUID PK; status; model_name; created_at; started_at; finished_at;
error_code; error_message; queue_wait_ms; inference_ms; peak_vram_mb
Indexes: (created_at DESC), status
"""
# TODO(week 4)
