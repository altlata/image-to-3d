// Mirrors backend/app/api/health.py response models.

export interface HealthResponse {
  status: "ok";
  service: string;
  version: string;
}

export interface InputContract {
  max_upload_mb: number;
  min_image_edge_px: number;
  allowed_mime_types: string[];
}

// TODO(week 4/6): Job, JobStatus, JobList
