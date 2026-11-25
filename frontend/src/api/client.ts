import type { HealthResponse, InputContract } from "./types";

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
  }
}

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, { signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(`Cannot reach API at ${API_BASE_URL}`);
  }
  if (!response.ok) throw new ApiError(`${path} returned ${response.status}`, response.status);
  return (await response.json()) as T;
}

export const api = {
  health: (signal?: AbortSignal) => getJson<HealthResponse>("/health", signal),
  inputContract: (signal?: AbortSignal) => getJson<InputContract>("/api/config", signal),
  // TODO(week 6): createJob, getJob, listJobs, resultUrl
};
