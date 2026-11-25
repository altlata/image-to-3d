import type { InputContract } from "../api/types";

/** Used until the API answers, and kept in sync with backend/app/config.py defaults. */
export const DEFAULT_CONTRACT: InputContract = {
  max_upload_mb: 10,
  min_image_edge_px: 256,
  allowed_mime_types: ["image/png", "image/jpeg"],
};

export interface FileLike {
  name: string;
  size: number;
  type: string;
}

/**
 * Client-side pre-check only (fast feedback). The API re-validates everything,
 * including magic bytes and real image dimensions, which the browser can't trust.
 * Returns an error message, or null if the file may be submitted.
 */
export function validateFile(file: FileLike, contract: InputContract = DEFAULT_CONTRACT): string | null {
  if (file.size === 0) return "File is empty.";
  if (!contract.allowed_mime_types.includes(file.type)) {
    const allowed = contract.allowed_mime_types.map((t) => t.replace("image/", "").toUpperCase()).join(" or ");
    return `Unsupported file type${file.type ? ` (${file.type})` : ""}. Please upload ${allowed}.`;
  }
  const maxBytes = contract.max_upload_mb * 1024 * 1024;
  if (file.size > maxBytes) {
    return `File is ${(file.size / 1024 / 1024).toFixed(1)} MB; the limit is ${contract.max_upload_mb} MB.`;
  }
  return null;
}
