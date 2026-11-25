import { useEffect, useRef, useState, type DragEvent } from "react";
import type { InputContract } from "../api/types";
import { validateFile } from "../lib/validateFile";

interface Props {
  contract: InputContract;
  onFileAccepted: (file: File | null) => void;
}

/** Week 1 placeholder: picks and pre-validates a file, shows a preview. No upload yet (week 6). */
export function UploadDropzone({ contract, onFileAccepted }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [preview, setPreview] = useState<{ url: string; file: File } | null>(null);

  useEffect(() => {
    if (!preview) return;
    return () => URL.revokeObjectURL(preview.url);
  }, [preview]);

  function handle(file: File | undefined) {
    if (!file) return;
    const problem = validateFile(file, contract);
    setError(problem);
    if (problem) {
      setPreview(null);
      onFileAccepted(null);
      return;
    }
    setPreview({ url: URL.createObjectURL(file), file });
    onFileAccepted(file);
  }

  function onDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragging(false);
    handle(e.dataTransfer.files[0]);
  }

  const formats = contract.allowed_mime_types.map((t) => t.replace("image/", "").toUpperCase()).join(", ");

  return (
    <div>
      <div
        className={`dropzone${dragging ? " dropzone--active" : ""}`}
        role="button"
        tabIndex={0}
        aria-label="Choose an image to upload"
        onClick={() => inputRef.current?.click()}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        {preview ? (
          <img className="dropzone__preview" src={preview.url} alt="Selected input preview" />
        ) : (
          <>
            <strong>Drop a photo here or click to choose</strong>
            <span className="muted">
              {formats} · up to {contract.max_upload_mb} MB · one object · shortest edge ≥ {contract.min_image_edge_px}px
            </span>
          </>
        )}
        <input
          ref={inputRef}
          type="file"
          accept={contract.allowed_mime_types.join(",")}
          hidden
          onChange={(e) => handle(e.target.files?.[0])}
        />
      </div>
      {preview && (
        <p className="muted">
          {preview.file.name} · {(preview.file.size / 1024).toFixed(0)} KB
        </p>
      )}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
