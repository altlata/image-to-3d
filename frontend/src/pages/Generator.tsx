import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { InputContract } from "../api/types";
import { UploadDropzone } from "../components/UploadDropzone";
import { DEFAULT_CONTRACT } from "../lib/validateFile";

export function Generator() {
  const [contract, setContract] = useState<InputContract>(DEFAULT_CONTRACT);
  const [file, setFile] = useState<File | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    api
      .inputContract(controller.signal)
      .then(setContract)
      .catch(() => {
        /* keep defaults; ApiStatus already shows the API is unreachable */
      });
    return () => controller.abort();
  }, []);

  return (
    <section className="card">
      <h2>Generate a 3D model</h2>
      <p className="muted">
        Upload a photo of a single object. The model estimates surfaces it cannot see, so results are approximations.
      </p>
      <UploadDropzone contract={contract} onFileAccepted={setFile} />
      <button type="button" disabled title="Job submission arrives in week 6">
        {file ? "Generate (coming soon)" : "Choose a file first"}
      </button>
    </section>
  );
}
