import { useEffect, useState } from "react";
import { API_BASE_URL, api } from "../api/client";

type State = { kind: "checking" } | { kind: "ok"; version: string } | { kind: "down"; message: string };

export function ApiStatus() {
  const [state, setState] = useState<State>({ kind: "checking" });

  useEffect(() => {
    const controller = new AbortController();
    api
      .health(controller.signal)
      .then((h) => setState({ kind: "ok", version: h.version }))
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setState({ kind: "down", message: err instanceof Error ? err.message : String(err) });
      });
    return () => controller.abort();
  }, []);

  const label =
    state.kind === "checking" ? "Checking API…" : state.kind === "ok" ? `API online · v${state.version}` : "API offline";

  return (
    <div className={`api-status api-status--${state.kind}`} role="status" title={API_BASE_URL}>
      <span className="api-status__dot" aria-hidden="true" />
      {label}
      {state.kind === "down" && <span className="api-status__detail"> — {state.message}</span>}
    </div>
  );
}
