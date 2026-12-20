import { api } from "../api/endpoints.js";
import { useResource } from "./hooks.js";

// /model-info changes only when the server is redeployed: fetch once per page load.
let cached = null;

function loadModelInfo() {
  if (!cached) {
    cached = api.modelInfo().catch((err) => {
      cached = null;   // allow a retry after a failure
      throw err;
    });
  }
  return cached;
}

export function useModelInfo() {
  return useResource(() => loadModelInfo(), []);
}
