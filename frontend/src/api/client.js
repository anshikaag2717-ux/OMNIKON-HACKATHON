// Centralised HTTP client for the Student Root FastAPI backend.
//
// Every request goes through request(): it builds the URL, sends JSON, and
// turns any failure into an ApiError with the backend's standard error body
// ({error, message, detail}) so pages can show one consistent message.

export const API_URL = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

export class ApiError extends Error {
  constructor({ status, code, message, detail = [], retryAfter = null }) {
    super(message);
    this.name = "ApiError";
    this.status = status;        // HTTP status, or 0 when the server could not be reached
    this.code = code;            // backend error code, e.g. "conflict", "database_busy"
    this.detail = detail;        // [{field, message, type}] for validation errors
    this.retryAfter = retryAfter;
  }

  /** Field name -> message, for showing validation errors next to form inputs. */
  fieldErrors() {
    const out = {};
    for (const d of this.detail || []) {
      if (d.field && !out[d.field]) out[d.field] = d.message;
    }
    return out;
  }
}

const FRIENDLY = {
  database_unavailable: "The database is not available. Check that PostgreSQL is running and DATABASE_URL is set.",
  database_busy: "The data is temporarily busy. Nothing was changed; try again in a few seconds.",
  database_cancelled: "The database cancelled the operation. Nothing was changed; try again later.",
  model_unavailable: "The risk model is not loaded on the server, so assessments are unavailable right now.",
};

function query(params) {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params || {})) {
    if (value !== undefined && value !== null && value !== "") search.set(key, String(value));
  }
  const text = search.toString();
  return text ? `?${text}` : "";
}

export async function request(method, path, { params, body, signal } = {}) {
  let response;
  try {
    response = await fetch(`${API_URL}${path}${query(params)}`, {
      method,
      signal,
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw new ApiError({
      status: 0,
      code: "network_error",
      message: `Cannot reach the API at ${API_URL}. Is the backend running?`,
    });
  }

  if (response.status === 204) return null;

  // A body that is not JSON (e.g. a proxy's HTML error page) is treated as empty.
  const payload = await response.json().catch(() => null);

  if (!response.ok) {
    const code = payload?.error || "http_error";
    throw new ApiError({
      status: response.status,
      code,
      message: FRIENDLY[code] || payload?.message || `Request failed (HTTP ${response.status}).`,
      detail: Array.isArray(payload?.detail) ? payload.detail : [],
      retryAfter: response.headers.get("Retry-After"),
    });
  }
  return payload;
}
