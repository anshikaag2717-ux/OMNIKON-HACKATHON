import { useCallback, useEffect, useState, useSyncExternalStore } from "react";

/**
 * Load data from the API. `load(signal)` returns a promise; it is re-run when
 * any value in `deps` changes or when reload() is called. Stale responses are
 * discarded (the previous request is aborted).
 */
export function useResource(load, deps) {
  const [version, setVersion] = useState(0);
  const key = JSON.stringify([...deps, version]);
  // The settled result and the request key it belongs to. Loading is derived:
  // the latest key has not settled yet. Earlier data stays visible meanwhile.
  const [state, setState] = useState({ key: null, data: null, error: null });

  useEffect(() => {
    const controller = new AbortController();
    load(controller.signal).then(
      (data) => {
        if (!controller.signal.aborted) setState({ key, data, error: null });
      },
      (error) => {
        if (!controller.signal.aborted && error.name !== "AbortError") {
          setState((s) => ({ key, data: s.data, error }));
        }
      },
    );
    return () => controller.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  const reload = useCallback(() => setVersion((v) => v + 1), []);
  const current = state.key === key;
  return { data: state.data, error: current ? state.error : null, loading: !current, reload };
}

/** Debounced copy of a value (for search boxes). */
export function useDebounced(value, delay = 300) {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setDebounced(value), delay);
    return () => clearTimeout(t);
  }, [value, delay]);
  return debounced;
}

// ------------------------------------------------------------
// Hash router: #/path?query. No dependency needed for five pages.
// ------------------------------------------------------------

function subscribe(callback) {
  window.addEventListener("hashchange", callback);
  return () => window.removeEventListener("hashchange", callback);
}

function readHash() {
  return window.location.hash.slice(1) || "/";
}

export function useRoute() {
  const hash = useSyncExternalStore(subscribe, readHash);
  const [path, search = ""] = hash.split("?");
  return { path: path || "/", query: Object.fromEntries(new URLSearchParams(search)) };
}

export function navigate(path, query) {
  const search = new URLSearchParams();
  for (const [k, v] of Object.entries(query || {})) {
    if (v !== undefined && v !== null && v !== "") search.set(k, String(v));
  }
  const text = search.toString();
  const target = `#${path}${text ? `?${text}` : ""}`;
  if (window.location.hash !== target) window.location.hash = target;
}

/** Match "/students/:id" style patterns. Returns params or null. */
export function matchPath(pattern, path) {
  const p = pattern.split("/");
  const a = path.split("/");
  if (p.length !== a.length) return null;
  const params = {};
  for (let i = 0; i < p.length; i += 1) {
    if (p[i].startsWith(":")) params[p[i].slice(1)] = decodeURIComponent(a[i]);
    else if (p[i] !== a[i]) return null;
  }
  return params;
}

// ------------------------------------------------------------
// Theme: light / dark, following the OS until the user chooses.
// ------------------------------------------------------------

const THEME_KEY = "student-root-theme";

export function initialTheme() {
  const saved = localStorage.getItem(THEME_KEY);
  if (saved === "light" || saved === "dark") return saved;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function useTheme() {
  const [theme, setTheme] = useState(initialTheme);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  const toggle = useCallback(() => {
    setTheme((t) => {
      const next = t === "dark" ? "light" : "dark";
      localStorage.setItem(THEME_KEY, next);
      return next;
    });
  }, []);
  return [theme, toggle];
}
