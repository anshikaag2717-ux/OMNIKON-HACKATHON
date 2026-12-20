# Student Root frontend

React 19 + Vite frontend of Student Root, the Student Success Platform. **Prototype: fictional records only, no authentication.** See the [repository README](../README.md) for the full setup, architecture and limitations.

```powershell
npm ci           # install exact versions from package-lock.json
npm run dev      # http://localhost:5173, calls the API at VITE_API_URL (default http://127.0.0.1:8000)
npm run lint     # ESLint (React hooks rules included)
npm run build    # production bundle in dist/
npm run preview  # serve dist/ on http://localhost:4173
```

`package.json` and `package-lock.json` are the source of truth for dependencies (`requirements.txt` here is an informational list only).

## Structure

| Path | Contents |
| ---- | -------- |
| `src/api/client.js` | The only place that calls `fetch`: base URL, JSON, and the backend's error body turned into `ApiError` (status, code, field errors). |
| `src/api/endpoints.js` | One function per endpoint, plus the domain constants (statuses, priorities, allowed status transitions). |
| `src/lib/hooks.js` | `useResource` (load, reload, abort stale requests), debounce, hash router, theme. |
| `src/components/` | UI primitives (`ui.jsx`), dependency-free charts (`charts.jsx`), student and intervention forms, assessment result view. |
| `src/pages/` | Dashboard, Students, StudentDetail, Assessments, Assess (new assessment), Interventions, Advisors, About (the risk model, linked from the sidebar footer). |
| `src/lib/icons.js`, `src/components/Icon.jsx` | The Lucide outline icons in use, with shared sizes and stroke width. |
| `src/lib/labels.js` | Product wording for risk levels (Needs attention, Elevated risk, Standard). |
| `src/index.css`, `src/styles/app.css` | Sage & Ivory design tokens (light and dark) and component styles. Headings use DM Sans and body text Inter, both self-hosted through `@fontsource-variable` so no request goes to a font server. The theme follows the OS preference on first visit and is then remembered. |

Every number and record on screen comes from the API. Nothing is hard-coded: the fictional sample workspace comes only from `ML/scripts/seed_sample_workspace.py`, and advisor names and caseloads are derived from intervention records (`src/lib/advisors.js`).
