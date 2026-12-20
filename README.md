# Student Root (EarlyWatch)

## Student Success Platform

Student Root helps college advisors, student affairs staff and academic mentors see which students may need support, record what was done and follow it through.

> **Prototype: fictional records only.** The local sample workspace contains fictional students and advisors only. Student Root has **no authentication**: anyone who can reach the API can read, create and change every student, assessment and intervention. It must **not** be exposed publicly or used with real student information. The risk model was trained on a public Kaggle benchmark dataset of **unverified provenance** and is **not validated** for any real institution.

A student usually doesn't decide to drop out overnight. Low attendance, falling grades, missed assignments, stress or financial pressure build up over time, and the signals are scattered. Student Root brings them together so an advisor can decide **who to check in with first**, see **which signals the model associated with the estimate**, and **track the follow-up**:

**Student signals → risk estimate and band → contributing factors → possible support → intervention follow-up**

### Built to support, not to label

A risk band is a **priority signal for advisor attention**, not a prediction of what a student will do. Scores are not guaranteed dropout probabilities, factors are statistical associations (not causes), and the advisor remains responsible for understanding the student's situation and deciding what support, if any, is appropriate. The application never acts on a student automatically.

---

## What it does

| Area | Features |
| ---- | -------- |
| **Dashboard** | Student, high-priority, open and overdue intervention counts; students by latest risk level; interventions by status (with the number of interventions recorded); priority queue (highest latest estimate first); recent assessments (newest first); open interventions by due date. Every figure comes from the API. |
| **Students** | Name, student ID, department and year, latest risk level, advisors on open interventions, open intervention count. Search (ID or name), filters (latest risk level, year, department), sort by ID or by risk, pagination, create, edit, delete (refused when the student has history), detail page with assessment history and interventions. |
| **Assessments** | Every saved assessment, newest first, filterable by risk level. **New assessment**: pick a student, enter the model's inputs (form generated from `/model-info`, with valid ranges and optional fields; the model's broad department is preselected from the student's programme), get the risk level, estimate, relative percentile, contributing factors and possible support, saved as an immutable history record. |
| **Interventions** | Create (optionally linked to one of the student's assessments, or prefilled from a recommendation), list and filter (state, status, priority, advisor, due range), assign an advisor (suggested from advisors already in use), schedule, edit, record outcome notes, start, complete, cancel. Closed interventions cannot be reopened (history is kept); a follow-up intervention is offered instead. |
| **Advisors** | Read-only caseloads derived from intervention assignments: students, open, overdue, completed and cancelled interventions per advisor, linking to that advisor's interventions. There is no advisor resource in the backend yet (see limitations). |
| **About the risk model** | Linked from the sidebar footer and from every assessment result rather than the main navigation: model version and type, risk-level definitions and cut-offs, recorded evaluation figures (including a GPA-only baseline), the access-control warning and the validation limitations above. |

Light and dark themes (following the OS until toggled), and a responsive layout down to phone width.

---

## Architecture

```text
 Browser (React 19 + Vite, frontend/)
   │  hash routes: #/ #/students #/students/:id #/assess #/interventions #/about
   │  one HTTP client: frontend/src/api/client.js (+ endpoints.js)
   ▼
 FastAPI (ML/API/)  ── CORS allow-list, uniform error bodies, no auth (demo)
   ├── /predict, /model-info, /           → ML service (ML/src/), no database needed
   ├── /students, /dashboard/summary      → API/students.py, API/dashboard.py
   ├── /students/{id}/assess, /assessments → model call once, then stored snapshot
   └── /interventions, /students/{id}/interventions → lifecycle rules
   ▼
 Repository layer (ML/API/db/)  ── SQLAlchemy 2.0, one commit per request, row locks
   ▼
 PostgreSQL 13+ (schema only via Alembic migrations, ML/migrations/)

 ML service (ML/src/)  ── Logistic Regression pipeline (models/dropout_model.joblib),
                          feature metadata, capacity-based risk bands, explanations,
                          recommendations. Independent of the database.
```

* **ML service**: `ML/src/model_service.py` loads the model, metadata and band definitions; `student_risk.py` validates inputs and scores once; explanations and recommendations are derived from that single score. It knows nothing about the database.
* **API**: `ML/API/main.py` wires the routers, error handlers (`database_unavailable`, `database_busy`, `database_cancelled`, `model_unavailable`, ...), logging without student data, and CORS.
* **Frontend**: `frontend/src/` with `api/` (client and endpoint functions), `lib/` (data-loading hook, hash router, theme, formatting), `components/` (UI primitives, charts, forms) and `pages/`. No router, state or chart library is used; the only runtime dependencies are React and React DOM.

Detailed backend documentation (every endpoint, validation rule, error code, lifecycle rule, database table, test module and the model's development) is in **[ML/README.md](ML/README.md)**; the model card is [ML/docs/MODEL_CARD.md](ML/docs/MODEL_CARD.md). Interactive API documentation is served at `http://127.0.0.1:8000/docs` when the API runs.

### API overview

| Endpoint | Purpose |
| -------- | ------- |
| `GET /`, `GET /model-info`, `POST /predict` | Health, model metadata, stateless prediction (no database) |
| `POST/GET /students`, `GET/PATCH/DELETE /students/{id}` | Student records; list supports `q`, `risk_level`, `department`, `semester`, `sort`, `limit`, `offset` |
| `POST /students/{id}/assess` | Score a student and store the result (201) |
| `GET /students/{id}/assessments`, `GET /assessments`, `GET /assessments/{id}` | Immutable assessment history |
| `POST/GET /students/{id}/interventions`, `GET /interventions`, `GET/PATCH /interventions/{id}` | Interventions; lists support `state`, `status`, `priority`, `assigned_to`, `due_from`, `due_to`, `sort` |
| `GET /dashboard/summary` | Aggregate counts only (no student details) |

Errors always have the body `{"error": "<code>", "message": "...", "detail": [{"field", "message", "type"}]}` and never echo submitted values.

---

## Local setup

Requirements: **Python 3.14**, **Node.js 20.19+ or 22.12+** (verified with 26.15.1), **PostgreSQL 13+** (verified with 17.12). Commands below are for Windows PowerShell from the repository root; macOS/Linux equivalents are noted.

### 1. Backend dependencies

```powershell
py -3.14 -m venv ML\.venv
ML\.venv\Scripts\python.exe -m pip install -r ML\requirements-dev.txt
```

(macOS/Linux: `python3.14 -m venv ML/.venv && ML/.venv/bin/pip install -r ML/requirements-dev.txt`.) Use `ML/requirements.txt` instead for a runtime-only install. `scikit-learn` must stay at the pinned version to load the saved model.

### 2. PostgreSQL

Install PostgreSQL (e.g. `winget install PostgreSQL.PostgreSQL.17`, or the installer from postgresql.org), then create a role and two databases, one for the app and a **separate, disposable** one for tests (its name must contain `test`):

```powershell
psql -U postgres -c "CREATE ROLE student_root LOGIN PASSWORD '<choose-a-password>';"
createdb -U postgres -O student_root student_root_dev
createdb -U postgres -O student_root student_root_test
```

### 3. Configure

```powershell
Copy-Item ML\.env.example ML\.env
```

Edit `ML/.env` and replace the placeholders. `ML/.env` is gitignored: never commit it.

### 4. Create the schema

```powershell
ML\.venv\Scripts\alembic.exe -c ML\alembic.ini upgrade head
```

### 5. Start the API

```powershell
ML\.venv\Scripts\python.exe -m uvicorn ML.API.main:app --reload
```

The API listens on `http://127.0.0.1:8000` (docs at `/docs`).

### 6. Start the frontend

```powershell
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`. The frontend calls `http://127.0.0.1:8000` unless `VITE_API_URL` is set (see `frontend/.env.example`).

### 7. Optional: the sample workspace

With the API running (model loaded) and the database migrated, load the fictional sample workspace through the public API:

```powershell
ML\.venv\Scripts\python.exe ML\scripts\seed_sample_workspace.py
```

It creates 36 fictional students with Indian names and institutional-style IDs (`SR<intake year><programme><roll>`, e.g. `SR26CSE001`) across Computer Science, Information Technology, Electronics and Communication, Mechanical Engineering, Business Administration and Applied Sciences; assessment histories scored by the real model (4 students are left unassessed); and interventions in every status assigned to five fictional advisors (Dr. Neha Kapoor, Rahul Mehta, Priyanka Nair, Ankit Malhotra, Sneha Kulkarni), each mentoring one or two departments. No contact details or other personal identifiers are created. The UI marks the workspace with a discreet "Sample workspace · fictional records" label.

The script is idempotent and never changes an existing student: a student ID that already exists is skipped (or, if it has no history at all, its sample history is added), so re-running creates no duplicate students, assessments or interventions. Nothing is seeded when the application starts. Never run it against a database holding real data.

---

## Tests and checks

```powershell
ML\.venv\Scripts\python.exe -m pytest ML\tests ML\src
```

* With `TEST_DATABASE_URL` set (in the environment or `ML/.env`), the PostgreSQL integration tests run against that database, **dropping and rebuilding its schema** through the Alembic migrations. Without it they are **skipped and reported as not run**; SQLite is never used as a substitute.
* `-m postgres` runs only the integration tests; `-m "not postgres"` runs everything else.

Frontend:

```powershell
cd frontend
npm run lint
npm run build
```

---

## Deployment (prepared, not performed)

Do **not** deploy this with real student data: there is no authentication or authorisation, no audit trail and no data-retention policy. The steps below are for a demo or staging environment holding **synthetic data only**, ideally behind a VPN or an authenticating reverse proxy.

### Environment variables

| Variable | Where | Required | Meaning |
| -------- | ----- | -------- | ------- |
| `DATABASE_URL` | API, migrations | yes (for database endpoints) | `postgresql+psycopg://user:password@host:5432/dbname`. Read from the environment, falling back to `ML/.env`. |
| `STUDENT_ROOT_CORS_ORIGINS` | API | yes in production | Comma-separated origins of the deployed frontend, e.g. `https://advisor-demo.example.edu`. Default: the local Vite dev server only. CORS is **not** access control. Read from the real environment only (not `ML/.env`). |
| `STUDENT_ROOT_LOG_LEVEL` | API | no | `INFO` (default), `WARNING`, ... |
| `TEST_DATABASE_URL` | tests only | no | Disposable test database (name must contain `test`). Never point it at a real database. |
| `VITE_API_URL` | frontend **build** | yes in production | Public base URL of the API, baked into the static bundle at build time. |

### Database and migrations

Create the database and role (as in step 2), then apply migrations from the release you deploy, before starting the new API version:

```powershell
ML\.venv\Scripts\alembic.exe -c ML\alembic.ini upgrade head
ML\.venv\Scripts\alembic.exe -c ML\alembic.ini current
```

Recommended for any database server: `log_error_verbosity = terse` in `postgresql.conf`, so PostgreSQL's own log does not record failing rows (see ML/README.md).

### Backend

Install `ML/requirements.txt` (runtime only) and start without `--reload`:

```powershell
$env:STUDENT_ROOT_CORS_ORIGINS = "https://advisor-demo.example.edu"
ML\.venv\Scripts\python.exe -m uvicorn ML.API.main:app --host 0.0.0.0 --port 8000 --workers 2 --no-access-log --proxy-headers
```

Run it behind an HTTPS reverse proxy. `--no-access-log` keeps request paths and query values (ids, advisor codes) out of the server log. `GET /` returns 200 when the model is loaded and 503 otherwise, so it can be used as a health check.

### Frontend

```powershell
cd frontend
$env:VITE_API_URL = "https://api.advisor-demo.example.edu"
npm ci
npm run build
```

Serve `frontend/dist/` from any static host. The app uses hash routes (`#/students`), so no server rewrite rules are needed. `npm run preview` serves the build locally on port 4173; add `http://localhost:4173` to `STUDENT_ROOT_CORS_ORIGINS` to use it with a local API.

---

## Known limitations

* **No authentication or authorisation.** Demo only; do not expose publicly or store real student information. CORS only limits which web pages can read responses.
* **Model validity.** Trained on a public benchmark dataset of unverified provenance; not validated for any institution; not a reliable predictor of individual outcomes. A GPA-only baseline scores almost as well on that dataset (test ROC-AUC 0.80 vs 0.82).
* **Bands are capacity-based priority bands** (top ~10% High, next ~20% Elevated, on the training distribution), not outcome thresholds.
* **Free text is stored as typed.** Descriptions and notes can contain sensitive information; there is no redaction or retention policy.
* **Interventions cannot be reopened** once completed or cancelled (to preserve the completion record); create a follow-up instead.
* **Pagination is offset-based**: concurrent writes between page requests can move items between pages.
* **No automated frontend tests**; the frontend is checked by lint, production build and manual end-to-end runs against the real API.
* **Advisors are names on interventions**, not a managed resource: there are no advisor profiles, contact details, caseload limits or student-level mentor assignments yet, and a typo creates a new "advisor". The Advisors page aggregates intervention records in the browser (up to 5,000). A proper advisor page needs a backend advisor resource (and, realistically, authentication) first.
* **Sample assessment dates**: assessment dates are set by the server, so a seeded student's whole history carries the time of seeding.
* **Model departments**: the model knows five broad departments (CS, Engineering, Business, Science, Arts). The assessment form preselects the closest one for a programme name; the advisor can change it.
* **Dates**: the overdue counts and the `state=overdue` filter use the database server's current date, while the "Overdue" badge in the UI uses the browser's local date, so around midnight (or across time zones) the two can briefly disagree. Dates are shown in the user's local time zone.

---

## Repository layout

```text
ML/
  API/            FastAPI app, routes, schemas; API/db/ = models, repositories, sessions
  migrations/     Alembic migrations (the only way the schema is created)
  src/            ML service: prediction, explanations, recommendations
  models/         Saved model, feature metadata, risk bands (versioned)
  reports/        Evaluation report and figures
  scripts/        seed_sample_workspace.py (fictional sample workspace through the API)
  tests/          API, database (PostgreSQL), model and reproducibility tests
  README.md       Detailed backend, model and database documentation
frontend/
  src/api/        HTTP client and endpoint functions
  src/components/ UI primitives, charts, forms
  src/lib/        Data loading, routing, theme, formatting, advisor caseloads
  src/pages/      Dashboard, Students, StudentDetail, Assessments, Assess, Interventions, Advisors, About
```
