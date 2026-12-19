// One function per backend endpoint (see ML/README.md and /docs on the API).
import { request } from "./client.js";

export const api = {
  health: (opts) => request("GET", "/", opts),
  modelInfo: (opts) => request("GET", "/model-info", opts),
  dashboardSummary: (opts) => request("GET", "/dashboard/summary", opts),

  listStudents: (params, opts) => request("GET", "/students", { ...opts, params }),
  getStudent: (id, opts) => request("GET", `/students/${id}`, opts),
  createStudent: (body) => request("POST", "/students", { body }),
  updateStudent: (id, body) => request("PATCH", `/students/${id}`, { body }),
  deleteStudent: (id) => request("DELETE", `/students/${id}`),

  assessStudent: (id, inputs) => request("POST", `/students/${id}/assess`, { body: inputs }),
  listStudentAssessments: (id, params, opts) => request("GET", `/students/${id}/assessments`, { ...opts, params }),
  listAssessments: (params, opts) => request("GET", "/assessments", { ...opts, params }),
  getAssessment: (id, opts) => request("GET", `/assessments/${id}`, opts),

  createIntervention: (studentId, body) => request("POST", `/students/${studentId}/interventions`, { body }),
  listStudentInterventions: (id, params, opts) => request("GET", `/students/${id}/interventions`, { ...opts, params }),
  listInterventions: (params, opts) => request("GET", "/interventions", { ...opts, params }),
  getIntervention: (id, opts) => request("GET", `/interventions/${id}`, opts),
  updateIntervention: (id, body) => request("PATCH", `/interventions/${id}`, { body }),
};

// Domain constants mirrored from the backend (ML/API/db/models.py). The
// backend validates them again; these only drive the UI controls.
export const RISK_LEVELS = ["High", "Medium", "Low"];
export const SEMESTERS = ["Year 1", "Year 2", "Year 3", "Year 4"];
export const STATUSES = ["planned", "in_progress", "completed", "cancelled"];
export const OPEN_STATUSES = ["planned", "in_progress"];
export const PRIORITIES = ["Critical", "High", "Medium", "Low"];

// Allowed status changes (ML/API/db/interventions.py): forward only; closed is final.
export const NEXT_STATUSES = {
  planned: ["in_progress", "completed", "cancelled"],
  in_progress: ["completed", "cancelled"],
  completed: [],
  cancelled: [],
};

export const STATUS_LABELS = {
  planned: "Planned",
  in_progress: "In progress",
  completed: "Completed",
  cancelled: "Cancelled",
};
