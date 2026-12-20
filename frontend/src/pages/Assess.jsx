import { useState } from "react";
import { api } from "../api/endpoints.js";
import { AssessmentResult, DECISION_SUPPORT_NOTE } from "../components/AssessmentResult.jsx";
import { Icon } from "../components/Icon.jsx";
import { InterventionCreateForm } from "../components/InterventionForms.jsx";
import {
  Alert, BackLink, Button, Card, ErrorState, Field, Link, PageHeader, RiskBadge, SearchInput, Spinner,
} from "../components/ui.jsx";
import { modelDepartmentFor } from "../lib/format.js";
import { navigate, useDebounced, useResource } from "../lib/hooks.js";
import { ClipboardCheck, Info, Pencil } from "../lib/icons.js";
import { useModelInfo } from "../lib/modelInfo.js";

function StudentPicker({ selectedId, onSelect }) {
  const [text, setText] = useState("");
  const q = useDebounced(text.trim());
  const results = useResource((signal) => api.listStudents({ q: q || undefined, limit: 8 }, { signal }), [q]);
  const selected = useResource(
    (signal) => (selectedId ? api.getStudent(selectedId, { signal }) : Promise.resolve(null)), [selectedId]);

  if (selectedId) {
    if (selected.error) return <ErrorState error={selected.error} onRetry={selected.reload} compact />;
    if (!selected.data) return <Spinner />;
    const s = selected.data;
    return (
      <div className="picked">
        <div>
          <strong>{s.name}</strong>
          <span className="muted small"><span className="mono">{s.student_code}</span> · {s.department} · {s.semester}</span>
        </div>
        <Button size="sm" icon={Pencil} onClick={() => onSelect(null)}>Change student</Button>
      </div>
    );
  }
  return (
    <div className="picker">
      <SearchInput placeholder="Search by name or student ID…" aria-label="Search students"
        value={text} onChange={(e) => setText(e.target.value)} maxLength={100} autoFocus />
      {results.error ? <ErrorState error={results.error} onRetry={results.reload} compact /> : !results.data ? <Spinner /> :
        results.data.items.length === 0 ? (
          <p className="muted">No students found. <Link to="/students?new=1">Add a student</Link> first.</p>
        ) : (
          <ul className="list list-bordered">
            {results.data.items.map((s) => (
              <li key={s.id}>
                <button type="button" className="list-row" onClick={() => onSelect(s.id)}>
                  <div>
                    <strong>{s.name}</strong>
                    <span className="muted small"><span className="mono">{s.student_code}</span> · {s.department}</span>
                  </div>
                  <div className="list-row-end">
                    <span className="muted small">{s.semester}</span>
                    <RiskBadge level={s.latest_assessment?.risk_level} />
                  </div>
                </button>
              </li>
            ))}
          </ul>
        )}
    </div>
  );
}

// The model's inputs, grouped the way an advisor thinks about a student.
// Anything the model adds later still appears, under "Other details".
const GROUPS = [
  {
    title: "Academic performance",
    hint: "Recent grades, attendance and coursework.",
    fields: ["GPA", "Attendance_Rate", "Assignment_Delay_Days", "Study_Hours_per_Day"],
  },
  {
    title: "Wellbeing and circumstances",
    hint: "Factors outside the classroom that can affect progress. Leave optional fields blank if unknown.",
    fields: ["Stress_Index", "Travel_Time_Minutes", "Part_Time_Job", "Internet_Access", "Scholarship", "Family_Income",
      "Parental_Education"],
  },
  {
    title: "Student profile",
    hint: "Year and department are preselected from the student record. The model groups programmes into five broad departments.",
    fields: ["Age", "Semester", "Department"],
  },
];

function initialInputs(info, student) {
  const values = {};
  for (const f of info.inputs.numeric) values[f.name] = "";
  for (const f of info.inputs.categorical) values[f.name] = "";
  if (student) {
    const semester = info.inputs.categorical.find((c) => c.name === "Semester");
    if (semester?.categories.includes(student.semester)) values.Semester = student.semester;
    const dept = info.inputs.categorical.find((c) => c.name === "Department");
    const match = modelDepartmentFor(student.department, dept?.categories || []);
    if (match) values.Department = match;
  }
  return values;
}

function InputField({ field, kind, value, onChange, error }) {
  if (kind === "numeric") {
    return (
      <Field name={field.name} label={`${field.label}${field.unit ? ` (${field.unit})` : ""}`} required={field.required}
        error={error}
        hint={field.required ? `Between ${field.valid_range[0]} and ${field.valid_range[1]}` : `Optional · ${field.imputed_with} used if blank`}>
        <input id={field.name} type="number" inputMode="decimal" step="any" min={field.valid_range[0]} max={field.valid_range[1]}
          value={value} onChange={onChange} required={field.required} aria-invalid={error ? true : undefined}
          aria-describedby={error ? `${field.name}-error` : undefined} />
      </Field>
    );
  }
  return (
    <Field name={field.name} label={field.name.replace(/_/g, " ")} required={field.required} error={error}
      hint={field.required ? null : `Optional · "${field.imputed_with}" used if blank`}>
      <select id={field.name} value={value} onChange={onChange} aria-invalid={error ? true : undefined}
        aria-describedby={error ? `${field.name}-error` : undefined}>
        <option value="">{field.required ? "Select…" : "Not provided"}</option>
        {field.categories.map((c) => <option key={c} value={c}>{field.category_labels?.[c] || c}</option>)}
      </select>
    </Field>
  );
}

function InputsForm({ info, student, onSubmit, submitting, errors }) {
  const [values, setValues] = useState(() => initialInputs(info, student));
  const set = (name) => (e) => setValues((v) => ({ ...v, [name]: e.target.value }));

  const byName = new Map([
    ...info.inputs.numeric.map((f) => [f.name, { field: f, kind: "numeric" }]),
    ...info.inputs.categorical.map((f) => [f.name, { field: f, kind: "categorical" }]),
  ]);
  const grouped = new Set(GROUPS.flatMap((g) => g.fields));
  const others = [...byName.keys()].filter((n) => !grouped.has(n));
  const sections = [...GROUPS, ...(others.length ? [{ title: "Other details", hint: null, fields: others }] : [])];

  function submit(e) {
    e.preventDefault();
    const body = {};
    for (const f of info.inputs.numeric) {
      if (values[f.name] !== "") body[f.name] = Number(values[f.name]);
    }
    for (const f of info.inputs.categorical) {
      if (values[f.name] !== "") body[f.name] = values[f.name];
    }
    onSubmit(body);
  }

  return (
    <form onSubmit={submit} noValidate>
      {sections.map((section) => {
        const fields = section.fields.filter((n) => byName.has(n));
        if (fields.length === 0) return null;
        return (
          <fieldset key={section.title} className="form-block">
            <legend className="form-section">{section.title}</legend>
            {section.hint && <p className="form-section-hint">{section.hint}</p>}
            <div className="input-grid">
              {fields.map((name) => {
                const { field, kind } = byName.get(name);
                return <InputField key={name} field={field} kind={kind} value={values[name]} onChange={set(name)} error={errors[name]} />;
              })}
            </div>
          </fieldset>
        );
      })}
      <div className="form-actions">
        <p className="muted small"><span className="required">*</span> Required. Gender is not collected: the model does not use it.</p>
        <Button variant="primary" type="submit" icon={ClipboardCheck} disabled={submitting}>
          {submitting ? "Saving assessment…" : "Save assessment"}
        </Button>
      </div>
    </form>
  );
}

function Steps({ current }) {
  const steps = ["Student", "Details", "Result"];
  return (
    <ol className="steps" aria-label="Assessment steps">
      {steps.map((label, i) => {
        const n = i + 1;
        const state = n < current ? "is-done" : n === current ? "is-current" : "";
        return (
          <li key={label} className={state} aria-current={n === current ? "step" : undefined}>
            <span>{n}</span>{label}
          </li>
        );
      })}
    </ol>
  );
}

export default function Assess({ query }) {
  const studentId = query.student || null;
  const info = useModelInfo();
  const student = useResource(
    (signal) => (studentId ? api.getStudent(studentId, { signal }) : Promise.resolve(null)), [studentId]);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [errors, setErrors] = useState({});
  const [submitting, setSubmitting] = useState(false);
  const [planning, setPlanning] = useState(null);

  async function run(body) {
    setSubmitting(true);
    setError(null);
    setErrors({});
    try {
      setResult(await api.assessStudent(studentId, body));
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (err) {
      setErrors(err.fieldErrors ? err.fieldErrors() : {});
      setError(err);
    } finally {
      setSubmitting(false);
    }
  }

  const select = (id) => {
    setResult(null);
    setError(null);
    navigate("/assess", { student: id });
  };

  const step = result ? 3 : studentId ? 2 : 1;

  return (
    <div className="page">
      <BackLink to="/assessments">Assessments</BackLink>
      <PageHeader eyebrow="Assessments" title="New assessment"
        description="Record a student's current academic signals. The result is saved to their assessment history."
        actions={<Steps current={step} />} />
      {!result && <p className="page-note"><Icon as={Info} size={17} />{DECISION_SUPPORT_NOTE}</p>}

      <Card title="Student" subtitle={studentId ? null : "Search for the student you want to assess."}>
        <StudentPicker selectedId={studentId} onSelect={select} />
      </Card>

      {result && (
        <Card title="Result" subtitle="Saved to the student's assessment history."
          actions={<>
            <Button onClick={() => setResult(null)}>Assess again</Button>
            <Button variant="primary" onClick={() => navigate(`/students/${studentId}`)}>Open student</Button>
          </>}>
          <AssessmentResult assessment={result} bands={info.data?.risk_bands.bands}
            onCreateIntervention={(r) => setPlanning(r)} />
        </Card>
      )}

      {studentId && !result && (
        <Card title="Assessment details" subtitle="Values are checked by the server before anything is saved.">
          {error && <Alert kind="error" title="Assessment not saved">
            {error.code === "invalid_input" ? "Check the highlighted fields." : error.message}
          </Alert>}
          {info.error ? <ErrorState error={info.error} onRetry={info.reload} /> : !info.data || student.loading ? <Spinner /> : (
            <InputsForm key={studentId} info={info.data} student={student.data} onSubmit={run} submitting={submitting} errors={errors} />
          )}
        </Card>
      )}

      {planning && result && (
        <InterventionCreateForm
          studentId={studentId}
          studentCode={student.data?.student_code}
          preset={{ intervention_type: planning.type, description: planning.description, priority: planning.priority, assessment_id: result.assessment_id }}
          onClose={() => setPlanning(null)}
          onSaved={() => { setPlanning(null); navigate(`/students/${studentId}`); }}
        />
      )}
    </div>
  );
}
