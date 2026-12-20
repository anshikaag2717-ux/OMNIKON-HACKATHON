import { useState } from "react";
import { api } from "../api/endpoints.js";
import { AssessmentResult, DECISION_SUPPORT_NOTE } from "../components/AssessmentResult.jsx";
import { modelDepartmentFor } from "../lib/format.js";
import { InterventionCreateForm } from "../components/InterventionForms.jsx";
import { Alert, Button, Card, ErrorState, Field, Link, PageHeader, Spinner } from "../components/ui.jsx";
import { navigate, useDebounced, useResource } from "../lib/hooks.js";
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
          <span className="muted"><span className="mono">{s.student_code}</span> · {s.department} · {s.semester}</span>
        </div>
        <Button size="sm" onClick={() => onSelect(null)}>Change</Button>
      </div>
    );
  }
  return (
    <div className="picker">
      <input type="search" placeholder="Search by name or student ID…" aria-label="Search students"
        value={text} onChange={(e) => setText(e.target.value)} maxLength={100} autoFocus />
      {results.error ? <ErrorState error={results.error} onRetry={results.reload} compact /> : !results.data ? <Spinner /> :
        results.data.items.length === 0 ? (
          <p className="muted">No students found. <Link to="/students?new=1">Add a student</Link> first.</p>
        ) : (
          <ul className="list list-bordered">
            {results.data.items.map((s) => (
              <li key={s.id}>
                <button type="button" className="list-row" onClick={() => onSelect(s.id)}>
                  <div><strong>{s.name}</strong><span className="muted mono">{s.student_code}</span></div>
                  <span className="muted">{s.semester}</span>
                </button>
              </li>
            ))}
          </ul>
        )}
    </div>
  );
}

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

function InputsForm({ info, student, onSubmit, submitting, errors }) {
  const [values, setValues] = useState(() => initialInputs(info, student));
  const set = (name) => (e) => setValues((v) => ({ ...v, [name]: e.target.value }));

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
      <h3 className="form-section">Academic and situational signals</h3>
      <div className="input-grid">
        {info.inputs.numeric.map((f) => (
          <Field key={f.name} name={f.name} label={`${f.label}${f.unit ? ` (${f.unit})` : ""}`} required={f.required}
            error={errors[f.name]}
            hint={f.required ? `Valid ${f.valid_range[0]}–${f.valid_range[1]}` : `Optional · typical value used if blank (${f.imputed_with})`}>
            <input id={f.name} type="number" step="any" min={f.valid_range[0]} max={f.valid_range[1]}
              value={values[f.name]} onChange={set(f.name)} required={f.required} />
          </Field>
        ))}
      </div>
      <h3 className="form-section">Context</h3>
      <p className="muted small">The model groups programmes into five broad departments; the closest one is preselected.</p>
      <div className="input-grid">
        {info.inputs.categorical.map((f) => (
          <Field key={f.name} name={f.name} label={f.name.replace(/_/g, " ")} required={f.required} error={errors[f.name]}
            hint={f.required ? null : `Optional · "${f.imputed_with}" used if blank`}>
            <select id={f.name} value={values[f.name]} onChange={set(f.name)}>
              <option value="">{f.required ? "Select…" : "Not provided"}</option>
              {f.categories.map((c) => <option key={c} value={c}>{f.category_labels?.[c] || c}</option>)}
            </select>
          </Field>
        ))}
      </div>
      <p className="muted small">Gender is not collected: the model does not use it.</p>
      <div className="form-actions">
        <Button variant="primary" type="submit" disabled={submitting}>{submitting ? "Assessing…" : "Run and save assessment"}</Button>
      </div>
    </form>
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

  return (
    <div className="page">
      <Link to="/assessments" className="back-link">← Assessments</Link>
      <PageHeader eyebrow="Assessments" title="New assessment"
        description="Record a student's current academic signals. The result is saved to their assessment history." />
      {!result && <p className="page-note">{DECISION_SUPPORT_NOTE}</p>}

      <Card title="1. Student">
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
        <Card title="2. Inputs" subtitle="Fields marked * are required. Values are validated by the server.">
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
