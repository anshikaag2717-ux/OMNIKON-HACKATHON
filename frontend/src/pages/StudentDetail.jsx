import { useState } from "react";
import { api } from "../api/endpoints.js";
import { AssessmentResult } from "../components/AssessmentResult.jsx";
import { InterventionCreateForm, InterventionEditor } from "../components/InterventionForms.jsx";
import { StudentForm } from "../components/StudentForm.jsx";
import {
  Alert, BackLink, Button, Card, EmptyState, ErrorState, KeyValue, PageHeader, Pagination, PriorityBadge, RiskBadge,
  Spinner, StatusBadge,
} from "../components/ui.jsx";
import { formatDate, formatDateTime, formatPercentile, formatProbability, humanize } from "../lib/format.js";
import { Icon } from "../components/Icon.jsx";
import { navigate, useResource } from "../lib/hooks.js";
import { CalendarDays, ClipboardCheck, Handshake, Pencil, Plus, Trash2 } from "../lib/icons.js";
import { useModelInfo } from "../lib/modelInfo.js";

const HISTORY_LIMIT = 10;
const INTERVENTION_LIMIT = 10;

function AssessmentHistory({ studentId, selectedId, onSelect, version }) {
  const [offset, setOffset] = useState(0);
  const { data, error, reload } = useResource(
    (signal) => api.listStudentAssessments(studentId, { limit: HISTORY_LIMIT, offset }, { signal }),
    [studentId, offset, version]);
  if (error) return <ErrorState error={error} onRetry={reload} compact />;
  if (!data) return <Spinner />;
  if (data.total === 0) {
    return <EmptyState title="No assessments yet" icon={ClipboardCheck}
      action={<Button variant="primary" icon={ClipboardCheck} onClick={() => navigate("/assess", { student: studentId })}>Run first assessment</Button>}>
      Each assessment is kept as a permanent record.
    </EmptyState>;
  }
  return (
    <>
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr><th>Date</th><th>Risk level</th><th className="num">Estimate</th><th className="num">Percentile</th><th>Model</th></tr>
          </thead>
          <tbody>
            {data.items.map((a) => (
              <tr key={a.id} className={`row-link ${a.id === selectedId ? "row-selected" : ""}`} onClick={() => onSelect(a.id)}
                aria-selected={a.id === selectedId}>
                <td><button type="button" className="link-button" onClick={(e) => { e.stopPropagation(); onSelect(a.id); }}>{formatDateTime(a.assessment_date)}</button></td>
                <td><RiskBadge level={a.risk_level} /></td>
                <td className="num">{formatProbability(a.risk_probability)}</td>
                <td className="num">{formatPercentile(a.relative_risk_percentile)}</td>
                <td className="mono">{a.model_version}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Pagination total={data.total} limit={HISTORY_LIMIT} offset={offset} onChange={setOffset} />
    </>
  );
}

function SelectedAssessment({ studentId, selectedId, version, onPlan }) {
  const info = useModelInfo();
  // Without an explicit selection, show the newest assessment.
  const { data, error, loading, reload } = useResource(async (signal) => {
    let id = selectedId;
    if (!id) {
      const latest = await api.listStudentAssessments(studentId, { limit: 1 }, { signal });
      id = latest.items[0]?.id;
    }
    return id ? api.getAssessment(id, { signal }) : null;
  }, [studentId, selectedId, version]);
  if (error) return <ErrorState error={error} onRetry={reload} compact />;
  if (data === null) return loading ? <Card title="Latest assessment"><Spinner /></Card> : null;
  return (
    <Card title={selectedId ? "Selected assessment" : "Latest assessment"} subtitle="Saved assessments are not edited later.">
      <AssessmentResult assessment={data} bands={info.data?.risk_bands.bands} onCreateIntervention={(r) => onPlan(r, data.id)} />
    </Card>
  );
}

function Interventions({ studentId, version, onOpen }) {
  const [state, setState] = useState("");
  const [offset, setOffset] = useState(0);
  const { data, error, reload } = useResource(
    (signal) => api.listStudentInterventions(studentId, { limit: INTERVENTION_LIMIT, offset, state: state || undefined }, { signal }),
    [studentId, offset, state, version]);
  return (
    <>
      <div className="toolbar">
        <select aria-label="Intervention state" value={state} onChange={(e) => { setState(e.target.value); setOffset(0); }}>
          <option value="">All interventions</option>
          <option value="open">Open</option>
          <option value="overdue">Overdue</option>
          <option value="closed">Closed</option>
        </select>
      </div>
      {error ? <ErrorState error={error} onRetry={reload} compact /> : !data ? <Spinner /> : data.total === 0 ? (
        <EmptyState title={state ? "No interventions match" : "No interventions recorded"} icon={Handshake} />
      ) : (
        <>
          <ul className="list">
            {data.items.map((i) => (
              <li key={i.id}>
                <button type="button" className="list-row" onClick={() => onOpen(i.id)}>
                  <div>
                    <strong>{humanize(i.intervention_type)}</strong>
                    <span className="muted clamp">{i.description}</span>
                    <span className="muted small">
                      {i.assigned_to || "No advisor yet"} ·{" "}
                      <span className="inline-meta"><Icon as={CalendarDays} size={14} />{i.due_date ? `Due ${formatDate(i.due_date)}` : "No due date"}</span>
                      {i.completed_at && ` · completed ${formatDate(i.completed_at)}`}
                      {i.has_outcome_notes && " · has notes"}
                    </span>
                  </div>
                  <div className="list-row-end">
                    <PriorityBadge priority={i.priority} />
                    <StatusBadge intervention={i} />
                  </div>
                </button>
              </li>
            ))}
          </ul>
          <Pagination total={data.total} limit={INTERVENTION_LIMIT} offset={offset} onChange={setOffset} />
        </>
      )}
    </>
  );
}

/** Advisors on the student's open interventions (advisors are assigned per intervention). */
function useOpenAdvisors(studentId, version) {
  return useResource(async (signal) => {
    const data = await api.listStudentInterventions(studentId, { state: "open", limit: 200 }, { signal });
    return [...new Set(data.items.map((i) => i.assigned_to).filter(Boolean))].sort((a, b) => a.localeCompare(b));
  }, [studentId, version]);
}

export default function StudentDetail({ id }) {
  const student = useResource((signal) => api.getStudent(id, { signal }), [id]);
  const [editing, setEditing] = useState(false);
  const [planning, setPlanning] = useState(null);       // {preset} for the create form
  const [openId, setOpenId] = useState(null);
  const [selectedAssessment, setSelectedAssessment] = useState(null);
  const [version, setVersion] = useState(0);
  const [notice, setNotice] = useState(null);
  const bump = () => setVersion((v) => v + 1);
  const advisors = useOpenAdvisors(id, version);

  if (student.error) {
    return (
      <div className="page">
        <BackLink to="/students">Students</BackLink>
        <ErrorState error={student.error.status === 404 ? { message: "This student does not exist (it may have been deleted)." } : student.error}
          onRetry={student.error.status === 404 ? undefined : student.reload} />
      </div>
    );
  }
  if (!student.data) return <div className="page"><Spinner /></div>;
  const s = student.data;

  async function remove() {
    if (!window.confirm(`Delete ${s.name} (${s.student_code})? This cannot be undone.`)) return;
    try {
      await api.deleteStudent(s.id);
      navigate("/students");
    } catch (err) {
      setNotice({ kind: "error", text: err.code === "conflict"
        ? "This student has assessments or interventions, so the record is kept to preserve history."
        : err.message });
    }
  }

  return (
    <div className="page">
      <BackLink to="/students">Students</BackLink>
      <PageHeader
        eyebrow={s.student_code}
        title={s.name}
        description={`${s.department} · ${s.semester} · enrolled ${s.enrollment_year}`}
        actions={<>
          <Button variant="danger-ghost" icon={Trash2} onClick={remove}>Delete</Button>
          <Button icon={Pencil} onClick={() => setEditing(true)}>Edit</Button>
          <Button icon={Handshake} onClick={() => setPlanning({ preset: {} })}>New intervention</Button>
          <Button variant="primary" icon={ClipboardCheck} onClick={() => navigate("/assess", { student: s.id })}>New assessment</Button>
        </>}
      />
      {notice && <Alert kind={notice.kind} onClose={() => setNotice(null)}>{notice.text}</Alert>}

      <div className="grid-detail">
        <div className="stack">
          <SelectedAssessment studentId={s.id} selectedId={selectedAssessment} version={version}
            onPlan={(r, assessmentId) => setPlanning({ preset: {
              intervention_type: r.type, description: r.description, priority: r.priority, assessment_id: assessmentId,
            } })} />
          <Card title="Assessment history" subtitle="Newest first. Select a row to view its factors." padded={false}>
            <AssessmentHistory studentId={s.id} selectedId={selectedAssessment} onSelect={setSelectedAssessment} version={version} />
          </Card>
        </div>
        <div className="stack">
          <Card title="Student record">
            <KeyValue list items={[
              ["Student ID", <span className="mono" key="c">{s.student_code}</span>],
              ["Department", s.department],
              ["Year of study", s.semester],
              ["Enrolment year", s.enrollment_year],
              ["Advisor", advisors.error ? "—" : !advisors.data ? "…" : advisors.data.length ? advisors.data.join(", ") : "Not assigned"],
              ["Record updated", formatDateTime(s.updated_at)],
            ]} />
          </Card>
          <Card title="Interventions" actions={<Button size="sm" icon={Plus} onClick={() => setPlanning({ preset: {} })}>Add</Button>} padded={false}>
            <Interventions studentId={s.id} version={version} onOpen={setOpenId} />
          </Card>
        </div>
      </div>

      {editing && <StudentForm student={s} onClose={() => setEditing(false)}
        onSaved={() => { setEditing(false); student.reload(); setNotice({ kind: "success", text: "Student updated." }); }} />}
      {planning && <InterventionCreateForm studentId={s.id} studentCode={s.student_code} preset={planning.preset}
        onClose={() => setPlanning(null)}
        onSaved={() => { setPlanning(null); bump(); setNotice({ kind: "success", text: "Intervention created." }); }} />}
      {openId && <InterventionEditor interventionId={openId} onClose={() => setOpenId(null)} onChanged={bump}
        onFollowUp={(i) => { setOpenId(null); setPlanning({ preset: {
          intervention_type: i.intervention_type, priority: i.priority, assessment_id: i.assessment_id,
          description: `Follow-up: ${i.description}`.slice(0, 2000),
        } }); }} />}
    </div>
  );
}
