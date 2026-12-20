import { useState } from "react";
import { api, NEXT_STATUSES, PRIORITIES, STATUS_LABELS } from "../api/endpoints.js";
import { formatDateTime, humanize } from "../lib/format.js";
import { useAdvisorNames } from "../lib/advisors.js";
import { useResource } from "../lib/hooks.js";
import { Alert, Button, Field, KeyValue, Link, Modal, PriorityBadge, Spinner, StatusBadge, ErrorState } from "./ui.jsx";
import { CircleCheck, Clock, X } from "../lib/icons.js";

const STATUS_ACTION_ICONS = { in_progress: Clock, completed: CircleCheck, cancelled: X };

const TYPES = ["academic_support", "attendance_followup", "wellbeing_support", "financial_guidance",
  "time_management", "advisor_meeting", "other"];

/** Assessments of one student, for the optional link. */
function useStudentAssessments(studentId) {
  return useResource(
    (signal) => api.listStudentAssessments(studentId, { limit: 50 }, { signal }),
    [studentId],
  );
}

function AssessmentSelect({ studentId, value, onChange, error }) {
  const { data, loading } = useStudentAssessments(studentId);
  return (
    <Field label="Linked assessment" name="assessment_id" error={error}
      hint="Optional: the assessment of this student that prompted the action.">
      <select id="assessment_id" value={value || ""} onChange={(e) => onChange(e.target.value || null)} disabled={loading}>
        <option value="">No linked assessment</option>
        {(data?.items || []).map((a) => (
          <option key={a.id} value={a.id}>
            {formatDateTime(a.assessment_date)} · {a.risk_level} · {(a.risk_probability * 100).toFixed(1)}%
          </option>
        ))}
      </select>
    </Field>
  );
}

/** Text fields shared by create and edit. */
function DetailFields({ values, set, errors, studentId, closed }) {
  const advisors = useAdvisorNames();
  return (
    <>
      <div className="form-row">
        <Field label="Type" name="intervention_type" required error={errors.intervention_type}>
          <input id="intervention_type" list="intervention-types" value={values.intervention_type}
            onChange={set("intervention_type")} maxLength={50} disabled={closed} />
          <datalist id="intervention-types">
            {TYPES.map((t) => <option key={t} value={t}>{humanize(t)}</option>)}
          </datalist>
        </Field>
        <Field label="Priority" name="priority" required error={errors.priority}>
          <select id="priority" value={values.priority} onChange={set("priority")} disabled={closed}>
            {PRIORITIES.map((p) => <option key={p}>{p}</option>)}
          </select>
        </Field>
      </div>
      <Field label="Description" name="description" required error={errors.description}>
        <textarea id="description" rows={3} value={values.description} onChange={set("description")}
          maxLength={2000} disabled={closed} />
      </Field>
      <div className="form-row">
        <Field label="Assigned advisor" name="assigned_to" error={errors.assigned_to} hint="Choose an advisor or type a name.">
          <input id="assigned_to" list="advisor-names" value={values.assigned_to} onChange={set("assigned_to")}
            maxLength={200} disabled={closed} autoComplete="off" />
          <datalist id="advisor-names">
            {(advisors.data || []).map((name) => <option key={name} value={name} />)}
          </datalist>
        </Field>
        <Field label="Due date" name="due_date" error={errors.due_date}>
          <input id="due_date" type="date" min="1900-01-01" max="2100-12-31" value={values.due_date}
            onChange={set("due_date")} disabled={closed} />
        </Field>
      </div>
      {!closed && (
        <AssessmentSelect studentId={studentId} value={values.assessment_id}
          onChange={(v) => set("assessment_id")({ target: { value: v } })} error={errors.assessment_id} />
      )}
    </>
  );
}

function blankToNull(v) {
  return typeof v === "string" && v.trim() === "" ? null : v;
}

function explain(err) {
  if (err.code === "invalid_input" && err.fieldErrors().assessment_id) {
    return "The linked assessment does not belong to this student.";
  }
  return err.message;
}

/** Create an intervention for a student (optionally pre-linked to an assessment / prefilled). */
export function InterventionCreateForm({ studentId, studentCode, preset = {}, onClose, onSaved }) {
  const [values, setValues] = useState({
    intervention_type: preset.intervention_type || "academic_support",
    description: preset.description || "",
    priority: preset.priority || "Medium",
    status: "planned",
    assigned_to: "",
    due_date: "",
    assessment_id: preset.assessment_id || null,
    outcome_notes: "",
  });
  const [errors, setErrors] = useState({});
  const [formError, setFormError] = useState(null);
  const [saving, setSaving] = useState(false);
  const set = (name) => (e) => setValues((v) => ({ ...v, [name]: e.target.value }));

  async function submit(e) {
    e.preventDefault();
    setSaving(true);
    setErrors({});
    setFormError(null);
    const body = Object.fromEntries(Object.entries(values).map(([k, v]) => [k, blankToNull(v)]).filter(([, v]) => v !== null));
    try {
      onSaved(await api.createIntervention(studentId, body));
    } catch (err) {
      setErrors(err.fieldErrors ? err.fieldErrors() : {});
      setFormError(explain(err));
      setSaving(false);
    }
  }

  return (
    <Modal title={`New intervention${studentCode ? ` · ${studentCode}` : ""}`} onClose={onClose} wide
      footer={<>
        <Button onClick={onClose}>Cancel</Button>
        <Button variant="primary" type="submit" form="intervention-form" disabled={saving}>
          {saving ? "Saving…" : "Create intervention"}
        </Button>
      </>}>
      <form id="intervention-form" onSubmit={submit} className="form-grid" noValidate>
        <p className="muted small">Sample workspace: keep descriptions and notes fictional.</p>
        {formError && <Alert kind="error">{formError}</Alert>}
        <DetailFields values={values} set={set} errors={errors} studentId={studentId} closed={false} />
        <div className="form-row">
          <Field label="Initial status" name="status" error={errors.status}>
            <select id="status" value={values.status} onChange={set("status")}>
              <option value="planned">Planned</option>
              <option value="in_progress">In progress</option>
            </select>
          </Field>
        </div>
        <Field label="Outcome notes" name="outcome_notes" error={errors.outcome_notes}>
          <textarea id="outcome_notes" rows={2} value={values.outcome_notes} onChange={set("outcome_notes")} maxLength={4000} />
        </Field>
      </form>
    </Modal>
  );
}

const EDITABLE = ["intervention_type", "description", "priority", "assigned_to", "due_date", "assessment_id", "outcome_notes"];

function toForm(i) {
  return Object.fromEntries(EDITABLE.map((k) => [k, i[k] ?? (k === "assessment_id" ? null : "")]));
}

/** View and edit one intervention; status changes follow the backend lifecycle. */
export function InterventionEditor({ interventionId, onClose, onChanged, onFollowUp }) {
  const { data: item, error, loading, reload } = useResource(
    (signal) => api.getIntervention(interventionId, { signal }), [interventionId]);
  if (loading && !item) {
    return <Modal title="Intervention" onClose={onClose}><Spinner /></Modal>;
  }
  if (error && !item) {
    return <Modal title="Intervention" onClose={onClose}><ErrorState error={error} onRetry={reload} /></Modal>;
  }
  return <EditorBody key={item.id} item={item} onClose={onClose}
    onChanged={(updated) => { reload(); onChanged?.(updated); }} onFollowUp={onFollowUp} />;
}

function EditorBody({ item, onClose, onChanged, onFollowUp }) {
  const closed = item.status === "completed" || item.status === "cancelled";
  const [values, setValues] = useState(() => toForm(item));
  const [errors, setErrors] = useState({});
  const [message, setMessage] = useState(null);
  const [saving, setSaving] = useState(false);
  const set = (name) => (e) => setValues((v) => ({ ...v, [name]: e.target.value }));

  async function patch(body, success) {
    setSaving(true);
    setErrors({});
    setMessage(null);
    try {
      const updated = await api.updateIntervention(item.id, body);
      if ("status" in body) {
        // A status change saves only the status: show the stored values again
        // (discarding unsaved edits, which a closed intervention could not
        // accept anyway), keeping any notes being typed.
        setValues((v) => ({ ...toForm(updated), outcome_notes: v.outcome_notes }));
      }
      setMessage({ kind: "success", text: success });
      onChanged(updated);
    } catch (err) {
      setErrors(err.fieldErrors ? err.fieldErrors() : {});
      setMessage({ kind: "error", text: explain(err) });
    } finally {
      setSaving(false);
    }
  }

  function save(e) {
    e.preventDefault();
    const original = toForm(item);
    const changes = {};
    // A closed intervention accepts only outcome notes (backend lifecycle rule).
    for (const k of closed ? ["outcome_notes"] : EDITABLE) {
      const next = blankToNull(values[k]);
      const before = blankToNull(original[k]);
      if (next !== before) changes[k] = next;
    }
    if (Object.keys(changes).length === 0) {
      setMessage({ kind: "info", text: "No changes to save." });
      return;
    }
    patch(changes, "Changes saved.");
  }

  const transitions = NEXT_STATUSES[item.status];

  return (
    <Modal title={humanize(item.intervention_type)} onClose={onClose} wide
      footer={<>
        <Button onClick={onClose}>Close</Button>
        <Button variant="primary" type="submit" form="intervention-edit" disabled={saving}>
          {saving ? "Saving…" : closed ? "Save notes" : "Save changes"}
        </Button>
      </>}>
      <div className="editor-summary">
        <StatusBadge intervention={item} />
        <PriorityBadge priority={item.priority} />
        <Link to={`/students/${item.student_id}`}>Student {item.student_code}</Link>
      </div>
      <KeyValue items={[
        ["Created", formatDateTime(item.created_at)],
        ["Completed", item.completed_at ? formatDateTime(item.completed_at) : "Not completed"],
        ["Linked assessment", item.assessment_id ? "Yes" : "None"],
      ]} />

      {message && <Alert kind={message.kind} onClose={() => setMessage(null)}>{message.text}</Alert>}

      <div className="status-actions">
        <span className="muted">Status:</span>
        {transitions.length === 0 ? (
          <span className="muted">
            {STATUS_LABELS[item.status]} interventions are closed and cannot be reopened; only outcome notes can change.
            {onFollowUp && <> <button type="button" className="link-button" onClick={() => onFollowUp(item)}>Create a follow-up</button></>}
          </span>
        ) : transitions.map((s) => (
          <Button key={s} size="sm" variant={s === "completed" ? "primary" : s === "cancelled" ? "danger-ghost" : "secondary"}
            icon={STATUS_ACTION_ICONS[s]} disabled={saving}
            onClick={() => {
              if (s === "cancelled" && !window.confirm("Cancel this intervention? Closed interventions cannot be reopened.")) return;
              if (s === "completed" && !window.confirm("Mark as completed? Closed interventions cannot be reopened.")) return;
              patch({ status: s }, `Status changed to ${STATUS_LABELS[s]}.`);
            }}>
            {s === "in_progress" ? "Start" : s === "completed" ? "Mark completed" : "Cancel intervention"}
          </Button>
        ))}
      </div>

      <form id="intervention-edit" onSubmit={save} className="form-grid" noValidate>
        <DetailFields values={values} set={set} errors={errors} studentId={item.student_id} closed={closed} />
        <Field label="Outcome notes" name="outcome_notes" error={errors.outcome_notes}
          hint={closed ? "Notes can be corrected after closing, but not removed." : "What happened; visible only in this view."}>
          <textarea id="outcome_notes" rows={4} value={values.outcome_notes} onChange={set("outcome_notes")} maxLength={4000} />
        </Field>
      </form>
    </Modal>
  );
}
