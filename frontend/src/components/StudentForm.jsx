import { useState } from "react";
import { api, SEMESTERS } from "../api/endpoints.js";
import { Alert, Button, Field, Modal } from "./ui.jsx";

const EMPTY = { student_code: "", name: "", department: "", semester: "Year 1", enrollment_year: new Date().getFullYear() };

/** Create (student = null) or edit a student. Calls onSaved(student) after success. */
export function StudentForm({ student, onClose, onSaved }) {
  const editing = Boolean(student);
  const [values, setValues] = useState(() => (editing ? {
    student_code: student.student_code, name: student.name, department: student.department,
    semester: student.semester, enrollment_year: student.enrollment_year,
  } : EMPTY));
  const [errors, setErrors] = useState({});
  const [formError, setFormError] = useState(null);
  const [saving, setSaving] = useState(false);

  const set = (name) => (e) => setValues((v) => ({ ...v, [name]: e.target.value }));

  async function submit(e) {
    e.preventDefault();
    setSaving(true);
    setErrors({});
    setFormError(null);
    const body = { ...values, enrollment_year: Number(values.enrollment_year) };
    // PATCH sends only the fields that changed.
    const changes = editing ? Object.fromEntries(Object.entries(body).filter(([k, v]) => v !== student[k])) : body;
    if (editing && Object.keys(changes).length === 0) {
      onClose();
      return;
    }
    try {
      const saved = editing ? await api.updateStudent(student.id, changes) : await api.createStudent(body);
      onSaved(saved);
    } catch (err) {
      setErrors(err.fieldErrors ? err.fieldErrors() : {});
      setFormError(err.code === "conflict" ? "Another student already uses this student code." : err.message);
      setSaving(false);
    }
  }

  return (
    <Modal
      title={editing ? "Edit student" : "Add student"}
      onClose={onClose}
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button variant="primary" type="submit" form="student-form" disabled={saving}>
            {saving ? "Saving…" : editing ? "Save changes" : "Add student"}
          </Button>
        </>
      }
    >
      <form id="student-form" onSubmit={submit} className="form-grid" noValidate>
        <p className="muted small">Sample workspace: enter fictional names and IDs only.</p>
        {formError && <Alert kind="error">{formError}</Alert>}
        <Field label="Student ID" name="student_code" required error={errors.student_code}
          hint="Letters, digits, - _ / . (stored in upper case), e.g. SR26CSE001">
          <input id="student_code" value={values.student_code} onChange={set("student_code")} maxLength={50} required autoComplete="off" />
        </Field>
        <Field label="Full name" name="name" required error={errors.name}>
          <input id="name" value={values.name} onChange={set("name")} maxLength={200} required autoComplete="off" />
        </Field>
        <Field label="Department" name="department" required error={errors.department} hint="e.g. Computer Science">
          <input id="department" value={values.department} onChange={set("department")} maxLength={100} required />
        </Field>
        <div className="form-row">
          <Field label="Year of study" name="semester" required error={errors.semester}>
            <select id="semester" value={values.semester} onChange={set("semester")}>
              {SEMESTERS.map((s) => <option key={s}>{s}</option>)}
            </select>
          </Field>
          <Field label="Enrolment year" name="enrollment_year" required error={errors.enrollment_year}>
            <input id="enrollment_year" type="number" min={1900} max={2100} value={values.enrollment_year}
              onChange={set("enrollment_year")} required />
          </Field>
        </div>
      </form>
    </Modal>
  );
}
