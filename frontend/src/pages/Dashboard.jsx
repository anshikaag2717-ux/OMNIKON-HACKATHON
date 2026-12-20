import { useState } from "react";
import { api, STATUS_LABELS } from "../api/endpoints.js";
import { BarList, ShareBar } from "../components/charts.jsx";
import { InterventionEditor } from "../components/InterventionForms.jsx";
import { Button, Card, EmptyState, ErrorState, Link, PageHeader, PriorityBadge, RiskBadge, Spinner, StatusBadge } from "../components/ui.jsx";
import { formatDate, formatDateTime, formatProbability, humanize } from "../lib/format.js";
import { navigate, useResource } from "../lib/hooks.js";

function Stat({ label, value, note, to }) {
  const body = (
    <>
      <span className="stat-label">{label}</span>
      <strong className="stat-value">{value ?? "—"}</strong>
      {note && <span className="stat-note">{note}</span>}
    </>
  );
  return to ? <a className="stat stat-link" href={`#${to}`}>{body}</a> : <div className="stat">{body}</div>;
}

function interventionTotal(summary) {
  return Object.values(summary.interventions_by_status).reduce((sum, n) => sum + n, 0);
}

export default function Dashboard() {
  const summary = useResource((signal) => api.dashboardSummary({ signal }), []);
  const queue = useResource((signal) => api.listStudents({ sort: "risk", limit: 6 }, { signal }), []);
  const recent = useResource((signal) => api.listAssessments({ limit: 6 }, { signal }), []);
  const open = useResource(
    async (signal) => (await api.listInterventions({ state: "open", sort: "due", limit: 6 }, { signal })).items, []);
  const [editing, setEditing] = useState(null);

  const s = summary.data;

  const refreshAll = () => {
    summary.reload();
    queue.reload();
    recent.reload();
    open.reload();
  };

  return (
    <div className="page">
      <PageHeader
        eyebrow="Overview"
        title="Student success dashboard"
        description="Risk indicators help prioritize support. They should not determine a student's academic future."
        actions={<>
          <Button onClick={refreshAll}>Refresh</Button>
          <Button variant="primary" onClick={() => navigate("/assess")}>New assessment</Button>
        </>}
      />

      {summary.error ? <ErrorState error={summary.error} onRetry={summary.reload} /> : (
        <section className="stats-grid" aria-busy={summary.loading}>
          <Stat label="Students" value={s?.total_students} note={s ? `${s.assessed_students} assessed` : ""} to="/students" />
          <Stat label="High priority" value={s?.latest_risk_levels.High} note="Based on each student's latest assessment" to="/students?risk_level=High" />
          <Stat label="Open interventions" value={s?.open_interventions}
            note={s ? `${s.unassigned_open_interventions} unassigned` : ""} to="/interventions" />
          <Stat label="Overdue" value={s?.overdue_interventions} note="Open and past the due date" to="/interventions?state=overdue" />
        </section>
      )}

      {!summary.error && <div className="grid-2">
        <Card title="Students by risk level" subtitle="Each student is counted once, by their latest assessment.">
          {!s ? <Spinner /> : (
            <ShareBar
              label="Students by risk level"
              total={s.total_students}
              segments={[
                { key: "High", label: "High priority", value: s.latest_risk_levels.High, className: "fill-high" },
                { key: "Medium", label: "Elevated", value: s.latest_risk_levels.Medium, className: "fill-medium" },
                { key: "Low", label: "Standard", value: s.latest_risk_levels.Low, className: "fill-low" },
                { key: "none", label: "Not assessed", value: s.latest_risk_levels.not_assessed, className: "fill-none" },
              ]}
            />
          )}
        </Card>
        <Card title="Interventions by status"
          subtitle={s ? `${interventionTotal(s)} interventions recorded · ${s.open_interventions} open` : ""}>
          {!s ? <Spinner /> : (
            <BarList
              label="Interventions by status"
              rows={Object.entries(s.interventions_by_status).map(([k, v]) => ({ key: k, label: STATUS_LABELS[k], value: v }))}
              onSelect={(status) => navigate("/interventions", { status })}
            />
          )}
        </Card>
      </div>}

      <div className="grid-2">
        <Card title="Priority queue" subtitle="Students with the highest latest risk indicator first."
          actions={<Link to="/students?sort=risk">View all</Link>} padded={false}>
          {queue.error ? <ErrorState error={queue.error} onRetry={queue.reload} compact /> : !queue.data ? <Spinner /> :
            queue.data.items.length === 0 ? (
              <EmptyState title="No students yet" action={<Button onClick={() => navigate("/students", { new: 1 })}>Add a student</Button>}>
                Add a student to start.
              </EmptyState>
            ) : (
              <ul className="list">
                {queue.data.items.map((st) => (
                  <li key={st.id}>
                    <a className="list-row" href={`#/students/${st.id}`}>
                      <div>
                        <strong>{st.name}</strong>
                        <span className="muted mono">{st.student_code}</span>
                      </div>
                      <div className="list-row-end">
                        {st.latest_assessment && <span className="muted">{formatProbability(st.latest_assessment.risk_probability)}</span>}
                        <RiskBadge level={st.latest_assessment?.risk_level} />
                      </div>
                    </a>
                  </li>
                ))}
              </ul>
            )}
        </Card>

        <Card title="Recent assessments" subtitle="Newest first." actions={<Link to="/assessments">View all</Link>} padded={false}>
          {recent.error ? <ErrorState error={recent.error} onRetry={recent.reload} compact /> : !recent.data ? <Spinner /> :
            recent.data.items.length === 0 ? <EmptyState title="No assessments yet">Run an assessment for a student to see it here.</EmptyState> : (
              <ul className="list">
                {recent.data.items.map((a) => (
                  <li key={a.id}>
                    <a className="list-row" href={`#/students/${a.student_id}`}>
                      <div>
                        <strong className="mono">{a.student_code}</strong>
                        <span className="muted">{formatDateTime(a.assessment_date)}</span>
                      </div>
                      <div className="list-row-end">
                        <RiskBadge level={a.risk_level} />
                      </div>
                    </a>
                  </li>
                ))}
              </ul>
            )}
        </Card>
      </div>

      <Card title="Open interventions" subtitle="Soonest due first." actions={<Link to="/interventions">All interventions</Link>} padded={false}>
        {open.error ? <ErrorState error={open.error} onRetry={open.reload} compact /> : !open.data ? <Spinner /> :
          open.data.length === 0 ? <EmptyState title="No open interventions" /> : (
            <ul className="list">
              {open.data.map((i) => (
                <li key={i.id}>
                  <button type="button" className="list-row" onClick={() => setEditing(i.id)}>
                    <div>
                      <strong>{humanize(i.intervention_type)}</strong>
                      <span className="muted"><span className="mono">{i.student_code}</span> · {i.assigned_to || "Unassigned"} · due {formatDate(i.due_date)}</span>
                    </div>
                    <div className="list-row-end">
                      <PriorityBadge priority={i.priority} />
                      <StatusBadge intervention={i} />
                    </div>
                  </button>
                </li>
              ))}
            </ul>
          )}
      </Card>

      {editing && <InterventionEditor interventionId={editing} onClose={() => setEditing(null)} onChanged={refreshAll} />}
    </div>
  );
}
