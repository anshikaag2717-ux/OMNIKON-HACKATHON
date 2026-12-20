import { useState } from "react";
import { api, PRIORITIES, STATUSES, STATUS_LABELS } from "../api/endpoints.js";
import { InterventionCreateForm, InterventionEditor } from "../components/InterventionForms.jsx";
import { Button, Card, EmptyState, ErrorState, PageHeader, Pagination, PriorityBadge, Spinner, StatusBadge } from "../components/ui.jsx";
import { Icon } from "../components/Icon.jsx";
import { formatDate, humanize } from "../lib/format.js";
import { CalendarDays, Handshake, ListFilter } from "../lib/icons.js";
import { useAdvisorNames } from "../lib/advisors.js";
import { navigate, useResource } from "../lib/hooks.js";

const LIMIT = 20;
const KEYS = ["state", "status", "priority", "assigned_to", "due_from", "due_to", "sort", "offset"];

export default function Interventions({ query }) {
  const filters = Object.fromEntries(KEYS.map((k) => [k, query[k] || ""]));
  const offset = Math.max(0, Number(filters.offset) || 0);
  const advisors = useAdvisorNames();
  // Keep a name from the URL selectable even if no intervention carries it any more.
  const advisorOptions = [...new Set([...(advisors.data || []), ...(filters.assigned_to ? [filters.assigned_to] : [])])];
  const [openId, setOpenId] = useState(null);
  const [followUp, setFollowUp] = useState(null);

  const update = (changes) => navigate("/interventions", { ...filters, offset: 0, ...changes });
  const params = Object.fromEntries(
    Object.entries({ ...filters, offset, limit: LIMIT }).filter(([, v]) => v !== "" && v !== undefined));
  const { data, error, loading, reload } = useResource(
    (signal) => api.listInterventions(params, { signal }), [JSON.stringify(params)]);
  const filtered = KEYS.some((k) => k !== "offset" && k !== "sort" && filters[k]);

  return (
    <div className="page">
      <PageHeader eyebrow="Follow-up" title="Interventions"
        description="Support planned or provided for students. Open an item to assign an advisor, set a due date, record notes or update its status." />

      <Card padded={false}>
        <div className="toolbar">
          <Icon as={ListFilter} className="toolbar-icon" />
          <select aria-label="State" value={filters.state} onChange={(e) => update({ state: e.target.value })}>
            <option value="">Open and closed</option>
            <option value="open">Open</option>
            <option value="overdue">Overdue</option>
            <option value="closed">Closed</option>
          </select>
          <select aria-label="Status" value={filters.status} onChange={(e) => update({ status: e.target.value })}>
            <option value="">Any status</option>
            {STATUSES.map((s) => <option key={s} value={s}>{STATUS_LABELS[s]}</option>)}
          </select>
          <select aria-label="Priority" value={filters.priority} onChange={(e) => update({ priority: e.target.value })}>
            <option value="">Any priority</option>
            {PRIORITIES.map((p) => <option key={p}>{p}</option>)}
          </select>
          <select aria-label="Assigned advisor" value={filters.assigned_to} onChange={(e) => update({ assigned_to: e.target.value })}>
            <option value="">Any advisor</option>
            {advisorOptions.map((name) => <option key={name} value={name}>{name}</option>)}
          </select>
          <label className="inline-label">Due from
            <input type="date" value={filters.due_from} onChange={(e) => update({ due_from: e.target.value })} />
          </label>
          <label className="inline-label">to
            <input type="date" value={filters.due_to} onChange={(e) => update({ due_to: e.target.value })} />
          </label>
          <select aria-label="Sort order" value={filters.sort || "created"} onChange={(e) => update({ sort: e.target.value })}>
            <option value="created">Newest first</option>
            <option value="due">Due soonest</option>
          </select>
          {filtered && <Button size="sm" variant="ghost" onClick={() => navigate("/interventions", { sort: filters.sort })}>Clear filters</Button>}
        </div>

        {error ? <ErrorState error={error} onRetry={reload} /> : !data ? <Spinner /> : data.items.length === 0 && data.total > 0 ? (
          <EmptyState title="This page is past the last result"
            action={<Button onClick={() => update({ offset: 0 })}>Go to the first page</Button>} />
        ) : data.items.length === 0 ? (
          <EmptyState icon={filtered ? ListFilter : Handshake} title={filtered ? "No interventions match these filters" : "No interventions yet"}>
            {!filtered && "Create interventions from a student's page or from an assessment's suggested support."}
          </EmptyState>
        ) : (
          <div className={`table-wrap ${loading ? "is-loading" : ""}`}>
            <table className="table">
              <thead>
                <tr>
                  <th>Intervention</th><th>Student</th><th>Priority</th><th>Status</th>
                  <th>Advisor</th><th>Due</th><th>Completed</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((i) => (
                  <tr key={i.id} className="row-link" onClick={() => setOpenId(i.id)}>
                    <td>
                      <button type="button" className="link-button cell-primary" onClick={(e) => { e.stopPropagation(); setOpenId(i.id); }}>
                        {humanize(i.intervention_type)}
                      </button>
                      <span className="cell-secondary clamp">{i.description}</span>
                    </td>
                    <td><a href={`#/students/${i.student_id}`} className="mono" onClick={(e) => e.stopPropagation()}>{i.student_code}</a></td>
                    <td><PriorityBadge priority={i.priority} /></td>
                    <td><StatusBadge intervention={i} /></td>
                    <td>{i.assigned_to || <span className="muted">No advisor yet</span>}</td>
                    <td>{i.due_date ? <span className="inline-meta"><Icon as={CalendarDays} size={15} />{formatDate(i.due_date)}</span> : "—"}</td>
                    <td>{i.completed_at ? formatDate(i.completed_at) : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {data && <Pagination total={data.total} limit={LIMIT} offset={offset} onChange={(o) => update({ offset: o })} />}
      </Card>

      {openId && <InterventionEditor interventionId={openId} onClose={() => setOpenId(null)} onChanged={reload}
        onFollowUp={(i) => { setOpenId(null); setFollowUp(i); }} />}
      {followUp && <InterventionCreateForm studentId={followUp.student_id} studentCode={followUp.student_code}
        preset={{ intervention_type: followUp.intervention_type, priority: followUp.priority, assessment_id: followUp.assessment_id,
          description: `Follow-up: ${followUp.description}`.slice(0, 2000) }}
        onClose={() => setFollowUp(null)} onSaved={() => { setFollowUp(null); reload(); }} />}
    </div>
  );
}
