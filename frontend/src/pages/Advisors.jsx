import { Alert, Card, EmptyState, ErrorState, PageHeader, Spinner } from "../components/ui.jsx";
import { loadAllInterventions } from "../lib/advisors.js";
import { useResource } from "../lib/hooks.js";
import { UserRoundCheck } from "../lib/icons.js";

const OPEN = new Set(["planned", "in_progress"]);

/** Caseload per advisor, derived from intervention records (assigned_to). */
function caseloads(all, overdue) {
  const overdueIds = new Set(overdue.map((i) => i.id));
  const rows = new Map();
  for (const i of all) {
    const name = i.assigned_to || null;
    if (!rows.has(name)) {
      rows.set(name, { name, students: new Set(), open: 0, overdue: 0, completed: 0, cancelled: 0 });
    }
    const row = rows.get(name);
    row.students.add(i.student_id);
    if (OPEN.has(i.status)) row.open += 1;
    if (overdueIds.has(i.id)) row.overdue += 1;
    if (i.status === "completed") row.completed += 1;
    if (i.status === "cancelled") row.cancelled += 1;
  }
  const named = [...rows.values()].filter((r) => r.name).sort((a, b) => b.open - a.open || a.name.localeCompare(b.name));
  return { named, unassigned: rows.get(null) || null };
}

const interventionsLink = (params) => `#/interventions?${new URLSearchParams(params)}`;

export default function Advisors() {
  const { data, error, reload } = useResource(async (signal) => {
    const [all, overdue] = await Promise.all([
      loadAllInterventions({}, signal),
      loadAllInterventions({ state: "overdue" }, signal),
    ]);
    return { ...caseloads(all.items, overdue.items), complete: all.complete && overdue.complete, total: all.total };
  }, []);

  return (
    <div className="page">
      <PageHeader eyebrow="People" title="Advisors"
        description="Caseloads of the advisors and mentors assigned to student interventions." />

      {error ? <ErrorState error={error} onRetry={reload} /> : !data ? <Spinner /> : (
        <>
          {!data.complete && (
            <Alert kind="warning">Only the first 5,000 interventions are included in these totals.</Alert>
          )}
          <Card padded={false}>
            {data.named.length === 0 ? (
              <EmptyState icon={UserRoundCheck} title="No advisors assigned yet">
                Assign an advisor when you create or update an intervention, and they will appear here.
              </EmptyState>
            ) : (
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th>Advisor</th><th className="num">Students</th><th className="num">Open</th>
                      <th className="num">Overdue</th><th className="num">Completed</th><th className="num">Cancelled</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.named.map((r) => (
                      <tr key={r.name}>
                        <td><a className="cell-primary" href={interventionsLink({ assigned_to: r.name, state: "open", sort: "due" })}>{r.name}</a></td>
                        <td className="num">{r.students.size}</td>
                        <td className="num">{r.open}</td>
                        <td className="num">
                          {r.overdue ? <a href={interventionsLink({ assigned_to: r.name, state: "overdue" })}>{r.overdue}</a> : "—"}
                        </td>
                        <td className="num">{r.completed || "—"}</td>
                        <td className="num">{r.cancelled || "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
          <p className="muted small">
            {data.unassigned
              ? `${data.unassigned.open} open intervention${data.unassigned.open === 1 ? " has" : "s have"} no advisor yet. `
              : ""}
            Advisors are the names recorded on interventions. Advisor profiles and caseload limits are not managed in
            Student Root yet.
          </p>
        </>
      )}
    </div>
  );
}
