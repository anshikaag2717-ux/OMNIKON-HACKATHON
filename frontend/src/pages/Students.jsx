import { useEffect, useState } from "react";
import { api, SEMESTERS } from "../api/endpoints.js";
import { StudentForm } from "../components/StudentForm.jsx";
import { Button, Card, EmptyState, ErrorState, PageHeader, Pagination, RiskBadge, Spinner } from "../components/ui.jsx";
import { formatDate, formatProbability } from "../lib/format.js";
import { navigate, useDebounced, useResource } from "../lib/hooks.js";

const LIMIT = 20;

/** Filters live in the URL (#/students?q=...), so links and the back button keep them. */
export default function Students({ query }) {
  const filters = {
    q: query.q || "",
    risk_level: query.risk_level || "",
    semester: query.semester || "",
    department: query.department || "",
    sort: query.sort || "code",
    offset: Math.max(0, Number(query.offset) || 0),
  };
  const [search, setSearch] = useState(filters.q);
  const [department, setDepartment] = useState(filters.department);
  const debouncedSearch = useDebounced(search.trim());
  const debouncedDepartment = useDebounced(department.trim());
  const [creating, setCreating] = useState(query.new === "1");

  // When the URL changes from outside (a link, Back, the sidebar), show its
  // values in the text inputs (state adjusted during render, as React advises).
  const [seen, setSeen] = useState({ q: filters.q, department: filters.department });
  if (seen.q !== filters.q || seen.department !== filters.department) {
    setSeen({ q: filters.q, department: filters.department });
    if (filters.q !== search.trim()) setSearch(filters.q);
    if (filters.department !== department.trim()) setDepartment(filters.department);
  }

  const update = (changes) => navigate("/students", { ...filters, offset: 0, ...changes });

  // Push each debounced text input into the URL on its own, only when it
  // changes, so one input never re-applies an older value of the other.
  useEffect(() => {
    if (debouncedSearch !== filters.q) update({ q: debouncedSearch });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [debouncedSearch]);
  useEffect(() => {
    if (debouncedDepartment !== filters.department) update({ department: debouncedDepartment });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [debouncedDepartment]);

  const params = {
    limit: LIMIT,
    offset: filters.offset,
    sort: filters.sort,
    q: filters.q || undefined,
    risk_level: filters.risk_level || undefined,
    semester: filters.semester || undefined,
    department: filters.department || undefined,
  };
  const { data, error, loading, reload } = useResource(
    (signal) => api.listStudents(params, { signal }),
    [JSON.stringify(params)],
  );

  const filtered = filters.q || filters.risk_level || filters.semester || filters.department;

  return (
    <div className="page">
      <PageHeader
        eyebrow="Records"
        title="Students"
        description="Synthetic student records with each student's latest assessment and open interventions."
        actions={<Button variant="primary" onClick={() => setCreating(true)}>Add student</Button>}
      />

      <Card padded={false}>
        <div className="toolbar">
          <input className="search" type="search" placeholder="Search by code or name…" aria-label="Search students"
            value={search} onChange={(e) => setSearch(e.target.value)} maxLength={100} />
          <select aria-label="Latest risk band" value={filters.risk_level} onChange={(e) => update({ risk_level: e.target.value })}>
            <option value="">All risk bands</option>
            <option value="High">High priority</option>
            <option value="Medium">Elevated</option>
            <option value="Low">Standard</option>
            <option value="not_assessed">Not assessed</option>
          </select>
          <select aria-label="Year of study" value={filters.semester} onChange={(e) => update({ semester: e.target.value })}>
            <option value="">All years</option>
            {SEMESTERS.map((s) => <option key={s}>{s}</option>)}
          </select>
          <input aria-label="Department (exact)" placeholder="Department" value={department}
            onChange={(e) => setDepartment(e.target.value)} maxLength={100} className="toolbar-narrow" />
          <select aria-label="Sort order" value={filters.sort} onChange={(e) => update({ sort: e.target.value })}>
            <option value="code">Sort: student code</option>
            <option value="risk">Sort: highest risk first</option>
          </select>
          {filtered && (
            <Button size="sm" variant="ghost" onClick={() => { setSearch(""); setDepartment(""); navigate("/students", { sort: filters.sort }); }}>
              Clear filters
            </Button>
          )}
        </div>

        {error ? <ErrorState error={error} onRetry={reload} /> : !data ? <Spinner /> : data.items.length === 0 && data.total > 0 ? (
          <EmptyState title="This page is past the last result"
            action={<Button onClick={() => update({ offset: 0 })}>Go to the first page</Button>} />
        ) : data.items.length === 0 ? (
          filtered ? <EmptyState title="No students match these filters" /> : (
            <EmptyState title="No students yet" action={<Button variant="primary" onClick={() => setCreating(true)}>Add student</Button>}>
              Create a synthetic student record to begin.
            </EmptyState>
          )
        ) : (
          <div className={`table-wrap ${loading ? "is-loading" : ""}`}>
            <table className="table">
              <thead>
                <tr>
                  <th>Student</th>
                  <th>Department</th>
                  <th>Year</th>
                  <th>Latest risk</th>
                  <th className="num">Estimate</th>
                  <th>Last assessed</th>
                  <th className="num">Open actions</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((s) => (
                  <tr key={s.id} className="row-link" onClick={() => navigate(`/students/${s.id}`)}>
                    <td>
                      <a href={`#/students/${s.id}`} className="cell-primary" onClick={(e) => e.stopPropagation()}>{s.name}</a>
                      <span className="cell-secondary mono">{s.student_code}</span>
                    </td>
                    <td>{s.department}</td>
                    <td>{s.semester}</td>
                    <td><RiskBadge level={s.latest_assessment?.risk_level} /></td>
                    <td className="num">{formatProbability(s.latest_assessment?.risk_probability)}</td>
                    <td>{s.latest_assessment ? formatDate(s.latest_assessment.assessment_date) : "—"}</td>
                    <td className="num">{s.open_interventions || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {data && <Pagination total={data.total} limit={LIMIT} offset={filters.offset} onChange={(offset) => update({ offset })} />}
      </Card>

      {creating && (
        <StudentForm
          onClose={() => setCreating(false)}
          onSaved={(s) => { setCreating(false); navigate(`/students/${s.id}`); }}
        />
      )}
    </div>
  );
}
