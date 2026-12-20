import { api } from "../api/endpoints.js";
import { Button, Card, EmptyState, ErrorState, PageHeader, Pagination, RiskBadge, Spinner } from "../components/ui.jsx";
import { Icon } from "../components/Icon.jsx";
import { formatDateTime, formatPercentile, formatProbability } from "../lib/format.js";
import { ClipboardCheck, ListFilter } from "../lib/icons.js";
import { RISK_LABELS } from "../lib/labels.js";
import { navigate, useResource } from "../lib/hooks.js";

const LIMIT = 20;

/** All stored assessments, newest first (filters live in the URL). */
export default function Assessments({ query }) {
  const filters = {
    risk_level: query.risk_level || "",
    offset: Math.max(0, Number(query.offset) || 0),
  };
  const update = (changes) => navigate("/assessments", { ...filters, offset: 0, ...changes });
  const params = { limit: LIMIT, offset: filters.offset, risk_level: filters.risk_level || undefined };
  const { data, error, loading, reload } = useResource(
    (signal) => api.listAssessments(params, { signal }), [JSON.stringify(params)]);

  return (
    <div className="page">
      <PageHeader
        eyebrow="Records"
        title="Assessments"
        description="Every saved assessment, newest first. Open a student to see their full history and suggested support."
        actions={<Button variant="primary" icon={ClipboardCheck} onClick={() => navigate("/assess")}>New assessment</Button>}
      />

      <Card padded={false}>
        <div className="toolbar">
          <Icon as={ListFilter} className="toolbar-icon" />
          <select aria-label="Risk level" value={filters.risk_level} onChange={(e) => update({ risk_level: e.target.value })}>
            <option value="">All risk levels</option>
            {Object.entries(RISK_LABELS).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          </select>
          {filters.risk_level && <Button size="sm" variant="ghost" onClick={() => navigate("/assessments")}>Clear filter</Button>}
        </div>

        {error ? <ErrorState error={error} onRetry={reload} /> : !data ? <Spinner /> : data.items.length === 0 && data.total > 0 ? (
          <EmptyState title="This page is past the last result"
            action={<Button onClick={() => update({ offset: 0 })}>Go to the first page</Button>} />
        ) : data.items.length === 0 ? (
          <EmptyState icon={filters.risk_level ? ListFilter : ClipboardCheck} title={filters.risk_level ? "No assessments at this risk level" : "No assessments yet"}
            action={!filters.risk_level && <Button variant="primary" icon={ClipboardCheck} onClick={() => navigate("/assess")}>New assessment</Button>}>
            {!filters.risk_level && "Assess a student to start their history."}
          </EmptyState>
        ) : (
          <div className={`table-wrap ${loading ? "is-loading" : ""}`}>
            <table className="table">
              <thead>
                <tr>
                  <th>Assessed</th><th>Student ID</th><th>Risk level</th>
                  <th className="num">Estimate</th><th className="num">Percentile</th><th>Model</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((a) => (
                  <tr key={a.id} className="row-link" onClick={() => navigate(`/students/${a.student_id}`)}>
                    <td>{formatDateTime(a.assessment_date)}</td>
                    <td>
                      <a href={`#/students/${a.student_id}`} className="mono" onClick={(e) => e.stopPropagation()}>{a.student_code}</a>
                    </td>
                    <td><RiskBadge level={a.risk_level} /></td>
                    <td className="num">{formatProbability(a.risk_probability)}</td>
                    <td className="num">{formatPercentile(a.relative_risk_percentile)}</td>
                    <td className="mono muted">{a.model_version}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {data && <Pagination total={data.total} limit={LIMIT} offset={filters.offset} onChange={(offset) => update({ offset })} />}
      </Card>
    </div>
  );
}
