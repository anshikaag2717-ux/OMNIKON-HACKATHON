import { Alert, Card, ErrorState, KeyValue, PageHeader, RiskBadge, Spinner } from "../components/ui.jsx";
import { DECISION_SUPPORT_NOTE } from "../components/AssessmentResult.jsx";
import { useModelInfo } from "../lib/modelInfo.js";

export default function About() {
  const { data, error, reload } = useModelInfo();
  return (
    <div className="page">
      <PageHeader eyebrow="Administration" title="About the risk model"
        description="How risk indicators are produced, how risk levels are defined, and what they should not be used for." />

      <p className="page-note">{DECISION_SUPPORT_NOTE}</p>

      <Alert kind="warning" title="Sample workspace without sign-in">
        Student Root does not have user accounts or access control yet, so anyone who can open it can read and change
        every record. Use it only with fictional records on a local machine. Do not make it publicly accessible or
        enter real student information.
      </Alert>

      <Card title="Validation and limitations">
        <ul className="prose-list">
          <li>The model was trained on a public Kaggle benchmark dataset whose origin has not been verified. It has not been validated with any institution's students.</li>
          <li>It cannot reliably predict an individual student's outcome. Scores are not guaranteed dropout probabilities.</li>
          <li>Risk levels are set by advising capacity (roughly the top 10% and next 20% of scores), so they rank students for attention rather than state an expected outcome.</li>
          <li>Contributing factors are statistical associations in the training data, not causes.</li>
        </ul>
      </Card>

      {error ? <ErrorState error={error} onRetry={reload} /> : !data ? <Spinner /> : (
        <>
          <Card title="Model">
            <KeyValue items={[
              ["Version", data.model_version],
              ["Type", data.model_type],
              ["Description", data.description],
              ["Not used", data.ignored_fields.map((f) => `${f.name} (${f.reason})`).join("; ")],
            ]} />
          </Card>
          <Card title="Risk levels" subtitle={data.risk_bands.method}>
            <div className="table-wrap">
              <table className="table">
                <thead><tr><th>Shown as</th><th>Model label</th><th className="num">Score from</th><th>Suggested action</th></tr></thead>
                <tbody>
                  {data.risk_bands.bands.map((b) => (
                    <tr key={b.name}>
                      <td><RiskBadge level={b.name} /></td><td>{b.label}</td>
                      <td className="num">{(b.min_score * 100).toFixed(1)}%</td><td>{b.suggested_action}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="muted small">{data.risk_bands.percentile_definition}</p>
          </Card>
          {data.evaluation && (
            <Card title="Recorded evaluation" subtitle="Figures from the training report, on the benchmark dataset only.">
              {data.evaluation.dataset_note && <p>{data.evaluation.dataset_note}</p>}
              <KeyValue items={[
                ["Rows", data.evaluation.data?.rows?.toLocaleString()],
                ["Dropout rate in data", data.evaluation.data?.dropout_rate !== undefined ? `${(data.evaluation.data.dropout_rate * 100).toFixed(1)}%` : "—"],
                ["Test ROC-AUC", data.evaluation.test?.roc_auc?.toFixed(3) ?? "—"],
                ["Test Brier score", data.evaluation.test?.brier_score?.toFixed(3) ?? "—"],
                ["GPA-only baseline ROC-AUC", data.evaluation.test_baselines?.gpa_only_baseline?.roc_auc?.toFixed(3) ?? "—"],
              ]} />
              <p className="muted small">
                A one-feature GPA baseline performs almost as well as the full model on this dataset, which is one more
                reason to treat the score as a coarse triage signal.
              </p>
            </Card>
          )}
        </>
      )}
    </div>
  );
}
