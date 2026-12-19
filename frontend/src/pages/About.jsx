import { Alert, Card, ErrorState, KeyValue, PageHeader, Spinner } from "../components/ui.jsx";
import { DECISION_SUPPORT_NOTE } from "../components/AssessmentResult.jsx";
import { useModelInfo } from "../lib/modelInfo.js";

export default function About() {
  const { data, error, reload } = useModelInfo();
  return (
    <div className="page">
      <PageHeader eyebrow="Transparency" title="Model and limitations"
        description="What the risk model is, how its bands are defined, and what it must not be used for." />

      <Alert kind="warning" title="Demo prototype: not for real student data">
        There is no authentication. Anyone who can reach the API can read and change every record. Use synthetic
        data only and never expose this application publicly with real student information.
      </Alert>

      <Card title="Limitations">
        <ul className="prose-list">
          <li>The model was trained on a public Kaggle benchmark dataset whose provenance is unverified. It has not been validated on any real institution's students.</li>
          <li>It cannot reliably predict an individual student's outcome. Scores are not guaranteed dropout probabilities.</li>
          <li>Risk bands are set by advisor capacity (roughly the top 10% and next 20% of scores), so they rank students for attention rather than state an expected outcome.</li>
          <li>Contributing factors are statistical associations in the training data, not causes.</li>
          <li>{DECISION_SUPPORT_NOTE}</li>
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
          <Card title="Risk bands" subtitle={data.risk_bands.method}>
            <div className="table-wrap">
              <table className="table">
                <thead><tr><th>Band</th><th>Label</th><th className="num">Score from</th><th>Suggested action</th></tr></thead>
                <tbody>
                  {data.risk_bands.bands.map((b) => (
                    <tr key={b.name}>
                      <td>{b.name}</td><td>{b.label}</td>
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
