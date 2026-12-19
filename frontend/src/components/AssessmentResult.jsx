import { RiskMeter } from "./charts.jsx";
import { Alert, Button, KeyValue, RiskBadge } from "./ui.jsx";
import { formatDateTime, formatPercentile, formatProbability } from "../lib/format.js";

export const DECISION_SUPPORT_NOTE =
  "This is a decision-support signal from a model trained on a public benchmark dataset of unverified " +
  "provenance. It is not validated for real institutions, does not predict what an individual student " +
  "will do, and is not a dropout probability you can rely on. The advisor decides what, if anything, to do.";

/**
 * Display one assessment. Accepts either a creation response (risk_factors /
 * risk_reducing_factors) or a stored record (contributing_factors with effect).
 */
export function AssessmentResult({ assessment, bands, onCreateIntervention }) {
  const increasing = assessment.risk_factors
    ?? assessment.contributing_factors.filter((f) => f.effect === "increases risk");
  const reducing = assessment.risk_reducing_factors
    ?? assessment.contributing_factors.filter((f) => f.effect === "reduces risk");
  const band = bands?.find((b) => b.name === assessment.risk_level);

  return (
    <div className="assessment">
      <div className="assessment-head">
        <div>
          <RiskBadge level={assessment.risk_level} long />
          <p className="assessment-action">{assessment.suggested_action || band?.suggested_action}</p>
        </div>
        <KeyValue items={[
          ["Model estimate", formatProbability(assessment.risk_probability)],
          ["Relative percentile", formatPercentile(assessment.relative_risk_percentile)],
          ["Model version", assessment.model_version],
          ["Assessed", formatDateTime(assessment.assessment_date)],
        ]} />
      </div>
      <RiskMeter probability={assessment.risk_probability} level={assessment.risk_level} cutoffs={(bands || []).filter((b) => b.min_score > 0)} />
      <p className="muted small">
        The estimate is the model's score on its training data; the percentile ranks it against reference
        students (it is not a probability). The band reflects advisor capacity (top 10% High, next 20% Elevated),
        not a predicted outcome.
      </p>

      {assessment.input_warnings?.length > 0 && (
        <Alert kind="warning" title="Input warnings">
          <ul>{assessment.input_warnings.map((w) => <li key={w}>{w}</li>)}</ul>
        </Alert>
      )}
      {assessment.imputed_inputs?.length > 0 && (
        <p className="muted small">Filled in with typical training values: {assessment.imputed_inputs.join(", ")}.</p>
      )}

      <div className="grid-2 tight">
        <FactorList title="Factors associated with higher risk" factors={increasing} kind="up" />
        <FactorList title="Factors associated with lower risk" factors={reducing} kind="down" />
      </div>
      <p className="muted small">Factors are statistical associations in the training data, not causes.</p>

      {assessment.recommendations?.length > 0 && (
        <div className="recommendations">
          <h3>Possible support</h3>
          <ul>
            {assessment.recommendations.map((r) => (
              <li key={`${r.type}-${r.factor}`}>
                <div>
                  <strong>{r.title}</strong>
                  <p>{r.description}</p>
                </div>
                {onCreateIntervention && (
                  <Button size="sm" onClick={() => onCreateIntervention(r)}>Plan intervention</Button>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}
      <Alert kind="info" title="Decision support only">{DECISION_SUPPORT_NOTE}</Alert>
    </div>
  );
}

function FactorList({ title, factors, kind }) {
  return (
    <div className="factors">
      <h3>{title}</h3>
      {factors.length === 0 ? <p className="muted">None listed.</p> : (
        <ul>
          {factors.map((f) => (
            <li key={f.feature + f.direction}>
              <span className={`factor-icon factor-${kind}`} aria-hidden="true">{kind === "up" ? "↑" : "↓"}</span>
              <div>
                <strong>{f.factor}</strong> <span className="badge badge-muted">{f.importance}</span>
                <p>{f.detail || f.direction}</p>
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
