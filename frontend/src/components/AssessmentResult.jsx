import { RiskMeter } from "./charts.jsx";
import { Icon } from "./Icon.jsx";
import { Alert, Button, KeyValue, Link, RiskBadge } from "./ui.jsx";
import { Handshake, Info, TrendingDown, TrendingUp } from "../lib/icons.js";
import { RISK_LABELS } from "../lib/labels.js";
import { formatDateTime, formatPercentile, formatProbability } from "../lib/format.js";

export const DECISION_SUPPORT_NOTE =
  "Assessment results help advisors identify students who may benefit from additional support. " +
  "Review each student's circumstances before deciding on any intervention.";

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
          <RiskBadge level={assessment.risk_level} />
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
        The percentile compares this result with the model's reference students. Bands reflect advising capacity:
        roughly the top 10% of scores are marked “{RISK_LABELS.High}” and the next 20% “{RISK_LABELS.Medium}”.{" "}
        <Link to="/about">About the risk model</Link>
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
      <p className="muted small">Factors show patterns in the model's training data, not causes.</p>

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
                  <Button size="sm" icon={Handshake} onClick={() => onCreateIntervention(r)}>Plan intervention</Button>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}
      <p className="page-note"><Icon as={Info} size={17} />{DECISION_SUPPORT_NOTE}</p>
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
              <span className={`factor-icon factor-${kind}`}><Icon as={kind === "up" ? TrendingUp : TrendingDown} size={15} /></span>
              <div>
                <strong>{f.factor}</strong><span className="strength">{f.importance} influence</span>
                <p>{f.detail || f.direction}</p>
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
