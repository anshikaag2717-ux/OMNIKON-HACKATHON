// Minimal, dependency-free charts for small categorical counts.
// Every bar is labelled with its category and value (never colour alone).
// Hover or keyboard focus shows a readout inside the card (no native title
// tooltips), and the numbers are always visible in the legend.
import { useState } from "react";
import { RISK_LABELS } from "../lib/labels.js";

const share = (value, total) => (total ? Math.round((value / total) * 100) : 0);

/** One horizontal stacked bar (share of a whole) plus a labelled legend. */
export function ShareBar({ segments, total, label }) {
  const [active, setActive] = useState(null);
  const visible = segments.filter((s) => s.value > 0);
  const current = segments.find((s) => s.key === active);
  return (
    <figure className="sharebar" aria-label={label} data-active={active || undefined}>
      <div className="sharebar-track" role="img" aria-label={segments.map((s) => `${s.label}: ${s.value}`).join(", ")}
        onMouseLeave={() => setActive(null)}>
        {total === 0 && <div className="sharebar-empty" />}
        {visible.map((s) => (
          <div key={s.key} className={`sharebar-seg ${s.className} ${active === s.key ? "is-active" : ""}`}
            style={{ flexGrow: s.value }} onMouseEnter={() => setActive(s.key)} />
        ))}
      </div>
      <p className="chart-tooltip" aria-live="polite">
        {current
          ? <><strong>{current.label}</strong> · {current.value} of {total} students ({share(current.value, total)}%)</>
          : `${total} students in total`}
      </p>
      <ul className="legend">
        {segments.map((s) => (
          <li key={s.key} className={active === s.key ? "is-active" : ""} tabIndex={0}
            onMouseEnter={() => setActive(s.key)} onMouseLeave={() => setActive(null)}
            onFocus={() => setActive(s.key)} onBlur={() => setActive(null)}>
            <span className={`legend-swatch ${s.className}`} aria-hidden="true" />
            <span className="legend-label">{s.label}</span>
            <span className="legend-value">{s.value}</span>
            <span className="legend-share muted">{total ? `${share(s.value, total)}%` : "–"}</span>
          </li>
        ))}
      </ul>
    </figure>
  );
}

/** Horizontal bar list: one bar per category, values labelled at the bar end. */
export function BarList({ rows, label, onSelect }) {
  const max = Math.max(1, ...rows.map((r) => r.value));
  return (
    <figure className="barlist" aria-label={label}>
      <table className="sr-only">
        <caption>{label}</caption>
        <tbody>
          {rows.map((r) => (
            <tr key={r.key}><th scope="row">{r.label}</th><td>{r.value}</td></tr>
          ))}
        </tbody>
      </table>
      <div aria-hidden={onSelect ? undefined : true}>
        {rows.map((r) => {
          const content = (
            <>
              <span className="barlist-label">{r.label}</span>
              <span className="barlist-track">
                <span className={`barlist-bar ${r.className || ""}`}
                  style={{ width: r.value ? `max(6px, ${(r.value / max) * 100}%)` : 0 }} />
              </span>
              <span className="barlist-value">{r.value}</span>
            </>
          );
          return onSelect ? (
            <button type="button" key={r.key} className="barlist-row barlist-row-button"
              aria-label={`${r.label}: ${r.value}. Show these interventions`} onClick={() => onSelect(r.key)}>
              {content}
            </button>
          ) : (
            <div key={r.key} className="barlist-row">{content}</div>
          );
        })}
      </div>
    </figure>
  );
}

const pct = (p) => `${(p * 100).toFixed(1)}%`;

/** Score meter 0-100% with the risk-level cut-offs marked and labelled. */
export function RiskMeter({ probability, level, cutoffs = [] }) {
  const value = Math.min(1, Math.max(0, probability));
  const cuts = [...cutoffs].sort((a, b) => a.min_score - b.min_score);
  return (
    <div className="meter" role="img"
      aria-label={`Model estimate ${pct(value)}. ${cuts.map((c) => `${RISK_LABELS[c.name] || c.name} from ${pct(c.min_score)}`).join(", ")}.`}>
      <div className="meter-track">
        <div className={`meter-fill risk-fill-${(level || "low").toLowerCase()}`} style={{ width: `${value * 100}%` }} />
        {cuts.map((c) => <span key={c.name} className="meter-cut" style={{ left: `${c.min_score * 100}%` }} />)}
      </div>
      <div className="meter-scale" aria-hidden="true">
        <span style={{ left: 0 }}>0%</span>
        {cuts.map((c) => <span key={c.name} style={{ left: `${c.min_score * 100}%` }}>{pct(c.min_score)}</span>)}
        <span style={{ left: "100%" }}>100%</span>
      </div>
    </div>
  );
}
