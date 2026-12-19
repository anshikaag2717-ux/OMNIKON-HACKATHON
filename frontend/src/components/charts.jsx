// Minimal, dependency-free charts for small categorical counts.
// Every bar is labelled with its category and value (no colour-only
// encoding), hover shows a tooltip via <title>, and each chart offers the
// same numbers as a table for screen readers.

/** One horizontal stacked bar (share of a whole) plus a labelled legend. */
export function ShareBar({ segments, total, label }) {
  const visible = segments.filter((s) => s.value > 0);
  return (
    <figure className="sharebar" aria-label={label}>
      <div className="sharebar-track" role="img" aria-label={segments.map((s) => `${s.label}: ${s.value}`).join(", ")}>
        {total === 0 && <div className="sharebar-empty" />}
        {visible.map((s) => (
          <div
            key={s.key}
            className={`sharebar-seg ${s.className}`}
            style={{ flexGrow: s.value }}
            title={`${s.label}: ${s.value} (${Math.round((s.value / total) * 100)}%)`}
          />
        ))}
      </div>
      <ul className="legend">
        {segments.map((s) => (
          <li key={s.key}>
            <span className={`legend-swatch ${s.className}`} aria-hidden="true" />
            <span className="legend-label">{s.label}</span>
            <span className="legend-value">{s.value}</span>
            <span className="legend-share muted">{total ? `${Math.round((s.value / total) * 100)}%` : "–"}</span>
          </li>
        ))}
      </ul>
    </figure>
  );
}

/** Horizontal bar list: one series, values labelled at the bar end. */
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
      <div aria-hidden="true">
        {rows.map((r) => {
          const content = (
            <>
              <span className="barlist-label">{r.label}</span>
              <span className="barlist-track">
                <span
                  className={`barlist-bar ${r.className || ""}`}
                  style={{ width: r.value ? `max(4px, ${(r.value / max) * 100}%)` : 0 }}
                />
              </span>
              <span className="barlist-value">{r.value}</span>
            </>
          );
          return onSelect ? (
            <button type="button" key={r.key} className="barlist-row barlist-row-button" title={`${r.label}: ${r.value}`}
              onClick={() => onSelect(r.key)} tabIndex={-1}>
              {content}
            </button>
          ) : (
            <div key={r.key} className="barlist-row" title={`${r.label}: ${r.value}`}>{content}</div>
          );
        })}
      </div>
    </figure>
  );
}

/** Probability meter 0-100% with the band cut-offs marked. */
export function RiskMeter({ probability, level, cutoffs = [] }) {
  const pct = Math.min(100, Math.max(0, probability * 100));
  return (
    <div className="meter" title={`Estimated probability ${pct.toFixed(1)}%`}>
      <div className="meter-track">
        <div className={`meter-fill risk-fill-${(level || "low").toLowerCase()}`} style={{ width: `${pct}%` }} />
        {cutoffs.map((c) => (
          <span key={c.name} className="meter-cut" style={{ left: `${c.min_score * 100}%` }} title={`${c.name} from ${(c.min_score * 100).toFixed(1)}%`} />
        ))}
      </div>
      <div className="meter-scale muted"><span>0%</span><span>50%</span><span>100%</span></div>
    </div>
  );
}
