// Small, shared presentational components. Styling lives in styles/app.css.
import { useEffect, useRef } from "react";
import { STATUS_LABELS } from "../api/endpoints.js";
import { isOverdue } from "../lib/format.js";

export function Button({ variant = "secondary", size, className = "", ...props }) {
  const classes = ["btn", `btn-${variant}`, size ? `btn-${size}` : "", className].filter(Boolean).join(" ");
  return <button type="button" className={classes} {...props} />;
}

export function Card({ title, subtitle, actions, children, className = "", padded = true }) {
  return (
    <section className={`card ${className}`}>
      {(title || actions) && (
        <header className="card-header">
          <div>
            {title && <h2 className="card-title">{title}</h2>}
            {subtitle && <p className="card-subtitle">{subtitle}</p>}
          </div>
          {actions && <div className="card-actions">{actions}</div>}
        </header>
      )}
      <div className={padded ? "card-body" : ""}>{children}</div>
    </section>
  );
}

export function PageHeader({ eyebrow, title, description, actions }) {
  return (
    <header className="page-header">
      <div>
        {eyebrow && <p className="eyebrow">{eyebrow}</p>}
        <h1>{title}</h1>
        {description && <p className="page-description">{description}</p>}
      </div>
      {actions && <div className="page-actions">{actions}</div>}
    </header>
  );
}

const RISK_ICONS = { High: "▲", Medium: "◆", Low: "●" };
const RISK_LABELS = { High: "High priority", Medium: "Elevated", Low: "Standard" };
const RISK_SHORT = { High: "High", Medium: "Elevated", Low: "Standard" };

/** A risk band always shows an icon and text: never colour alone. */
export function RiskBadge({ level, long = false }) {
  if (!level) return <span className="badge badge-muted">Not assessed</span>;
  return (
    <span className={`badge risk-${level.toLowerCase()}`}>
      <span aria-hidden="true" className="badge-icon">{RISK_ICONS[level]}</span>
      {long ? RISK_LABELS[level] : RISK_SHORT[level]}
    </span>
  );
}

export function StatusBadge({ intervention }) {
  const overdue = isOverdue(intervention);
  return (
    <span className="badge-group">
      <span className={`badge status-${intervention.status}`}>{STATUS_LABELS[intervention.status]}</span>
      {overdue && <span className="badge badge-danger">Overdue</span>}
    </span>
  );
}

export function PriorityBadge({ priority }) {
  return <span className={`badge priority-${priority.toLowerCase()}`}>{priority}</span>;
}

export function Spinner({ label = "Loading…" }) {
  return (
    <div className="state state-loading" role="status">
      <span className="spinner" aria-hidden="true" />
      <span>{label}</span>
    </div>
  );
}

export function ErrorState({ error, onRetry, compact = false }) {
  if (!error) return null;
  return (
    <div className={`state state-error ${compact ? "state-compact" : ""}`} role="alert">
      <strong>Something went wrong</strong>
      <p>{error.message}</p>
      {onRetry && <Button size="sm" onClick={onRetry}>Try again</Button>}
    </div>
  );
}

export function EmptyState({ title, children, action }) {
  return (
    <div className="state state-empty">
      <strong>{title}</strong>
      {children && <p>{children}</p>}
      {action}
    </div>
  );
}

export function Alert({ kind = "info", title, children, onClose }) {
  return (
    <div className={`alert alert-${kind}`} role={kind === "error" ? "alert" : "status"}>
      <div>
        {title && <strong>{title}</strong>}
        {children && <div>{children}</div>}
      </div>
      {onClose && (
        <button type="button" className="alert-close" onClick={onClose} aria-label="Dismiss">×</button>
      )}
    </div>
  );
}

export function Pagination({ total, limit, offset, onChange }) {
  if (!total) return null;
  const page = Math.floor(offset / limit) + 1;
  const pages = Math.max(1, Math.ceil(total / limit));
  const from = offset + 1;
  const to = Math.min(offset + limit, total);
  return (
    <div className="pagination">
      <span className="muted">{from}–{to} of {total}</span>
      <div className="pagination-buttons">
        <Button size="sm" disabled={page <= 1} onClick={() => onChange(offset - limit)}>Previous</Button>
        <span className="muted">Page {page} of {pages}</span>
        <Button size="sm" disabled={page >= pages} onClick={() => onChange(offset + limit)}>Next</Button>
      </div>
    </div>
  );
}

export function Field({ label, name, error, hint, required, children }) {
  return (
    <div className={`field ${error ? "field-invalid" : ""}`}>
      <label htmlFor={name}>
        {label}
        {required && <span className="required" aria-hidden="true"> *</span>}
      </label>
      {children}
      {hint && !error && <p className="field-hint">{hint}</p>}
      {error && <p className="field-error" id={`${name}-error`}>{error}</p>}
    </div>
  );
}

export function Modal({ title, onClose, children, footer, wide = false }) {
  const ref = useRef(null);
  useEffect(() => {
    const dialog = ref.current;
    if (dialog && !dialog.open) dialog.showModal();
    const onCancel = (e) => {
      e.preventDefault();
      onClose();
    };
    dialog?.addEventListener("cancel", onCancel);
    return () => dialog?.removeEventListener("cancel", onCancel);
  }, [onClose]);
  return (
    <dialog ref={ref} className={`modal ${wide ? "modal-wide" : ""}`} aria-labelledby="modal-title">
      <header className="modal-header">
        <h2 id="modal-title">{title}</h2>
        <button type="button" className="modal-close" onClick={onClose} aria-label="Close">×</button>
      </header>
      <div className="modal-body">{children}</div>
      {footer && <footer className="modal-footer">{footer}</footer>}
    </dialog>
  );
}

export function KeyValue({ items }) {
  return (
    <dl className="kv">
      {items.map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Link({ to, children, className = "" }) {
  return <a href={`#${to}`} className={className}>{children}</a>;
}
