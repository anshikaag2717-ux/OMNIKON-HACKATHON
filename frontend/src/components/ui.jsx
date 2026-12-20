// Small, shared presentational components. Styling lives in styles/app.css.
import { useEffect, useRef } from "react";
import { STATUS_LABELS } from "../api/endpoints.js";
import { isOverdue } from "../lib/format.js";
import { RISK_LABELS } from "../lib/labels.js";
import { Icon } from "./Icon.jsx";
import { ArrowLeft, ChevronLeft, ChevronRight, Circle, CircleAlert, CircleCheck, CircleDashed, Clock, ICON, Info, Search, TriangleAlert, X } from "../lib/icons.js";

/**
 * Variants: primary, secondary (default), ghost (tertiary), danger, danger-ghost.
 * `icon` is a Lucide component shown before the label.
 */
export function Button({ variant = "secondary", size, icon, className = "", children, ...props }) {
  const classes = ["btn", `btn-${variant}`, size ? `btn-${size}` : "", className].filter(Boolean).join(" ");
  return (
    <button type="button" className={classes} {...props}>
      {icon && <Icon as={icon} size={size === "sm" ? ICON.inline : ICON.control} />}
      {children}
    </button>
  );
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

const RISK_ICONS = { High: TriangleAlert, Medium: CircleAlert, Low: Circle };

/** A risk level always shows an icon and text: never colour alone. */
export function RiskBadge({ level }) {
  if (!level) {
    return (
      <span className="badge badge-none">
        <Icon as={CircleDashed} size={13} />Not assessed
      </span>
    );
  }
  return (
    <span className={`badge risk-${level.toLowerCase()}`}>
      <Icon as={RISK_ICONS[level]} size={13} />
      {RISK_LABELS[level]}
    </span>
  );
}

const STATUS_ICONS = { planned: CircleDashed, in_progress: Clock, completed: CircleCheck, cancelled: X };

export function StatusBadge({ intervention }) {
  const overdue = isOverdue(intervention);
  return (
    <span className="badge-group">
      <span className={`badge status-${intervention.status}`}>
        <Icon as={STATUS_ICONS[intervention.status]} size={13} />
        {STATUS_LABELS[intervention.status]}
      </span>
      {overdue && <span className="badge badge-overdue"><Icon as={TriangleAlert} size={13} />Overdue</span>}
    </span>
  );
}

export function PriorityBadge({ priority }) {
  return (
    <span className={`priority priority-${priority.toLowerCase()}`}>
      <span className="priority-bars" aria-hidden="true"><i /><i /><i /></span>
      {priority}
    </span>
  );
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
      <span className="state-icon state-icon-error"><Icon as={CircleAlert} size={20} /></span>
      <strong>Something went wrong</strong>
      <p>{error.message}</p>
      {onRetry && <Button size="sm" onClick={onRetry}>Try again</Button>}
    </div>
  );
}

export function EmptyState({ title, children, action, icon = Info }) {
  return (
    <div className="state state-empty">
      <span className="state-icon"><Icon as={icon} size={20} /></span>
      <strong>{title}</strong>
      {children && <p>{children}</p>}
      {action}
    </div>
  );
}

const ALERT_ICONS = { info: Info, warning: TriangleAlert, error: CircleAlert, success: CircleCheck };

export function Alert({ kind = "info", title, children, onClose }) {
  return (
    <div className={`alert alert-${kind}`} role={kind === "error" ? "alert" : "status"}>
      <Icon as={ALERT_ICONS[kind] || Info} className="alert-icon" />
      <div className="alert-content">
        {title && <strong>{title}</strong>}
        {children && <div>{children}</div>}
      </div>
      {onClose && (
        <button type="button" className="icon-button alert-close" onClick={onClose} aria-label="Dismiss">
          <Icon as={X} size={ICON.inline} />
        </button>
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
        <Button size="sm" icon={ChevronLeft} disabled={page <= 1} onClick={() => onChange(offset - limit)}>Previous</Button>
        <span className="muted">Page {page} of {pages}</span>
        <Button size="sm" disabled={page >= pages} onClick={() => onChange(offset + limit)}>
          Next<Icon as={ChevronRight} size={ICON.inline} />
        </Button>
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
      {error && <p className="field-error" id={`${name}-error`}><Icon as={CircleAlert} size={14} />{error}</p>}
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
        <button type="button" className="icon-button" onClick={onClose} aria-label="Close">
          <Icon as={X} />
        </button>
      </header>
      <div className="modal-body">{children}</div>
      {footer && <footer className="modal-footer">{footer}</footer>}
    </dialog>
  );
}

export function KeyValue({ items, list = false }) {
  return (
    <dl className={`kv ${list ? "kv-list" : ""}`}>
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

export function BackLink({ to, children }) {
  return (
    <a href={`#${to}`} className="back-link">
      <Icon as={ArrowLeft} size={16} />{children}
    </a>
  );
}

/** A search input with a leading search icon. */
export function SearchInput({ className = "", ...props }) {
  return (
    <span className={`search-input ${className}`}>
      <Icon as={Search} size={ICON.control} className="search-input-icon" />
      <input type="search" {...props} />
    </span>
  );
}
