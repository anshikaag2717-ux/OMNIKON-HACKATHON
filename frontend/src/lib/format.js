const dateFmt = new Intl.DateTimeFormat(undefined, { year: "numeric", month: "short", day: "numeric" });
const dateTimeFmt = new Intl.DateTimeFormat(undefined, {
  year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
});

export function formatDate(value) {
  if (!value) return "—";
  // A plain YYYY-MM-DD is a calendar date: show it without a timezone shift.
  const d = /^\d{4}-\d{2}-\d{2}$/.test(value) ? new Date(`${value}T00:00:00`) : new Date(value);
  return Number.isNaN(d.getTime()) ? value : dateFmt.format(d);
}

export function formatDateTime(value) {
  if (!value) return "—";
  const d = new Date(value);
  return Number.isNaN(d.getTime()) ? value : dateTimeFmt.format(d);
}

export function formatProbability(p) {
  return p === null || p === undefined ? "—" : `${(p * 100).toFixed(1)}%`;
}

export function formatPercentile(p) {
  return p === null || p === undefined ? "—" : `${Math.round(p)}th`;
}

export function todayISO() {
  const d = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

export function isOverdue(intervention) {
  return (
    ["planned", "in_progress"].includes(intervention.status) &&
    intervention.due_date &&
    intervention.due_date < todayISO()
  );
}

export function humanize(text) {
  return String(text || "").replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
}
