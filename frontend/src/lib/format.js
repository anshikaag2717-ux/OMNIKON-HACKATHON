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

const ordinal = new Intl.PluralRules("en", { type: "ordinal" });
const SUFFIX = { one: "st", two: "nd", few: "rd", other: "th" };

/** 1 -> "1st", 22 -> "22nd", 63 -> "63rd", 11 -> "11th". */
export function formatPercentile(p) {
  if (p === null || p === undefined) return "—";
  const n = Math.round(p);
  return `${n}${SUFFIX[ordinal.select(n)]}`;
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

// The risk model knows five broad departments (CS, Engineering, Business,
// Science, Arts). Suggest the closest one for a programme name; the advisor
// can change it before running the assessment.
const DEPARTMENT_HINTS = [
  [/computer|information tech|software|data science|\bit\b|\bcse\b/i, "CS"],
  [/engineering|electronics|electrical|mechanical|civil|\bece\b|\bme\b/i, "Engineering"],
  [/business|management|commerce|finance|\bbba\b|\bmba\b/i, "Business"],
  [/science|physics|chemistry|biology|mathematics|biotech/i, "Science"],
  [/arts|humanities|design|literature|history|languages/i, "Arts"],
];

export function modelDepartmentFor(department, categories) {
  if (!department) return null;
  const exact = categories.find((c) => c.toLowerCase() === department.trim().toLowerCase());
  if (exact) return exact;
  const hint = DEPARTMENT_HINTS.find(([pattern, category]) => pattern.test(department) && categories.includes(category));
  return hint ? hint[1] : null;
}
