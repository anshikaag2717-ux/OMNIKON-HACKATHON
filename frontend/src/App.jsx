import { useEffect, useState } from "react";
import { api } from "./api/endpoints.js";
import { Icon } from "./components/Icon.jsx";
import { ClipboardCheck, Handshake, ICON, Info, LayoutDashboard, Menu, Moon, Sun, UserRoundCheck, Users } from "./lib/icons.js";
import { Alert } from "./components/ui.jsx";
import { matchPath, useRoute, useTheme } from "./lib/hooks.js";
import About from "./pages/About.jsx";
import Advisors from "./pages/Advisors.jsx";
import Assess from "./pages/Assess.jsx";
import Assessments from "./pages/Assessments.jsx";
import Dashboard from "./pages/Dashboard.jsx";
import Interventions from "./pages/Interventions.jsx";
import StudentDetail from "./pages/StudentDetail.jsx";
import Students from "./pages/Students.jsx";

const NAV = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, match: (p) => p === "/" },
  { to: "/students", label: "Students", icon: Users, match: (p) => p.startsWith("/students") },
  { to: "/assessments", label: "Assessments", icon: ClipboardCheck, match: (p) => p.startsWith("/assess") },
  { to: "/interventions", label: "Interventions", icon: Handshake, match: (p) => p.startsWith("/interventions") },
  { to: "/advisors", label: "Advisors", icon: UserRoundCheck, match: (p) => p.startsWith("/advisors") },
];

/** Section and sub-page names shown in the top bar. */
function pageContext(path) {
  if (path.startsWith("/about")) return ["Administration", "About the risk model"];
  if (path === "/assess") return ["Assessments", "New assessment"];
  if (/^\/students\/.+/.test(path)) return ["Students", "Student record"];
  const item = NAV.find((n) => n.match(path));
  return item ? [item.label, null] : ["Student Root", null];
}

function Page({ path, query }) {
  const student = matchPath("/students/:id", path);
  if (student) return <StudentDetail key={student.id} id={student.id} />;
  switch (path) {
    case "/": return <Dashboard />;
    case "/students": return <Students query={query} />;
    case "/assessments": return <Assessments query={query} />;
    case "/assess": return <Assess query={query} />;
    case "/advisors": return <Advisors />;
    case "/interventions": return <Interventions query={query} />;
    case "/about": return <About />;
    default:
      return (
        <div className="page">
          <h1>Page not found</h1>
          <p><a href="#/">Back to the dashboard</a></p>
        </div>
      );
  }
}

/** Shows whether the API and model are reachable; re-checked every 30 seconds. */
function useHealth() {
  const [health, setHealth] = useState({ state: "checking" });
  useEffect(() => {
    const check = () => api.health().then(
      (h) => setHealth({ state: h.model_loaded ? "ok" : "degraded", version: h.model_version }),
      (err) => setHealth({ state: err.status === 503 ? "degraded" : "down", message: err.message }),
    );
    check();
    const timer = setInterval(check, 30000);   // the backend may be started or stopped later
    return () => clearInterval(timer);
  }, []);
  return health;
}

export default function App() {
  const { path, query } = useRoute();
  const [theme, toggleTheme] = useTheme();
  // The mobile menu is open only on the path where it was opened, so any navigation closes it.
  const [menuPath, setMenuPath] = useState(null);
  const menuOpen = menuPath === path;
  const setMenuOpen = (open) => setMenuPath(open ? path : null);
  const health = useHealth();
  const [section, sub] = pageContext(path);
  const sectionLink = NAV.find((n) => n.label === section)?.to;

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [path]);

  return (
    <div className="shell">
      <a href="#main" className="skip-link">Skip to content</a>
      <aside className={`sidebar ${menuOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9"
              strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 21v-8" />
              <path d="M12 13c0-4 3-7 7-7 0 4-3 7-7 7Z" />
              <path d="M12 15c0-3.3-2.5-6-6-6 0 3.3 2.5 6 6 6Z" />
            </svg>
          </span>
          <div>
            <strong>Student Root</strong>
            <span>Student Success Platform</span>
          </div>
        </div>
        <nav aria-label="Main">
          <p className="nav-label">Workspace</p>
          {NAV.map((item) => (
            <a key={item.to} href={`#${item.to}`} className={`nav-item ${item.match(path) ? "active" : ""}`}
              aria-current={item.match(path) ? "page" : undefined} onClick={() => setMenuOpen(false)}>
              <Icon as={item.icon} size={ICON.nav} />
              {item.label}
            </a>
          ))}
        </nav>
        <div className="sidebar-footer">
          <a href="#/about" className={`nav-item nav-item-quiet ${path.startsWith("/about") ? "active" : ""}`}
            aria-current={path.startsWith("/about") ? "page" : undefined} onClick={() => setMenuOpen(false)}>
            <Icon as={Info} size={ICON.nav} />
            About the risk model
          </a>
          <div className={`health health-${health.state}`} role="status">
            <span className="health-dot" aria-hidden="true" />
            {health.state === "checking" && "Connecting…"}
            {health.state === "ok" && "Connected"}
            {health.state === "degraded" && "Connected · assessments unavailable"}
            {health.state === "down" && "Offline"}
          </div>
          <div className="theme-switch" role="group" aria-label="Theme">
            <button type="button" aria-pressed={theme === "light"} onClick={() => theme !== "light" && toggleTheme()}>
              <Icon as={Sun} size={ICON.inline} />Light
            </button>
            <button type="button" aria-pressed={theme === "dark"} onClick={() => theme !== "dark" && toggleTheme()}>
              <Icon as={Moon} size={ICON.inline} />Dark
            </button>
          </div>
        </div>
      </aside>

      <div className="main">
        <header className="topbar">
          <button type="button" className="icon-button menu-button" aria-label="Open navigation" aria-expanded={menuOpen}
            onClick={() => setMenuOpen(!menuOpen)}>
            <Icon as={Menu} />
          </button>
          <div className="topbar-context">
            {sub ? <>
              {sectionLink
                ? <a className="topbar-section" href={`#${sectionLink}`}>{section}</a>
                : <span className="topbar-section">{section}</span>}
              <span className="topbar-sep" aria-hidden="true">/</span>
              <strong>{sub}</strong>
            </> : <strong>{section}</strong>}
          </div>
          <span className="workspace-pill" title="Every student and advisor in this workspace is fictional.">
            Sample workspace<span className="workspace-pill-detail"> · fictional records</span>
          </span>
        </header>
        {health.state === "down" && (
          <div className="page-banner">
            <Alert kind="error" title="Connection problem">{health.message}</Alert>
          </div>
        )}
        <main id="main" tabIndex={-1}>
          <Page path={path} query={query} />
        </main>
        <footer className="footer">
          Student Root · Student Success Platform. The risk model has not been validated with institutional data;{" "}
          <a href="#/about">see how it works</a>.
        </footer>
      </div>
      {menuOpen && <div className="scrim" onClick={() => setMenuOpen(false)} aria-hidden="true" />}
    </div>
  );
}
