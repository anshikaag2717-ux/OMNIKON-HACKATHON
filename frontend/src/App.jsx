import { useEffect, useState } from "react";
import { api } from "./api/endpoints.js";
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
  { to: "/", label: "Dashboard", icon: "▦", match: (p) => p === "/" },
  { to: "/students", label: "Students", icon: "◉", match: (p) => p.startsWith("/students") },
  { to: "/assessments", label: "Assessments", icon: "◎", match: (p) => p.startsWith("/assess") },
  { to: "/interventions", label: "Interventions", icon: "✓", match: (p) => p.startsWith("/interventions") },
  { to: "/advisors", label: "Advisors", icon: "◇", match: (p) => p.startsWith("/advisors") },
];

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

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [path]);

  return (
    <div className="shell">
      <a href="#main" className="skip-link">Skip to content</a>
      <aside className={`sidebar ${menuOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">SR</span>
          <div>
            <strong>Student Root</strong>
            <span>Student Success Platform</span>
          </div>
        </div>
        <nav aria-label="Main">
          {NAV.map((item) => (
            <a key={item.to} href={`#${item.to}`} className={`nav-item ${item.match(path) ? "active" : ""}`}
              aria-current={item.match(path) ? "page" : undefined} onClick={() => setMenuOpen(false)}>
              <span aria-hidden="true" className="nav-icon">{item.icon}</span>
              {item.label}
            </a>
          ))}
        </nav>
        <div className="sidebar-footer">
          <a href="#/about" className={`nav-item nav-item-quiet ${path.startsWith("/about") ? "active" : ""}`}
            aria-current={path.startsWith("/about") ? "page" : undefined} onClick={() => setMenuOpen(false)}>
            <span aria-hidden="true" className="nav-icon">ⓘ</span>
            About the risk model
          </a>
          <div className={`health health-${health.state}`} role="status">
            <span className="health-dot" aria-hidden="true" />
            {health.state === "checking" && "Connecting…"}
            {health.state === "ok" && "Connected"}
            {health.state === "degraded" && "Connected · assessments unavailable"}
            {health.state === "down" && "Offline"}
          </div>
          <button type="button" className="theme-toggle" onClick={toggleTheme}>
            {theme === "dark" ? "☀ Light theme" : "☾ Dark theme"}
          </button>
        </div>
      </aside>

      <div className="main">
        <header className="topbar">
          <button type="button" className="menu-button" aria-label="Menu" aria-expanded={menuOpen} onClick={() => setMenuOpen(!menuOpen)}>☰</button>
          <span className="topbar-title">Student Root</span>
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
