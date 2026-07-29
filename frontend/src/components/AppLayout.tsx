import { OrganizationSwitcher, UserButton } from "@clerk/react";
import { useEffect, useState } from "react";
import { NavLink, Outlet } from "react-router-dom";

const SIDEBAR_COLLAPSED_KEY = "credbl_sidebar_collapsed";

function useMatchMedia(query: string): boolean {
  const [matches, setMatches] = useState(() =>
    typeof window !== "undefined" ? window.matchMedia(query).matches : false,
  );
  useEffect(() => {
    const mq = window.matchMedia(query);
    const onChange = () => setMatches(mq.matches);
    mq.addEventListener("change", onChange);
    setMatches(mq.matches);
    return () => mq.removeEventListener("change", onChange);
  }, [query]);
  return matches;
}

/** Upload — arrow into tray (inline SVG for collapsed rail). */
function NavIconUpload() {
  return (
    <svg
      className="app-nav-icon-svg"
      width="22"
      height="22"
      viewBox="0 0 24 24"
      aria-hidden
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
      <polyline points="17 8 12 3 7 8" />
      <line x1="12" y1="3" x2="12" y2="15" />
    </svg>
  );
}

/** Ask — chat bubble. */
function NavIconAsk() {
  return (
    <svg
      className="app-nav-icon-svg"
      width="22"
      height="22"
      viewBox="0 0 24 24"
      aria-hidden
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z" />
    </svg>
  );
}

/** Extract — grid/table. */
function NavIconExtract() {
  return (
    <svg
      className="app-nav-icon-svg"
      width="22"
      height="22"
      viewBox="0 0 24 24"
      aria-hidden
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <rect x="3" y="3" width="18" height="18" rx="1" />
      <line x1="3" y1="9" x2="21" y2="9" />
      <line x1="3" y1="15" x2="21" y2="15" />
      <line x1="9" y1="3" x2="9" y2="21" />
      <line x1="15" y1="3" x2="15" y2="21" />
    </svg>
  );
}

/** Documents — stacked pages. */
function NavIconDocuments() {
  return (
    <svg
      className="app-nav-icon-svg"
      width="22"
      height="22"
      viewBox="0 0 24 24"
      aria-hidden
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
      <polyline points="14 2 14 8 20 8" />
      <line x1="16" y1="13" x2="8" y2="13" />
      <line x1="16" y1="17" x2="8" y2="17" />
    </svg>
  );
}

export default function AppLayout() {
  const narrow = useMatchMedia("(max-width: 720px)");
  const [collapsed, setCollapsed] = useState(() => {
    try {
      return localStorage.getItem(SIDEBAR_COLLAPSED_KEY) === "1";
    } catch {
      return false;
    }
  });

  useEffect(() => {
    try {
      localStorage.setItem(SIDEBAR_COLLAPSED_KEY, collapsed ? "1" : "0");
    } catch {
      /* ignore */
    }
  }, [collapsed]);

  const effectiveCollapsed = collapsed && !narrow;

  return (
    <div className="app-shell">
      <aside
        className={`app-sidebar${effectiveCollapsed ? " app-sidebar-collapsed" : ""}`}
        aria-label="Primary"
      >
        <div
          className={`app-sidebar-top${!narrow ? " app-sidebar-top--with-toggle" : ""}`}
        >
          {!narrow ? (
            <button
              type="button"
              className="app-sidebar-toggle"
              onClick={() => setCollapsed((c) => !c)}
              aria-expanded={!effectiveCollapsed}
              aria-controls="app-sidebar-nav"
              aria-label={
                effectiveCollapsed ? "Expand sidebar" : "Collapse sidebar"
              }
            >
              <span className="app-sidebar-toggle-icon" aria-hidden>
                {effectiveCollapsed ? "\u25B6" : "\u25C0"}
              </span>
            </button>
          ) : null}
          <div className="app-sidebar-brand">Credbl</div>
          <UserButton />
        </div>
        <div className="app-sidebar-org">
          <OrganizationSwitcher
            afterSelectOrganizationUrl="/upload"
            afterCreateOrganizationUrl="/upload"
          />
        </div>
        <nav className="app-nav" id="app-sidebar-nav" aria-label="Main pages">
          <NavLink
            to="/upload"
            className={({ isActive }) =>
              `app-nav-link${isActive ? " active" : ""}`
            }
            title="Document Upload"
          >
            <span className="app-nav-icon" aria-hidden>
              <NavIconUpload />
            </span>
            <span className="app-nav-text">Document Upload</span>
          </NavLink>
          <NavLink
            to="/ask"
            className={({ isActive }) =>
              `app-nav-link${isActive ? " active" : ""}`
            }
            title="Ask Questions"
          >
            <span className="app-nav-icon" aria-hidden>
              <NavIconAsk />
            </span>
            <span className="app-nav-text">Ask Questions</span>
          </NavLink>
          <NavLink
            to="/extract"
            className={({ isActive }) =>
              `app-nav-link${isActive ? " active" : ""}`
            }
            title="Extract"
          >
            <span className="app-nav-icon" aria-hidden>
              <NavIconExtract />
            </span>
            <span className="app-nav-text">Extract</span>
          </NavLink>
          <NavLink
            to="/documents"
            className={({ isActive }) =>
              `app-nav-link${isActive ? " active" : ""}`
            }
            title="My Properties"
          >
            <span className="app-nav-icon" aria-hidden>
              <NavIconDocuments />
            </span>
            <span className="app-nav-text">My Properties</span>
          </NavLink>
        </nav>
      </aside>
      <main className="app-main">
        <div className="app-main-inner">
          <Outlet />
        </div>
      </main>
    </div>
  );
}
