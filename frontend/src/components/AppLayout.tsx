import { OrganizationSwitcher, UserButton } from "@clerk/react";
import { NavLink, Outlet } from "react-router-dom";

export default function AppLayout() {
  return (
    <div className="app-shell">
      <aside className="app-sidebar" aria-label="Primary">
        <div className="app-sidebar-top">
          <div className="app-sidebar-brand">Credbl</div>
          <UserButton />
        </div>
        <div className="app-sidebar-org">
          <OrganizationSwitcher
            afterSelectOrganizationUrl="/"
            afterCreateOrganizationUrl="/"
          />
        </div>
        <nav className="app-nav">
          <NavLink to="/" end className="app-nav-link">
            Upload Documents
          </NavLink>
          <NavLink to="/ask" className="app-nav-link">
            Ask Questions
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
