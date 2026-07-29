import { useAuth } from "@clerk/react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";

const calendlyUrl = import.meta.env.VITE_CALENDLY_URL?.trim() || "";
const demoHref = calendlyUrl || "#contact";
const demoIsExternal = Boolean(calendlyUrl);

const PRODUCT_POINTS = [
  "Search every OM, lease, comp, and broker note instantly",
  "Extract structured property data and export it to Excel",
  "Organize every document around a single property",
] as const;

const AUDIENCES = [
  "Brokerage firms",
  "Investment sales",
  "Owners / operators",
  "Acquisitions",
  "Asset managers",
] as const;

function DemoLink({
  className,
  children,
}: {
  className?: string;
  children: ReactNode;
}) {
  if (demoIsExternal) {
    return (
      <a
        className={className}
        href={demoHref}
        target="_blank"
        rel="noopener noreferrer"
      >
        {children}
      </a>
    );
  }
  return (
    <a className={className} href={demoHref}>
      {children}
    </a>
  );
}

export default function LandingPage() {
  const { isLoaded, isSignedIn } = useAuth();

  return (
    <div className="landing">
      <header className="landing-nav">
        <div className="landing-nav-inner">
          <a className="landing-brand" href="#top">
            Credbl
          </a>
          <nav className="landing-nav-links" aria-label="Marketing">
            <a href="#product">Product</a>
            <a href="#about">About</a>
            <a href="#contact">Contact</a>
          </nav>
          {isLoaded && isSignedIn ? (
            <Link className="landing-nav-auth" to="/upload">
              Open app
            </Link>
          ) : (
            <Link className="landing-nav-auth" to="/sign-in">
              Log In
            </Link>
          )}
        </div>
      </header>

      <main id="top">
        <section className="landing-hero" aria-labelledby="landing-hero-heading">
          <div className="landing-hero-inner">
            <p className="landing-hero-brand landing-animate landing-animate--1">
              Credbl
            </p>
            <h1
              id="landing-hero-heading"
              className="landing-animate landing-animate--2"
            >
              Your firm&apos;s commercial real estate knowledge, finally searchable.
            </h1>
            <p className="landing-hero-sub landing-animate landing-animate--3">
              CREDBL automatically organizes your CRE documents into a searchable
              knowledge database — without manual CRM data entry.
            </p>
            <div className="landing-hero-ctas landing-animate landing-animate--4">
              <DemoLink className="landing-btn landing-btn-primary">
                Book a Demo
              </DemoLink>
              <button
                type="button"
                className="landing-btn landing-btn-secondary"
                disabled
                title="Coming soon"
              >
                Watch Demo
                <span className="landing-btn-hint">Coming soon</span>
              </button>
            </div>
          </div>
        </section>

        <section
          className="landing-section landing-section--muted"
          id="product"
          aria-labelledby="landing-product-heading"
        >
          <div className="landing-section-inner">
            <h2 id="landing-product-heading">What CREDBL does</h2>
            <p className="landing-lead">
              Firms already have the data. It&apos;s just scattered across OMs,
              leasing memos, Outlook, Excel, PDFs, broker notes, and more.
              CREDBL brings it together:
            </p>
            <ul className="landing-feature-list">
              {PRODUCT_POINTS.map((point) => (
                <li key={point}>{point}</li>
              ))}
            </ul>
          </div>
        </section>

        <section
          className="landing-section"
          id="about"
          aria-labelledby="landing-audience-heading"
        >
          <div className="landing-section-inner">
            <h2 id="landing-audience-heading">Who it&apos;s for</h2>
            <ul className="landing-audience-list">
              {AUDIENCES.map((label) => (
                <li key={label}>{label}</li>
              ))}
            </ul>
          </div>
        </section>

        <section
          className="landing-section landing-section--muted"
          aria-labelledby="landing-crm-heading"
        >
          <div className="landing-section-inner landing-crm">
            <p className="landing-eyebrow">Not a CRM</p>
            <h2 id="landing-crm-heading">
              Built from the documents you already have
            </h2>
            <p className="landing-lead">
              Traditional CRMs require manual data entry. CREDBL automatically
              builds a searchable knowledge database from the documents your firm
              already has.
            </p>
          </div>
        </section>

        <section
          className="landing-section landing-cta-section"
          id="contact"
          aria-labelledby="landing-cta-heading"
        >
          <div className="landing-section-inner landing-cta-inner">
            <h2 id="landing-cta-heading">Ready to see CREDBL?</h2>
            <DemoLink className="landing-btn landing-btn-primary landing-btn-lg">
              Book a Demo
            </DemoLink>
          </div>
        </section>
      </main>

      <footer className="landing-footer">
        <div className="landing-footer-inner">
          <span className="landing-brand landing-brand--footer">Credbl</span>
          <span className="landing-footer-copy">
            © {new Date().getFullYear()} CREDBL
          </span>
        </div>
      </footer>
    </div>
  );
}
