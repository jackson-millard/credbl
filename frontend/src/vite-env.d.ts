/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_BASE_URL?: string;
  /** Sent as X-Tenant-ID on multi-tenant API calls (local dev). */
  readonly VITE_TENANT_ID?: string;
  /** Clerk Dashboard → API Keys → Publishable key */
  readonly VITE_CLERK_PUBLISHABLE_KEY?: string;
  /** Calendly booking link for Book a Demo CTAs on the landing page */
  readonly VITE_CALENDLY_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
