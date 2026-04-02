/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_BASE_URL?: string;
  /** Sent as X-Tenant-ID on multi-tenant API calls (local dev). */
  readonly VITE_TENANT_ID?: string;
  /** Clerk Dashboard → API Keys → Publishable key */
  readonly VITE_CLERK_PUBLISHABLE_KEY?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
