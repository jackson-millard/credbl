import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// https://vite.dev/config/
const apiProxy = {
  "/api": {
    target: "http://credbl-dev-alb-1658574664.us-east-1.elb.amazonaws.com",
    changeOrigin: true,
  },
  "/upload": {
    target: "http://credbl-dev-alb-1658574664.us-east-1.elb.amazonaws.com",
    changeOrigin: true,
  },
} as const;

export default defineConfig({
  plugins: [react()],
  server: {
    // Proxies to FastAPI (match .vscode/launch.json port). Covers /api/* e.g. document-types, ask, upload.
    proxy: apiProxy,
  },
  // `vite preview` does not inherit `server.proxy`; without this, `/api/*` returns SPA index.html (JSON parse errors).
  preview: {
    proxy: apiProxy,
  },
});
