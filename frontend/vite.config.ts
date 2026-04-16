import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // Proxies to FastAPI (match .vscode/launch.json port). Covers /api/* e.g. document-types, ask, upload.
    proxy: {
      "/api": {
        target: "http://credbl-dev-alb-1658574664.us-east-1.elb.amazonaws.com",
        changeOrigin: true,
      },
      "/upload": {
        target: "http://credbl-dev-alb-1658574664.us-east-1.elb.amazonaws.com",
        changeOrigin: true,
      },
    },
  },
});
