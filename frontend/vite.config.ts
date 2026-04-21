import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // Proxies to FastAPI (match .vscode/launch.json port). Covers /api/* e.g. document-types, ask, upload.
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8080",
        changeOrigin: true,
      },
      "/upload": {
        target: "http://127.0.0.1:8080",
        changeOrigin: true,
      },
    },
  },
});
