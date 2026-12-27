import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The production bundle is served by FastAPI from src/pec/web_dist (pec serve).
export default defineConfig({
  plugins: [react()],
  base: "./",
  build: { outDir: "../src/pec/web_dist", emptyOutDir: true },
  server: { host: "127.0.0.1", proxy: { "/v1": "http://127.0.0.1:8765" } },
});
