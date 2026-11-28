import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  // Relative asset URLs, so the built app works at "/" or under any path
  // such as "/docqa/" behind a reverse proxy.
  base: "./",
  server: {
    port: 5173,
    // In development the API runs separately on port 8000.
    proxy: { "/api": "http://localhost:8000" },
  },
});
