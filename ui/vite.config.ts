/// <reference types="vitest" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  base: "./",
  build: { outDir: "../src/gridos/api/static/app", emptyOutDir: false, sourcemap: false },
  server: { proxy: { "/api": "http://localhost:8080", "/traces": "http://localhost:8080", "/ws": { target: "ws://localhost:8080", ws: true }, "/health": "http://localhost:8080",
                     "/sandbox": "http://localhost:8080", "/comms": "http://localhost:8080", "/powerflow": "http://localhost:8080", "/scale": "http://localhost:8080", "/demo": "http://localhost:8080" } },
  test: { environment: "jsdom", globals: false, setupFiles: ["./src/test-setup.ts"] },
});
