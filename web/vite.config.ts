import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The production build goes into the Java server's static resources, so one
// `mvn spring-boot:run` serves both the API and the page.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../server/src/main/resources/static", emptyOutDir: true },
  server: { proxy: { "/api": "http://localhost:8080" } },
  test: { environment: "jsdom", globals: true },
});
