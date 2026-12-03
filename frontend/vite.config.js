import { defineConfig } from "vite";
import { svelte } from "@sveltejs/vite-plugin-svelte";
import { svelteTesting } from "@testing-library/svelte/vite";

// Dev server proxies API calls to the media-server so the SPA can use
// relative URLs in both dev (5173) and prod (same-port static mount).
export default defineConfig({
    // svelteTesting() only acts under vitest (browser resolve conditions for
    // component tests, auto-cleanup between tests).
    plugins: [svelte(), svelteTesting()],
    server: {
        port: 5173,
        proxy: {
            "/images": "http://localhost:8100",
            "/videos": "http://localhost:8100",
            "/health": "http://localhost:8100",
            "/backends": "http://localhost:8100",
            "/prompt": "http://localhost:8100",
            "/audio": "http://localhost:8100",
        },
    },
    build: {
        outDir: "dist",
    },
    // Logic tests run in node; component tests opt in per file with
    // `// @vitest-environment jsdom`.
    test: {
        environment: "node",
    },
});
