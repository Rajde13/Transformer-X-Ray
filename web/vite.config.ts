import { defineConfig, loadEnv, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

/** Production builds carry their Content-Security-Policy in the page itself, so it holds on hosts that
 *  cannot send response headers. Only the site's own scripts
 *  may run, and the page may talk only to itself and the model API. Dev builds skip it: Vite's
 *  hot reload relies on inline scripts. */
function contentSecurityPolicy(apiBase: string): Plugin {
  let api = "";
  if (apiBase) {
    try {
      api = new URL(apiBase).origin;
    } catch {
      throw new Error(`VITE_API_BASE is not a URL: ${apiBase}`);
    }
  }
  const policy = [
    "default-src 'self'",
    "script-src 'self'",
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
    "font-src 'self' https://fonts.gstatic.com",
    "img-src 'self' data:",
    `connect-src 'self'${api ? ` ${api}` : ""}`,
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "upgrade-insecure-requests",
  ].join("; ");
  return {
    name: "content-security-policy",
    apply: "build",
    transformIndexHtml: () => [
      { tag: "meta", attrs: { "http-equiv": "Content-Security-Policy", content: policy }, injectTo: "head-prepend" },
    ],
  };
}

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "VITE_");
  return {
    plugins: [react(), contentSecurityPolicy(process.env.VITE_API_BASE ?? env.VITE_API_BASE ?? "")],
    server: {
      port: 5173,
      proxy: { "/api": "http://127.0.0.1:8000" },
    },
  };
});
