/**
 * WhatIsMySOP Cloudflare Worker bootstrap.
 * UI is served from Workers Assets. API routes are intentionally fail-closed
 * until authentication, D1, R2, Vectorize and AI services are implemented.
 */
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname.startsWith("/api/")) {
      return Response.json(
        { ok: false, error: "API_NOT_CONFIGURED", message: "Cloudflare services and secure API routes are not configured yet." },
        { status: 503, headers: { "Cache-Control": "no-store" } }
      );
    }
    return env.ASSETS.fetch(request);
  }
};