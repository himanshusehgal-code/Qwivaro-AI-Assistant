# WhatIsMySOP Chatbot — Cloudflare migration

This branch introduces the new branded portal UI and the first D1 schema while preserving the original Qwivaro Python/Gradio app on `main`.

## Current state
- Responsive Super Admin, Workspace Admin and User portal UI prototype.
- Demo records are local preview data only.
- Initial D1 schema for workspaces, admins, users, topics, documents, chunks, permissions, widget settings, sessions and chat history.
- Cloudflare Worker + Workers Assets bootstrap.
- No live authentication, uploads, indexing, chat API or deployment is enabled yet. API endpoints fail closed with HTTP 503 until implemented.

## Cloudflare resources to create
1. D1 database: `whatismysop-db`
2. R2 bucket: `whatismysop-documents`
3. Vectorize index: `whatismysop-sop-index` (dimension/metric must match the embedding model selected during implementation)
4. Workers AI binding.
5. Update `database_id` in `wrangler.jsonc` with the actual D1 ID.

## Local preview
```bash
npm install
npm run dev
```

## D1 migration
After creating the D1 database and replacing the database ID:
```bash
npm run db:remote
```

## Important implementation rules before production
- Create a real Super Admin bootstrap flow; never ship a default password.
- Hash passwords using a reviewed password-hashing implementation supported by the selected Worker runtime.
- Use secure HttpOnly session cookies, CSRF protection for state-changing requests, rate limits and audit events.
- Enforce workspace isolation and user-to-topic permissions in every server-side query and Vectorize retrieval filter.
- A workspace may have at most five active user accounts; enforce this transactionally in D1.
- Workspace names must be globally unique using a normalized, case-insensitive value.
- Public widget has its own explicit topic allowlist and allowed-domain checks; it never inherits an employee or admin's permissions.
- Video uploads are limited to 20 MB; validate file type and size server-side.
- Do not expose source filenames, document titles or storage keys in the end-user chat response.
- Multilingual indexing/answer quality depends on the selected multilingual embedding and generation models; validate supported languages before promising full coverage.
