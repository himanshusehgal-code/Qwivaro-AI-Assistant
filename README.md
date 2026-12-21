# WhatIsMySOP

WhatIsMySOP is a multi-workspace SOP management and AI assistant platform. The Cloudflare application is being rebuilt around secure workspace isolation, department membership, individual SOP permissions, a platform administration portal, a workspace administration portal and an employee-only chat experience.

## Cloudflare application

- Worker: `whatismysop`
- D1: `whatismysop-db`
- Vectorize: `whatismysop-sop-index` (1,024 dimensions, cosine; intended for multilingual BGE-M3 embeddings)
- Workers AI: bound as `AI`
- R2: pending account enablement; document storage/upload is not production-ready until the bucket is provisioned and bound.

## Local development

```bash
npm install
npm run dev
```

## Important status

The `whatismysop-production-build` branch contains an in-progress rebuild. It is not yet the production release. The deployed Worker still needs the new code and static assets, the compatibility migration must be reviewed and applied against the existing D1 schema, and end-to-end testing must pass before moving the release to `main`.

## Security and release requirements

- Set `SUPER_ADMIN_USERNAME` and `SUPER_ADMIN_PASSWORD` as Worker secrets. Never commit credentials.
- Configure `CORS_ORIGINS` with exact trusted origins.
- Enable R2 and bind the `DOCUMENTS` bucket before enabling file uploads.
- Apply `migrations/0003_existing_cloudflare_schema.sql` only after taking a D1 backup and verifying the live schema. It is an additive compatibility migration for the existing deployed database, not a fresh-database migration.
- Add a document extraction pipeline for PDF, DOCX and video transcripts; do not mark a document as indexed until text extraction and indexing have succeeded.
- Validate workspace, department and user-document permissions server-side for every retrieval.
- Run automated auth, tenant-isolation, permission, upload, retrieval, widget-domain and multilingual tests before production rollout.

The product must not expose SOP source files or admin functions to employee accounts. If authorised SOP content does not support an answer, the assistant must say so.
