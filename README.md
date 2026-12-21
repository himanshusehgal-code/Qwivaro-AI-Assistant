# WhatIsMySOP — Company SOP Chatbot

WhatIsMySOP helps employees find and follow approved company Standard Operating Procedures (SOPs). Ask a question in everyday language and get a practical answer grounded in the uploaded SOP library, with source filenames.

## Product focus

- SOP-first conversational assistant for employees.
- Step-by-step process guidance based only on retrieved SOP content.
- Answers can organize supported information into purpose, prerequisites, steps, responsible role, checks, exceptions and escalation.
- If the SOP library does not support an answer, the assistant must say so rather than inventing a procedure.
- Answers include the source document filenames used.
- Admin knowledge-base workflow to upload, view, sync and delete PDF, DOCX and TXT SOP documents.

## Current technical architecture

- Python application with Gradio UI.
- Local document text extraction using pypdf and python-docx.
- Lightweight keyword-based retrieval over indexed text chunks.
- Cloudflare Workers AI for answer generation (configured model defaults to `@cf/meta/llama-3.2-1b-instruct`).
- Optional Google Drive persistence for source documents and index metadata.
- Local filesystem storage for development.

> Important: the current implementation uses keyword retrieval. It does not currently use Qwen, Sentence Transformers, FAISS, SQL Server, or a live ERP database connection. Those can be considered as later architecture upgrades if required.

## Run locally

1. Install Python 3.10+.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure Cloudflare Workers AI environment variables:

- `CLOUDFLARE_ACCOUNT_ID`
- `CLOUDFLARE_API_TOKEN`
- Optional: `CLOUDFLARE_MODEL`

4. Start the app:

```bash
python app.py
```

The Gradio app listens on port `7860` by default, or the port supplied through `PORT`.

## Google Drive persistence

To persist SOP files and the generated index across restarts:

1. Enable Google Drive API in a Google Cloud project.
2. Create a service account and generate a JSON key.
3. Create a Google Drive folder for the SOP library.
4. Share that folder with the service account email as Editor.
5. Configure these environment variables in the hosting platform:

- `GOOGLE_DRIVE_FOLDER_ID` — the Drive folder ID.
- `GOOGLE_SERVICE_ACCOUNT_JSON` — the full service-account JSON key as a secret value.

Never commit service-account credentials or API tokens to the repository.

## Hosting

The app can run on a Python host such as Render or another platform that supports a persistent disk or configured Google Drive storage. Set the required environment variables in the host's secret settings and deploy the repository's `main` branch.

## Security — required before production

- The Admin/SOP Library tab is not password-protected in the current starter. Do not expose it publicly with confidential SOPs until authentication and role-based access are implemented.
- Restrict document upload, deletion and library synchronization to authorized administrators.
- Keep Cloudflare and Google service-account credentials in hosting secrets only.
- Review document permissions, retention, backups and access logging before using internal company policies.
- Treat retrieved document text as reference material; it must never override the assistant's safety and grounding rules.

## Current limitations and next steps

- Scanned PDFs require OCR; current extraction handles selectable PDF text.
- Retrieval is keyword-based and may miss semantically related wording.
- No tenant/workspace separation or employee login is implemented yet.
- No SQL Server/live business data integration is implemented.
- Production roadmap: secure admin login and roles, organization/workspace separation, SOP versioning and approval status, better semantic retrieval, feedback/reporting, and audit logs.
