# Qwivaro AI Assistant

A Gradio-based ERP documentation assistant. It synchronises source files from Google Drive, extracts and indexes PDF/DOCX/TXT content locally, retrieves relevant sections for chat, and generates document-specific FAQs with Cloudflare Workers AI. The default model is Google's Gemma 4 26B A4B (`@cf/google/gemma-4-26b-a4b-it`), with automatic fallback when a configured model is deprecated.

## What the chat screen includes

- **PDF library:** clickable PDF names in the left panel.
- **Document FAQs:** selecting a PDF generates practical question-and-answer pairs from that document. The FAQ questions are clickable and submit the question directly to the chatbot.
- **Chat:** questions are answered from all indexed documents, or restricted to the selected PDF when one is selected.
- **Admin accordion:** upload files, synchronise Google Drive, inspect per-file indexing status, and delete documents.
- **Source attribution:** answers include filenames; extracted PDF content retains page markers where available.

## PDF ingestion and recovery

At startup the app synchronises the configured Drive folder (including nested folders), restores the saved metadata, downloads missing or changed source files, and checks whether the local chunk index is missing or incomplete. When a rebuild is required, it re-extracts the available files rather than trusting a stale index.

Supported formats are PDF, DOCX and TXT. Text-based PDFs use pypdf. Pages with little or no selectable text can fall back to OCR.

### OCR requirements

OCR is enabled by default. It requires **both** Python libraries and operating-system tools:

- Python: `pytesseract` and `pdf2image` (included in `requirements.txt`)
- Linux: Tesseract OCR and Poppler (provided by the included `Dockerfile` and Hugging Face `packages.txt`)

The default OCR language is English. Configure `OCR_LANGUAGE` for the installed Tesseract language pack, for example `eng` or `eng+hin`. Hindi OCR requires the Hindi Tesseract language data to be installed in the runtime image. Scanned documents can take materially longer to process than text-based PDFs.

The app reports per-document indexing errors rather than silently treating unreadable files as indexed. Password-protected, corrupt, unsupported, or image-only files without working OCR cannot be guaranteed to index.

## Configuration

Set these values in Render Environment or Hugging Face Space Variables/Secrets:

| Variable | Required | Description |
|---|---:|---|
| `GOOGLE_DRIVE_FOLDER_ID` | For Drive sync | ID of the parent knowledge-base folder |
| `GOOGLE_SERVICE_ACCOUNT_JSON` | For Drive sync | Full service-account JSON, stored as a secret |
| `CLOUDFLARE_ACCOUNT_ID` | For AI answers and FAQ generation | Cloudflare account ID |
| `CLOUDFLARE_API_TOKEN` | For AI answers and FAQ generation | Workers AI API token |
| `CLOUDFLARE_MODEL` | No | Defaults to `@cf/google/gemma-4-26b-a4b-it` |
| `CLOUDFLARE_FALLBACK_MODEL` | No | Defaults to `@cf/google/gemma-4-26b-a4b-it`; used automatically if the configured model returns HTTP 410 |
| `DATA_DIR` | No | Local data folder; defaults to `./data` |
| `MAX_FILE_MB` | No | Upload size limit; defaults to 25 MB |
| `RETRIEVAL_TOP_K` | No | Retrieved sections per question; defaults to 7 |
| `OCR_ENABLED` | No | Defaults to `true` |
| `OCR_LANGUAGE` | No | Defaults to `eng` |
| `OCR_DPI` | No | Defaults to `180` |
| `FAQ_COUNT` | No | Number of FAQs requested per PDF; defaults to 6 |

Keep the Google service-account JSON and Cloudflare token in the hosting provider's secret store. Never commit credentials to Git.

**Cloudflare model note:** Cloudflare deprecated `@cf/meta/llama-3.2-1b-instruct` on November 20, 2026; it returns HTTP 410. The app automatically maps that legacy setting to Gemma 4 and retries the fallback on HTTP 410 for other configured models. In Render → Environment, set both `CLOUDFLARE_MODEL` and `CLOUDFLARE_FALLBACK_MODEL` to `@cf/google/gemma-4-26b-a4b-it`, then redeploy. The selected model's pricing and account access are controlled by Cloudflare.

## Google Drive setup

1. Enable the Google Drive API in the Google Cloud project.
2. Create a service account and generate a JSON key.
3. Create a Drive folder for the knowledge base.
4. Share that folder with the service account's `client_email` as **Editor**.
5. Put the folder ID and full JSON key in the host environment variables above.
6. Deploy the application.

The Drive sync searches the configured parent folder and descendants. It imports supported PDF, DOCX and TXT files, including documents that were already in Drive before the app was connected. App-uploaded documents are saved with a `doc__` prefix, and the chunk/manifest JSON files are saved in the parent folder.

Avoid storing multiple different documents with the exact same filename in separate nested folders: the local index uses filenames as document identifiers and same-name files may collide. Use unique filenames for reliable document-level selection and citations.

## Deploy

### Docker / Render

Use the repository's Docker runtime (select Docker as the Render service runtime). The Dockerfile installs Tesseract and Poppler, installs Python requirements, and starts `app.py` on the host-provided `PORT`.

For persistent knowledge-base files across restarts, configure Google Drive as described above. The Drive folder is the durable source of truth; local `DATA_DIR` is a working cache.

### Hugging Face Spaces

Create a Gradio Space and upload the repository files. The included `packages.txt` installs Tesseract and Poppler on supported Spaces builds. Add the Drive and Cloudflare values under Space Settings → Variables and secrets.

### Local development

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

For local OCR, install Tesseract and Poppler separately and ensure their executables are on `PATH`.

## Retrieval and answer behavior

The application uses lightweight BM25-style keyword ranking with a small ERP vocabulary expansion layer. It does not download large embedding models or require FAISS at startup. Cloudflare Workers AI is called only to generate the response or FAQs. The assistant is instructed to answer only from retrieved document excerpts and to say when the provided evidence is insufficient.

This architecture reduces startup and memory cost, but semantic retrieval can still miss an answer phrased very differently from the manual. Review important operational answers against the original document.

## Important security and operational notes

- The Admin accordion is **not authenticated** in this starter. Restrict the app or implement authentication before exposing it publicly.
- Only upload company documents when Drive folder permissions, service-account access, retention, and hosting access have been reviewed.
- The app does not query live SQL Server, Google Sheets, or ERP transactions. It answers from the indexed document snapshot.
- No app can promise a fixed indexing time for every PDF. Total processing time depends on page count, file size, OCR needs, host CPU/memory, and Drive/API availability.
- AI responses and FAQ generation require configured Cloudflare Workers AI access and are subject to model availability and account limits.
