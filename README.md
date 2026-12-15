# MindVault: a second brain for your documents and screenshots

[![CI](https://github.com/Amar7784/mindvault-second-brain/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Amar7784/mindvault-second-brain/actions/workflows/ci.yml)

Drop in PDFs, scanned pages and screenshots, then ask questions in plain language. MindVault **reads images with OCR**, keeps **separate vaults** that never see each other's files, answers **only from what is in the vault with citations**, says **"I don't know"** when the answer isn't there, and **remembers** what you tell it and what you asked earlier in the chat.

Built with **FastAPI**, hybrid **BM25 + vector search** with **reranking**, offline **PP-OCR (ONNX)**, and a pluggable model layer (**Gemini** or **Vertex AI**, OpenAI, Claude, Ollama, or a no-key offline mode). Ships with a web UI, an eval set that runs in CI, 68 tests, a public demo mode, a Dockerfile and a Cloud Run guide.

**Live demo:** [mindvault-2yeh.onrender.com](https://mindvault-2yeh.onrender.com). Ask about the sample vaults, save a note, or add a small screenshot or PDF of your own. Everything you add stays private to your browser tab and is deleted after an hour. It runs offline on Render's free plan, so the first visit after a quiet spell can take about a minute to wake up, and reading a picture can take a minute or two.

![Answer from a screenshot, with a follow-up](docs/screenshots/01-answer-from-screenshot.png)

## What it shows

- **OCR for screenshots and scanned PDFs:** images go through offline PP-OCR models (ONNX, no system packages). PDF pages with no text layer are rendered and OCR'd page by page. Results are cached by image hash, so re-indexing is fast. Tesseract or Gemini vision can be swapped in.
- **Separate vaults (namespaces):** each vault has its own files, index, notes and chats. A question in one vault can never retrieve from another, and the eval set checks that.
- **Hybrid search with reranking:** BM25 keyword search and vector search run side by side, are merged with Reciprocal Rank Fusion, then reranked (a fast lexical reranker by default, or a local cross-encoder). Every source shows its keyword rank, vector rank and relevance.
- **Grounded, cited answers and refusals:** answers cite numbered sources (file, page, "read with OCR"). Two guardrails: below a relevance threshold the app refuses without calling the model at all, and if the model says the passages don't cover it, that refusal is respected.
- **Memory, per vault:** "Remember that Sam is allergic to peanuts" saves a note that competes in search with the documents and is cited as a memory note. Chats are saved per vault, and follow-ups like "And when does it land?" are rewritten into a standalone search using the conversation.
- **Evals as a test:** 26 questions with known answers (20 answerable, 6 that must be refused, including 2 that live in the other vault). `python -m app.evals` scores end-to-end accuracy and retrieval hit@1, hit@4 and MRR per search setup, and a test fails the build below 90% or on any wrong refusal.
- **Runs fully offline:** the default mode needs no API key: TF-IDF vectors, offline OCR and an extractive answerer that quotes the best sentences. One environment variable switches to Gemini, Vertex AI, OpenAI, Claude or a local Ollama model.
- **Ready for Google Cloud:** Gemini through the Gemini API or Vertex AI with the service account's credentials, a Cloud Run deploy guide, and Google sign-in in front of the app with Identity-Aware Proxy.

## Screenshots

| Scanned PDF and roadmap PDF | Memory notes | Refusals, including another vault's data |
|---|---|---|
| ![Scanned PDF](docs/screenshots/02-scanned-pdf.png) | ![Memory](docs/screenshots/03-memory.png) | ![Refusals](docs/screenshots/04-refusals.png) |

The screenshots use the offline mode (`LLM_PROVIDER=extractive`), so answers are sentences quoted from the sources. With Gemini or another model the answer is written in full sentences, with the same citations and refusals. All sample data is made up (see [Sample data](#sample-data)).

## Architecture

```mermaid
flowchart LR
    F([PDFs, screenshots,<br/>notes]) --> L[load<br/>text layer or OCR]
    L --> C[chunk<br/>by section, with overlap]
    C --> I[(per-vault index<br/>chunks, BM25, vectors)]
    Q([Question]) --> M{"Remember that…?"}
    M -->|yes| N[(vault memory<br/>notes + chats)]
    M -->|no| R[rewrite follow-up<br/>using the chat]
    R --> S[hybrid search<br/>BM25 + vectors, RRF]
    I --> S
    N --> S
    S --> RR[rerank]
    RR -->|below threshold| X([I don't know])
    RR --> G[answer from passages<br/>with citations]
    G -->|model refuses| X
    G --> A([Cited answer]) --> N
```

| Layer | File | Notes |
|---|---|---|
| Config | `app/config.py` | `pydantic-settings`, reads env vars or `.env` |
| OCR | `app/ocr.py` | RapidOCR (PP-OCR ONNX), Tesseract, Gemini vision; line grouping; cache |
| Loading and chunking | `app/chunking.py` | Markdown/text, PDF text layer, scanned PDF pages, images; section-aware chunks |
| Text | `app/text.py` | Tokenizer, light stemming, query synonyms for the offline mode |
| Embeddings | `app/embeddings.py` | TF-IDF (offline), fastembed (local neural), Gemini, OpenAI |
| Search | `app/search.py` | BM25, vector cosine, Reciprocal Rank Fusion, lexical or cross-encoder reranker |
| Vaults | `app/vault.py` | One folder and one index per vault, incremental re-index by file fingerprint |
| Memory | `app/memory.py` | Notes and chats per vault, follow-up rewriting |
| Models | `app/llm.py`, `app/google_ai.py` | Extractive (offline), Gemini / Vertex AI, OpenAI, Claude, Ollama |
| Pipeline | `app/brain.py` | Remember, rewrite, search, guardrails, answer, cite, save the turn |
| API + UI | `app/main.py`, `app/static/` | FastAPI app and a plain HTML/CSS/JS page |
| Evals | `app/evals.py`, `data/eval/eval_set.json` | End-to-end accuracy plus retrieval metrics per setup |

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/Amar7784/mindvault-second-brain.git
cd mindvault-second-brain
python3 -m venv .venv && source .venv/bin/activate   # Windows: py -m venv .venv, then .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://localhost:8000, pick a vault and ask a question, or add your own files with "Add a file". No API key or `.env` file is needed. The two sample vaults are indexed on first start (OCR takes a few seconds, then it is cached).

### With Docker

```bash
docker compose up --build
```

Compose publishes the app on `127.0.0.1` only, so nobody else on your network can open it. To share it, set `API_TOKEN` to a random value of 32+ characters (`python3 -c "import secrets; print(secrets.token_urlsafe(32))"`) in `.env`, then change the port in `docker-compose.yml`. Outside Compose, the image refuses to start without that token unless `DEMO_MODE=true` or `REQUIRE_AUTH=false`. The page asks for the token once and remembers it in the browser.

Data (vaults, indexes, memory) lives in a named volume, so it survives restarts.

### Evals

```bash
python -m app.evals
```

```
End to end: 20/20 answers correct and cited, 6/6 refusals correct, accuracy 100%

Retrieval (documents ranked for the answerable questions):
  setup                 hit@1    hit@4      mrr
  keyword (BM25)         1.00     1.00     1.00
  vector                 1.00     1.00     1.00
  hybrid (RRF)           1.00     1.00     1.00
  hybrid + rerank        1.00     1.00     1.00

PASS (bar: accuracy >= 90% and every refusal correct)
```

On this small sample set every search setup finds the right file, because the offline TF-IDF vectors are themselves word-based. The comparison earns its keep on a real corpus with neural embeddings (`EMBEDDING_PROVIDER=fastembed` or `gemini`), where keyword and vector search miss different questions and fusion picks up both. Add your own cases to `data/eval/eval_set.json` and the same command scores them.

## Use a real model

Install the provider packages (`pip install -r requirements-providers.txt`), run `cp .env.example .env` and set:

| Setting | Options |
|---|---|
| `LLM_PROVIDER` | `extractive` (offline, default), `gemini`, `openai`, `anthropic`, `ollama` |
| `OCR_PROVIDER` | `rapidocr` (offline, default), `tesseract`, `gemini`, `none` |
| `EMBEDDING_PROVIDER` | `tfidf` (offline, default), `fastembed` (local neural), `gemini`, `openai` |
| `SEARCH_MODE` | `hybrid` (default), `vector`, `keyword` |
| `RERANKER` | `lexical` (default), `cross-encoder` (local, via fastembed), `none` |
| `RELEVANCE_THRESHOLD` | refuse below this reranker score (default 0.30) |

Gemini with an API key:

```bash
LLM_PROVIDER=gemini
GEMINI_API_KEY=...
EMBEDDING_PROVIDER=gemini     # optional
OCR_PROVIDER=gemini           # optional: Gemini vision reads messy screenshots best
```

Gemini on Vertex AI (no key; uses Application Default Credentials, such as the Cloud Run service account):

```bash
LLM_PROVIDER=gemini
GOOGLE_GENAI_USE_VERTEXAI=true
GOOGLE_CLOUD_PROJECT=my-project
GOOGLE_CLOUD_LOCATION=us-central1
```

When you change the embedding or OCR provider, each vault is re-indexed automatically on the next start.

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/api/health` | Status and active providers |
| GET, POST | `/api/vaults` | List vaults, create one (`{"name": "recipes"}`) |
| GET, POST | `/api/vaults/{vault}/documents` | List files, upload one (multipart `file`) and re-index |
| POST | `/api/vaults/{vault}/ingest` | Re-index a vault |
| POST | `/api/vaults/{vault}/ask` | `{"question": "...", "chat_id": "optional"}` returns the answer, sources, chat id and the search query used |
| GET, POST | `/api/vaults/{vault}/memory` | List notes and chats, add a note |
| DELETE | `/api/vaults/{vault}/memory/{note_id}` | Forget a note |
| GET, DELETE | `/api/vaults/{vault}/chats/{chat_id}` | Read or delete a chat |

```bash
curl -s localhost:8000/api/vaults/travel/ask -H 'content-type: application/json' \
  -d '{"question": "What time does hotel check-in start?"}'
```

Interactive docs are at `/docs`. Set `API_TOKEN` to require `Authorization: Bearer <token>` on every `/api/*` route except health. Changes sent by a browser from any other website get a 403, with or without a token; curl and scripts are not affected.

## Run it as a public demo

`DEMO_MODE=true` makes MindVault safe to put on the open internet with no API key:

- Every visitor gets a private copy of the sample vaults, tied to their browser tab. Their questions, chats, "Remember that" notes, uploads and new vaults are never seen by anyone else, and the copy is deleted after `DEMO_SESSION_MINUTES` (60 by default).
- Limits per visitor: `DEMO_MAX_UPLOADS` files (3), `DEMO_MAX_NEW_VAULTS` vaults (2), `DEMO_MAX_NOTES` notes (20), `DEMO_ASKS_PER_MINUTE` questions (20) and `DEMO_UPLOADS_PER_HOUR` uploads (10, and six times that overall). Notes and new vaults count towards the per-minute limit. Re-indexing is off and the shared sample data never changes.
- Visitors are told apart by address. On Render that comes from Cloudflare; elsewhere it is the connection's own address, so behind another proxy set `CLIENT_IP_HEADER` to the header that proxy sets (for example `X-Forwarded-For`), or all visitors share one limit.
- When the demo is full, the visitor holding the most sessions loses their oldest one, so nobody can push the others out.
- File limits: `MAX_UPLOAD_MB`, `MAX_PDF_PAGES` and `MAX_IMAGE_MEGAPIXELS`. Files are read one at a time.

On a small free instance (512 MB, such as Render's free plan), also shrink OCR so it stays well inside the memory limit:

```bash
DEMO_MODE=true MAX_UPLOAD_MB=2 MAX_PDF_PAGES=3 MAX_IMAGE_MEGAPIXELS=13 \
OCR_MAX_SIDE=1024 OCR_THREADS=1 OCR_REC_BATCH=1 MALLOC_ARENA_MAX=2
```

With these settings the server peaked at about 430 MB while reading a 12-megapixel photo and a scanned PDF. `PROJECT_URL`, `AUTHOR_NAME` and `AUTHOR_URL` add links to the sidebar.

## Deploy to Google Cloud Run

See [docs/deploy-cloud-run.md](docs/deploy-cloud-run.md): build with Cloud Build, run on Cloud Run with Gemini on Vertex AI through the service account, keep vault data on a Cloud Storage volume, and put Google sign-in in front with Identity-Aware Proxy so only your Google accounts can open it.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

68 tests cover OCR line grouping and real OCR on a generated image, scanned-PDF fallback, chunking, hybrid search, citations, both refusal guardrails, vault isolation, memory notes and follow-ups, the chat-model path with a stub model, the HTTP API (uploads, validation, path traversal, auth, requests from other websites, feature switches), the public demo mode (private copies per visitor, limits, faked addresses, a broken upload) and the full eval set.

## Sample data

Everything in `data/vaults/` was generated by `scripts/make_sample_data.py` and is fictional: the companies (Quillstack, Hostbridge Cloud, Palmline Air, Casa do Rio Guesthouse), the people, prices and bookings. The **product-team** vault has a pricing page screenshot, a team chat screenshot, a roadmap PDF, a scanned support agreement (image-only PDF) and meeting notes. The **travel** vault has a flight confirmation screenshot, a hotel booking PDF, a chat screenshot with food tips and an itinerary.

## Project structure

```
app/
  main.py          FastAPI app and routes
  brain.py         question-answering pipeline
  vault.py         vaults, ingestion, per-vault index
  search.py        BM25, vectors, RRF, rerankers
  ocr.py           OCR engines and cache
  demo.py          public demo: private per-visitor copies, rate limits
  chunking.py      loading and chunking
  embeddings.py    embedding providers
  llm.py           answer generators and prompts
  memory.py        notes, chats, follow-up rewriting
  evals.py         eval runner
  static/          web UI
data/
  vaults/          sample files, one folder per vault
  eval/            eval set
docs/              screenshots, Cloud Run guide
scripts/           sample data and screenshot scripts
tests/
```

## Possible next steps

- Store vaults in Cloud Storage and the index in a vector database (pgvector, Vertex AI Vector Search) for large collections.
- Per-user vaults tied to the signed-in Google account from IAP headers.
- Background ingestion with a queue for large uploads.
- Streaming answers.

## License

MIT
