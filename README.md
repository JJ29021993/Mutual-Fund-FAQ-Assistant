# Mutual Fund FAQ Assistant (Facts-Only RAG)

Facts-only FAQ assistant for **10 Direct Growth mutual fund schemes** across **HDFC Mutual Fund** and **Quantum Mutual Fund**. Answers are grounded in a curated official corpus (AMC / AMFI / SEBI / MF Central / Groww reference pages), never from model memory.

> **Facts-only. No investment advice.**

Every answer is capped at **3 sentences**, carries **exactly one** allowlisted citation, and ends with `Last updated from sources: YYYY-MM-DD`. Advisory, comparative, and return-calculation prompts are refused or redirected to an official factsheet. Personal identifiers (PAN, Aadhaar, folio/account numbers, OTPs, email, phone) are blocked and never persisted.

---

## Quick start

### Prerequisites

- Python **3.11+**
- Node.js **20+** (for the Vite UI)
- A Groq API key (optional for single-attribute FAQs that use fact-card echo; required for overview / multi-chunk LLM generation and live smoke)

### 1. Clone and configure

```bash
cd "Mutual Fund FAQ assistant"
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
# source .venv/bin/activate

pip install -r backend/requirements.txt
copy .env.example .env   # or: cp .env.example .env
```

Edit `.env` and set `GROQ_API_KEY` (see `.env.example` for paths and model defaults).

### 2. Corpus (already checked in for this repo)

Processed JSON under `data/processed/` (`normalized_schemes.json`, `chunks.jsonl`, `bm25_corpus.json`) is committed. Local `data/chroma_db/` is gitignored — rebuild it after clone:

```bash
# Preferred when data/raw is absent (matches Docker/Railway):
python scripts/build_index.py --from-chunks
# Or re-chunk from normalized schemes + local raw snapshots:
# python scripts/build_index.py --skip-extract --build-index
python scripts/verify_corpus.py
```

Full rebuild from allowlisted sources:

```bash
python scripts/ingest_sources.py
python scripts/build_index.py
python scripts/build_chunks.py
python scripts/build_index.py --skip-extract --build-index
python scripts/verify_corpus.py
```

**Daily volatile refresh (NAV / AUM)** — single entrypoint used by GitHub Actions:

```bash
python scripts/refresh_volatile.py --schemes-only
# Offline rebuild from existing data/raw snapshots:
python scripts/refresh_volatile.py --skip-ingest
```

Weekday schedule: `.github/workflows/daily-corpus-refresh.yml` (`0 14 * * 1-5` UTC ≈ 19:30 IST) + `workflow_dispatch`. Verified `data/processed/*.json` are committed (Policy A); `data/chroma_db/` stays local/CI-built. Returns / CAGR / XIRR remain out of scope.

### 3. Backend

```bash
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

- Health: `GET http://127.0.0.1:8000/api/health`
- Meta (disclaimer, welcome, starter questions, schemes): `GET http://127.0.0.1:8000/api/meta`

### 4. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. The Vite dev server proxies `/api` to the backend.

### 5. Tests

From the repo root (with the venv active):

```bash
pytest
pytest tests/eval_golden_qa.py -m golden
python scripts/smoke_rag_answers.py   # needs GROQ_API_KEY
```

---

## Selected AMCs and schemes

| AMC | Scheme | Reference | Official factsheet |
| :--- | :--- | :--- | :--- |
| HDFC Mutual Fund | HDFC Mid Cap Fund Direct Growth | [Groww](https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth) | [HDFC factsheets](https://www.hdfcfund.com/investor-services/factsheets) |
| HDFC Mutual Fund | HDFC Small Cap Fund Direct Growth | [Groww](https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth) | [HDFC factsheets](https://www.hdfcfund.com/investor-services/factsheets) |
| HDFC Mutual Fund | HDFC Large Cap Fund Direct Growth | [Groww](https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth) | [HDFC factsheets](https://www.hdfcfund.com/investor-services/factsheets) |
| HDFC Mutual Fund | HDFC Silver ETF FoF Direct Growth | [Groww](https://groww.in/mutual-funds/hdfc-silver-etf-fof-direct-growth) | [HDFC factsheets](https://www.hdfcfund.com/investor-services/factsheets) |
| HDFC Mutual Fund | HDFC Multi Cap Fund Direct Growth | [Groww](https://groww.in/mutual-funds/hdfc-multi-cap-fund-direct-growth) | [HDFC factsheets](https://www.hdfcfund.com/investor-services/factsheets) |
| Quantum Mutual Fund | Quantum Ethical Fund Direct Growth | [Groww](https://groww.in/mutual-funds/quantum-ethical-fund-direct-growth) | [Quantum factsheets](https://www.quantumamc.com/factsheets) |
| Quantum Mutual Fund | Quantum Small Cap Fund Direct Growth | [Groww](https://groww.in/mutual-funds/quantum-small-cap-fund-direct-growth) | [Quantum factsheets](https://www.quantumamc.com/factsheets) |
| Quantum Mutual Fund | Quantum Flexi Cap Fund Direct Growth | [Groww](https://groww.in/mutual-funds/quantum-flexi-cap-fund-direct-growth) | [Quantum factsheets](https://www.quantumamc.com/factsheets) |
| Quantum Mutual Fund | Quantum ELSS Tax Saver Fund Direct Growth | [Groww](https://groww.in/mutual-funds/quantum-elss-tax-saver-fund-direct-growth) | [Quantum factsheets](https://www.quantumamc.com/factsheets) |
| Quantum Mutual Fund | Quantum Multi Asset Allocation Fund Direct Growth | [Groww](https://groww.in/mutual-funds/quantum-multi-asset-allocation-fund-direct-growth) | [Quantum factsheets](https://www.quantumamc.com/factsheets) |

Canonical allowlist and URLs live in [`data/manifest/sources_manifest.json`](data/manifest/sources_manifest.json).

Covered FAQ topics: expense ratio, exit load, minimum SIP / lumpsum, lock-in, riskometer, benchmark, **NAV** and **AUM** (refreshed on the weekday GitHub schedule), plus statement / capital-gains / CAS download procedures.

---

## RAG & guardrail architecture

Offline ingestion snapshots allowlisted sources, normalizes scheme facts into atomic **fact cards** plus procedural/regulatory chunks, and builds a local **ChromaDB** (dense, `BAAI/bge-small-en-v1.5`) + **BM25** hybrid index.

Online each turn runs:

1. **PII gate** — block PAN / Aadhaar / folio / OTP / email / phone; never write raw input to SQLite or logs  
2. **Scheme + intent routing** — resolve the active scheme (with per-thread co-reference); refuse advisory/out-of-scope; redirect performance queries to the official factsheet  
3. **Hybrid retrieve → single-source consolidate → generate** — grounded answer (fact-card echo when possible; otherwise Groq `temperature=0.0`)  
4. **Output contract** — ≤3 sentences, one allowlisted URL, `Last updated from sources: <date>`

Full design: [`docs/architecture.md`](docs/architecture.md). Build phases: [`docs/implementation-plan.md`](docs/implementation-plan.md).

---

## Multi-thread chat support

- Browser sessions use an anonymous `UUIDv4` `session_id` (`X-Session-ID`); no login or email.  
- `POST /api/threads` creates an isolated thread; messages are scoped to that session.  
- Each thread keeps its own `active_scheme_slug` so follow-ups like *"What is its exit load?"* do not bleed across threads.  
- The UI sidebar supports create / switch / delete while in-flight requests continue per thread.

Isolation is covered by `tests/test_multi_thread_isolation.py`.

---

## Known limitations

- **Volatile vs static freshness** — NAV and AUM refresh on the GitHub weekday schedule (`refresh_volatile.py`). Intra-day ticks between runs may lag until the next job. Tier-1 static fields (TER, exit load, SIP mins, etc.) still reflect the last full or opportunistic ingest (`Last updated from sources` on every answer).  
- **Corpus scope** — only the 10 Direct Growth schemes above plus general MF procedures; Regular/IDCW plans and other AMCs are out of scope. Returns, CAGR, XIRR, ratings, and holdings tables are never indexed.  
- **Single citation** — cross-scheme questions are answered one scheme at a time (or via one shared official page).  
- **Review flags** — Quantum Flexi Cap TER and Quantum Multi Asset benchmark remain marked `needs_review` in chunk metadata pending official re-verify.

---

## Deploy (Railway + Vercel)

Production topology and checklist: [`docs/deployment-plan.md`](docs/deployment-plan.md).

| Piece | Platform | Notes |
| :--- | :--- | :--- |
| API | Railway | Root `Dockerfile` builds Chroma from committed `chunks.jsonl` via `python scripts/build_index.py --from-chunks` |
| UI | Vercel | Set Root Directory to `frontend`; bake `VITE_API_BASE_URL` to the Railway HTTPS origin |
| CORS | Railway var | `CORS_ORIGINS` must list the exact Vercel origin(s) |

Config-as-code: `railway.toml`, `frontend/vercel.json`.

## Project layout

```text
backend/app/          FastAPI, guardrails, RAG, thread store
frontend/src/         React + Vite + Tailwind multi-thread UI
data/manifest/        Allowlisted sources + schemes
data/processed/       Normalized schemes, chunks.jsonl
data/chroma_db/       Local vector index
scripts/              Ingest, chunk, index, verify, smoke
tests/                Unit, isolation, and eval_golden_qa
docs/                 Architecture, problem statement, plan, deployment
Dockerfile            Railway backend image
railway.toml          Railway build/healthcheck
frontend/vercel.json  Vercel Vite build settings
```
