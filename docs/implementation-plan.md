# Phase-Wise Implementation Plan: Mutual Fund FAQ Assistant (Facts-Only RAG)

This implementation plan translates [`docs/architecture.md`](./architecture.md) and [`docs/Problem-Statement.md`](./Problem-Statement.md) into **eight sequential, testable build phases (Phase 0 – Phase 7)**. Each phase produces verifiable artifacts and has explicit exit gates so compliance, accuracy, and multi-thread isolation are enforced from the ground up rather than bolted on at the end.

---

## Roadmap Overview

```mermaid
flowchart LR
    P0["Phase 0<br/>Scaffold & Source Manifest"] --> P1["Phase 1<br/>Ingestion & Hybrid Index"]
    P0 --> P2["Phase 2<br/>Guardrails & Validators"]
    P1 & P2 --> P3["Phase 3<br/>Hybrid RAG & Single-Source Gen"]
    P3 --> P4["Phase 4<br/>Multi-Thread FastAPI & Store"]
    P4 --> P5["Phase 5<br/>Minimal Web UI"]
    P5 --> P6["Phase 6<br/>Golden QA Eval & Packaging"]
    P6 --> P7["Phase 7<br/>Daily Volatile Refresh & GitHub Scheduler"]
```

| Phase | Milestone | Primary Directories / Modules | Key Exit Gate |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Foundation & Source Manifest | `backend/`, `frontend/`, `data/manifest/` | 100% allowlisted URLs mapped for all 10 HDFC & Quantum schemes |
| **Phase 1** | Corpus Ingestion & Hybrid Index | `scripts/`, `data/processed/`, `data/chroma_db/` | 80 Tier-1 fact cards + 10 profiles + real procedural chunks indexed with `last_updated` dates |
| **Phase 2** | Guardrails & Output Contract Engine | `backend/app/guardrails/`, `tests/` | 100% pass on PII, advisory refusal, factsheet redirect & `<=3` sentence validator tests |
| **Phase 3** | Hybrid RAG & Single-Source Generator | `backend/app/rag/` | Grounded answers across all 10 schemes with single citation + co-reference resolution |
| **Phase 4** | Multi-Thread API & Ephemeral Store | `backend/app/store/`, `backend/app/api/` | Concurrent threads run without active-scheme bleed or PII persistence |
| **Phase 5** | Minimal Multi-Thread Frontend UI | `frontend/src/` | Welcome screen, 3 starter questions, persistent disclaimer, multi-thread switcher live |
| **Phase 6** | Golden Evaluation, Hardening & README | `tests/eval_golden_qa.py`, `README.md` | Golden QA + adversarial compliance suite passing; deliverables complete |
| **Phase 7** | Daily Volatile Corpus Refresh & GitHub Scheduler | `scripts/refresh_volatile.py`, `.github/workflows/` | All 10 schemes have fresh `nav` (+ other allowlisted daily facts) with `as_of`; weekday CI refresh green |


## Implementation Status (as of 2026-12-06)

Phases **0 – 7 are implemented** in the repo. Phase 7 extends Phase 1 + ops automation; Phases 2–6 were not rebuilt.

| Phase | Status | Evidence |
| :--- | :--- | :--- |
| **Phase 0** | Done | `backend/app/config.py`, `.env.example`, `data/manifest/sources_manifest.json` |
| **Phase 1** | Done (with open review flags) | `chunks.jsonl` includes Tier-1/2 + profiles + procedural/regulatory; Chroma/BM25 indexed; `needs_review` still set on Quantum Flexi Cap TER + Quantum Multi Asset benchmark |
| **Phase 2** | Done | `pii_filter`, `intent_router`, `refusal_templates`, `output_validator` + unit tests |
| **Phase 3** | Done | `scheme_resolver`, `hybrid_retriever`, `generator` (Groq token-budgeted: echo + ≤128 completion), `scripts/smoke_rag_answers.py` |
| **Phase 4** | Done | `thread_store` (aiosqlite + per-thread locks), `main.py` / `routes_threads` / `routes_chat`, `chat_pipeline`; `tests/test_multi_thread_isolation.py` passes |
| **Phase 5** | Done | Vite + React + TS + Tailwind UI: `DisclaimerBanner`, `ThreadSidebar`, `WelcomeScreen`, `ChatWindow`, `MessageBubble`, `api/client.ts` (anon `session_id` + per-thread loading) |
| **Phase 6** | Done | `tests/eval_golden_qa.py` (factual ×10 schemes, procedural, multi-turn, adversarial refusals, privacy audit); root `README.md` packaging |
| **Phase 7** | Done | `nav`/`aum` on `normalized_schemes.json` + volatile fact cards; `scripts/refresh_volatile.py`; `.github/workflows/daily-corpus-refresh.yml` (weekday cron + `workflow_dispatch`); NAV treated as `FACTUAL_SCHEME` |

**Optional follow-up:** resolve Phase 1 `needs_review` flags; optional AMFI NAV cross-check endpoint in the manifest.

---

## Phase 0: Project Scaffolding, Configuration & Source Manifest

### Objective
Establish the monorepo directory structure, local Python/Node toolchains, strict domain allowlists, compliance constants, and the canonical manifest of all 10 mutual fund schemes and official regulatory/procedural sources.

### Tasks

1. **Repository & Environment Setup**
   - Create the directory hierarchy defined in `docs/architecture.md` (`backend/`, `frontend/`, `data/manifest/`, `data/raw/`, `data/processed/`, `scripts/`, `tests/`).
   - Add `.gitignore` (excluding `.env`, `venv/`, `node_modules/`, `data/raw/`, `data/chroma_db/`, `*.sqlite3`, `__pycache__/`).
   - Create `backend/requirements.txt` pinning core packages: `fastapi`, `uvicorn`, `pydantic>=2.0`, `pydantic-settings`, `aiosqlite`, `httpx`, `beautifulsoup4`, `pdfplumber`, `chromadb`, `sentence-transformers` (for local `BAAI/bge-small-en-v1.5` embeddings), `rank-bm25`, `rapidfuzz`, `openai` (Groq OpenAI-compatible client), `pytest`, `pytest-asyncio`.
   - Create `.env.example` documenting LLM settings (`LLM_PROVIDER=groq`, `LLM_MODEL=openai/gpt-oss-120b`, `GROQ_API_KEY`, `GROQ_BASE_URL=https://api.groq.com/openai/v1`), plus `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`, `EMBEDDING_DEVICE=cpu`, `CHROMA_COLLECTION_NAME`, `CHROMA_PERSIST_DIR`, `SQLITE_DB_PATH`, and `LOG_LEVEL`.

2. **Centralized Compliance Configuration (`backend/app/config.py`)**
   - Define immutable constants:
     - `DISCLAIMER_TEXT = "Facts-only. No investment advice."`
     - `MAX_RESPONSE_SENTENCES = 3`
     - `ALLOWED_DOMAINS = {"hdfcfund.com", "www.hdfcfund.com", "quantumamc.com", "www.quantumamc.com", "amfiindia.com", "www.amfiindia.com", "sebi.gov.in", "www.sebi.gov.in", "investor.sebi.gov.in", "mfcentral.com", "www.mfcentral.com", "groww.in"}`
     - `STARTER_QUESTIONS` (3 factual example queries spanning HDFC, Quantum ELSS, and statement downloads).

3. **Canonical Source Manifest (`data/manifest/sources_manifest.json`)**
   - Register all **10 Direct Growth schemes** (5 **HDFC Mutual Fund**, 5 **Quantum Mutual Fund**) with:
     - `scheme_slug`, `scheme_name`, `amc`, `category`, and search `aliases` (e.g., `"hdfc mid cap"`, `"quantum tax saver"`, `"quantum elss"`, `"hdfc silver fof"`).
     - `reference_groww_url` (exact URLs from `docs/Problem-Statement.md`).
     - `official_scheme_url`, `sid_kim_url`, and `factsheet_url` (`hdfcfund.com` / `quantumamc.com`).
   - Register **Procedural & Regulatory Sources**:
     - Statement & capital gains report download guides (Groww official help context / MF Central / CAS official instructions).
     - AMFI & SEBI investor education pages (ELSS 3-year statutory lock-in, SEBI Riskometer classification, mutual fund basics for refusal citations).

### Deliverables & Exit Criteria
- [x] `backend/app/config.py` and `data/manifest/sources_manifest.json` created and schema-validated via Pydantic.
- [x] Zero third-party blog or unauthorized aggregator URLs present in `sources_manifest.json`.

---

## Phase 1: Offline Corpus Ingestion, Hybrid Chunking & Indexing Pipeline

### Objective
Acquire official scheme and procedural documents, normalize numerical/statutory scheme attributes into self-contained **Atomic Fact Cards** plus **Procedural Chunks**, stamp every chunk with `last_updated`, and build the local ChromaDB + BM25 indices.

*Note: Phase 1 and Phase 2 have no code dependencies on each other and can be developed in parallel.*

### Phase 1 Data Research Findings

Audit of `data/processed/normalized_schemes.json` (10 schemes) cross-checked against the raw snapshots in `data/raw/` (`snapshot_metadata.json`, run date `2026-11-29`: 28 targets, **17 succeeded / 11 failed**). These findings drive the chunking strategy in Task 3.

**1. What the processed data contains**
- 10 schemes (5 HDFC, 5 Quantum), all `Direct - Growth`, each with the same 8 attributes (`expense_ratio`, `exit_load`, `min_sip`, `min_lumpsum`, `lock_in_period`, `riskometer`, `benchmark_index`, `investment_objective`) plus `source_url`, `factsheet_url`, `reference_groww_url`, `last_updated` (all `2026-11-29`). **No missing values** in the 80 Tier-1 fields.
- Every field is short: scalar fields are 1–24 words; the longest are the ELSS objective (66 words, ~89 tokens) and the Multi Asset composite benchmark (24 words). **Nothing needs splitting;** the natural unit of retrieval is one fact per scheme.
- All facts were extracted from the **Groww reference page** (`source_url` = Groww for all 10). `factsheet_url` points to pages that **failed** to snapshot (HDFC factsheets/SID: HTTP 403; Quantum factsheets/SID: HTTP 404).

**2. Data characteristics that affect retrieval**

| Observation | Evidence | Chunking implication |
| :--- | :--- | :--- |
| Highly duplicated values across schemes | `riskometer` = `Very High` for 10/10; `min_sip`/`min_lumpsum` only `₹100` (HDFC) or `₹500` (Quantum); benchmark duplicates (BSE 250 SmallCap TRI ×2, BSE 500 TRI ×2) | Every card must embed the full scheme name; retrieval must hard-filter by `scheme_slug` |
| Confusable names | HDFC vs Quantum **Small Cap**; HDFC **Mid Cap** vs **Multi Cap** | Include AMC name + aliases in `embed_text` |
| Heterogeneous `exit_load` wording | `1%/1 year`, `1%/15 days`, `1%/90 days`, `1% / 180 days on units in excess of 10%`, `1% / 365 days on units in excess of 10%`, `Nil` | Keep verbatim + parsed fields; never drop the 10% qualifier; normalize `1 year` = 365 days |
| `lock_in_period` is only non-nil for 1/10 | ELSS = 3 years; raw Groww `lock_in` is empty for the other 9 | Emit explicit "no lock-in" cards so *"lock-in of HDFC Mid Cap?"* has a grounded answer |
| `riskometer` conflict inside the source | Groww `nfo_risk` = `Moderately High` vs current `risk` = `Very High` for HDFC Large/Mid/Small and Quantum ELSS | Use current label; record in `cross_check_notes` |
| Outlier TER | Quantum Flexi Cap `1.76%` vs base `0.47%` (delta 1.29 pp; other 9 schemes delta 0.04–0.25 pp); fund launched `10-Sep-2026`, AUM ~₹67 Cr | Flag `needs_review`; verify on AMC TER disclosure |
| Missing benchmark in source | Quantum Multi Asset: Groww `benchmark = null`; value taken from AMC statutory benchmark; AMC page 404 | Set `provenance`; fix manifest URL (`/hybrid-funds/...` is 404) |
| Date semantics differ | `last_updated` = fetch date (`2026-11-29`); source-stated dates differ (NAV `27-Nov-2026`, TER "as of 29 Nov 2026", portfolio `30-Oct-2026`) | Keep `last_updated` for the footer; add optional per-fact `as_of` |
| Richer raw data not yet in processed JSON | Groww `__NEXT_DATA__ -> mfServerSideData` also has fund manager, launch date, AUM, NAV, stamp duty (0.005%), tax impact text, additional min investment, SIP multiplier, RTA | Tier-2 fact categories (Section 3b); performance fields excluded (Section 3h) |

**3. Source coverage (drives procedural chunking)**

| Source group | Snapshot result | Usable text |
| :--- | :--- | :--- |
| Groww scheme pages (10) | 10/10 `ok` | Yes — structured JSON + 8-question FAQ (generic templates) |
| Quantum AMC scheme pages | 4/5 `ok` (Multi Asset 404) | Mostly marketing + performance tables; ELSS page confirms the 3-year lock-in and 80C text |
| HDFC AMC scheme pages / SID / factsheets | 0/7 (HTTP 403) | None |
| Quantum SID/KIM + factsheets | 0/2 (HTTP 404) | None |
| Groww Help (statements & capital gains) | `ok`, but page is only an **FAQ index of question titles** + site footer (~8K chars, answer bodies absent; a single "Contact Us" help link) | **No procedural content** for statement / capital-gains download |
| MF Central | `ok`, home page marketing copy (~3.7K chars) | No CAS/capital-gains download steps |
| SEBI Investor | `ok`, home page (~1.9K chars) | No MF rules (lock-in/riskometer) content |
| AMFI knowledge centre | HTTP 404 (stale URL) | None |

**Conclusion:** the scheme-fact side of the corpus is complete and clean (80/80 Tier-1 values), but the **procedural/regulatory side is effectively empty** — a `300–500` token windowing pass over the current snapshots would produce a handful of nav/marketing chunks and fail the required *statement / capital-gains download* FAQ category. Phase 1 therefore needs (a) deep-link manifest entries pointing to actual article pages, and (b) heading/Q&A-aware chunking (Task 3g).

### Tasks

1. **Source Acquisition & Snapshotter (`scripts/ingest_sources.py`)**
   - Fetch HTML pages and official AMC SID/KIM/Factsheet PDFs listed in `sources_manifest.json` using `httpx` (with polite retry/backoff and User-Agent headers; fallback to `Playwright` if dynamic rendering is needed for specific pages).
   - Record fetch metadata (`fetched_at` ISO date `YYYY-MM-DD`, HTTP status, SHA-256 content hash, canonical `source_url`) alongside raw snapshots in `data/raw/`.
   - Reject any redirect that lands outside `ALLOWED_DOMAINS`, **and treat redirects to `NotFound404` / error pages as failures** (Quantum URLs return 404 after a redirect; the snapshot already records `ok: false`).
   - **Close the procedural-source gap found in research:** replace home-page entries with deep links to actual article pages (Groww help articles for statements/capital gains/redemption, MF Central CAS/capital-gains guide, correct AMFI & SEBI pages for ELSS lock-in / riskometer / TER / exit load); fix the 404 URLs (AMFI knowledge centre, Quantum Multi Asset `/hybrid-funds/...`, Quantum SID/KIM & factsheets); retry HDFC AMC pages through `Playwright` (httpx gets 403). Re-snapshot and require `ok: true` for at least one procedural source per FAQ topic.

2. **Structured Extraction & Normalization (`scripts/build_index.py`)**
   - Parse HTML tables/sections (`BeautifulSoup4`) and PDF disclosures (`pdfplumber`) to extract core facts per scheme:
     - `expense_ratio` (Direct Plan TER)
     - `exit_load` (exact percentage and holding-period condition, or Nil)
     - `min_sip` and `min_lumpsum`
     - `lock_in_period` (explicitly `3 years` for Quantum ELSS Tax Saver Fund; `Nil / No lock-in` for open-ended non-ELSS schemes)
     - `riskometer` (e.g., `Very High`, `High`, etc., per SEBI Riskometer)
     - `benchmark_index` (exact TRI index name)
     - `investment_objective` & `category`
   - Cross-check extracted fields so Direct Growth plan figures are never confused with Regular Plan or IDCW figures.
   - Output `data/processed/normalized_schemes.json` (already generated for the 10 schemes); extend it with Tier-2 fields (`fund_manager`, `launch_date`, `stamp_duty`, `tax_impact`, `min_additional_investment`, `sip_multiplier`, `aum` + `as_of`), parsed `exit_load_pct/days/condition`, `base_expense_ratio`, and `cross_check_notes` for the `nfo_risk` conflicts and the Quantum Flexi Cap TER outlier. Prefer Groww's embedded `__NEXT_DATA__` JSON over scraped HTML text.

3. **Schema-Driven Hybrid Chunker (`scripts/build_chunks.py` -> `data/processed/chunks.jsonl`)** — strategy derived from the data research in [Phase 1 Data Research Findings](#phase-1-data-research-findings) above. Fixed-size token windows are **not** used for scheme data; chunk boundaries follow the data schema.

   **3a. Chunk families**

   | `doc_type` | Source | Granularity | Count (current corpus) | Approx. size |
   | :--- | :--- | :--- | :--- | :--- |
   | `scheme_fact` | `normalized_schemes.json` (Tier 1) | 1 chunk per (scheme, `fact_category`) | 8 × 10 = **80** | 20–90 tokens |
   | `scheme_fact` | Raw Groww `mfServerSideData` (Tier 2, optional enrichment) | 1 chunk per (scheme, `fact_category`) | ~4–5 × 10 = **~45** | 20–60 tokens |
   | `scheme_profile` | Join of all Tier 1 fields per scheme (parent chunk) | 1 per scheme | **10** | 200–300 tokens |
   | `procedural` | Statement / CAS / capital-gains / redemption guides | 1 per Q&A or per complete numbered procedure | **>= 6** (target 10–20) | 80–350 tokens |
   | `regulatory` | AMFI / SEBI (ELSS lock-in, riskometer, TER, exit load) | 1 per heading section | **>= 4** | 80–350 tokens |

   **3b. Tier-1 fact categories (`fact_category`, mandatory for every scheme):** `expense_ratio`, `exit_load`, `min_sip`, `min_lumpsum`, `lock_in_period`, `riskometer`, `benchmark_index`, `investment_objective`.
   **Tier-2 (optional, enrich only when value is present):** `fund_manager`, `launch_date`, `stamp_duty`, `tax_impact`, `min_additional_investment` (+ `sip_multiplier`), `aum` (volatile, always carries `as_of`). **`nav` was deferred in Phase 1** (daily staleness under a one-shot snapshot); **Phase 7** adds NAV (and scheduled refresh of other allowlisted volatile fields) via GitHub Actions — still excluding returns/ratings/holdings tables (see §3h and Phase 7 include/exclude table).

   **3c. Atomic Fact Card rules** — each card is a self-contained 1–2 sentence statement:
   - **Always repeat the full scheme name + plan** in the text (e.g., *"The expense ratio of HDFC Small Cap Fund Direct Growth (Direct - Growth plan) is 0.79%."*). Research shows duplicated values across schemes (`BSE 250 SmallCap Total Return Index` for HDFC + Quantum Small Cap; `BSE 500 Total Return Index` for Quantum Flexi Cap + ELSS; all 10 schemes are `Very High` risk; `₹100`/`₹500` min SIP only differs by AMC), so a card that omits the scheme name is indistinguishable in both dense and BM25 retrieval.
   - **Two text fields per chunk:** `text` (canonical answer sentence, passed to the LLM) and `embed_text` (`text` + AMC name + aliases + fact synonyms, e.g., `TER, total expense ratio, annual charges` / `SIP minimum, ₹ and Rs` / `lock in, lockin`). Only `embed_text` is embedded and BM25-tokenized; `text` is shown to the generator.
   - **Verbatim-preserving, never summarising:** `investment_objective` is stored verbatim (ELSS objective is ~89 tokens; even the longest card stays well under 100 tokens, so no splitting) — do not "fix" source typos (e.g., *"un the BSE 200 Index"*).
   - **Do not split any single fact card;** no overlap is applied to fact cards (overlap would duplicate numbers and create conflicting-value risk).

   **3d. Field-specific normalization & guard rules (discovered in research)**
   - **`exit_load` — keep qualifier + store parsed fields.** Quantum Small Cap / Flexi Cap / Ethical carry *"units in excess of 10% of the investment… 1%… within 180/365 days"*; HDFC schemes have plain *"1% within 1 year / 15 days"*; Multi Asset *"90 days"*; ELSS is `Nil`. The 10%-free-units qualifier must never be dropped. Store `exit_load_raw` (verbatim), plus parsed `exit_load_pct`, `exit_load_days` (normalize *"1 year"* = `365`), and `exit_load_condition` (`"units in excess of 10% of investment"` | `"all units"` | `null`). The card text must use the verbatim wording. For ELSS: *"Quantum ELSS Tax Saver Fund Direct Growth has no exit load; units carry a 3-year statutory lock-in."*
   - **`lock_in_period` — always an explicit statement,** never an empty chunk: `3 years (statutory ELSS lock-in)` for ELSS, `Nil (No lock-in period)` for the other 9 (raw Groww `lock_in` is `{years: null,…}` for those; do not skip).
   - **`riskometer` source-of-truth rule:** use the current risk label (`return_stats[0].risk` -> `Very High`), **not** `nfo_risk`. `nfo_risk` is a stale launch-time label and disagrees for 4 of 10 schemes (HDFC Large/Mid/Small Cap and Quantum ELSS show `Moderately High`). Add a `cross_check_notes` entry for each of the 4.
   - **`expense_ratio` sanity validator:** Direct total TER minus `base_expense_ratio` must fall in `[0.00, 0.50]` pp (9 of 10 schemes fall in 0.04–0.25). **Quantum Flexi Cap shows 1.76% vs base 0.47% (delta 1.29)** — flag `needs_review=true` in the chunk metadata and `cross_check_notes`, and verify against the Quantum official page / TER disclosure before indexing. Cards always state the value as published by the source, with `as_of` date.
   - **`benchmark_index` provenance:** Quantum Multi Asset Allocation has no Groww benchmark (`benchmark = null`); the processed value (a 4-index composite, ~24 words) came from the AMC statutory Tier-1 benchmark, but the AMC page for that scheme returned 404 (wrong path `/hybrid-funds/...`). Chunk metadata must set `provenance="amc_statutory"` and cite a URL that was actually fetched; fix the manifest URL and re-snapshot. Never cite a page that is not in `data/raw/`.
   - **Direct vs Regular / IDCW isolation:** reject extracted values from Regular-plan or IDCW tables; Quantum official pages show Direct and Regular columns side by side (performance and TER), so parse by the `Direct` column header only.
   - **Number & currency normalization:** keep source formatting (`0.73%`, `₹100`) in `text`; add `Rs`/`INR`/`rupees` and `percent` variants only to `embed_text`.

   **3e. Metadata schema (every chunk)**
   `chunk_id` (deterministic: `{scheme_slug|source_id}:{fact_category|section_slug}:{sha1(text)[:8]}`), `doc_type`, `amc`, `scheme_slug`, `scheme_name`, `plan_type`, `category`, `fact_category`, `text`, `embed_text`, `source_url` (the page the value was **actually extracted from**), `source_authority` (`amc` | `groww` | `amfi` | `sebi` | `mfcentral`), `provenance`, `factsheet_url`, `reference_groww_url`, `last_updated` (snapshot fetch date, `YYYY-MM-DD`, used for the answer footer), `as_of` (source-stated data date, e.g., TER/AUM/NAV date; optional), `volatile` (bool), `needs_review` (bool), `content_sha256` (snapshot hash).
   - `factsheet_url` is a **pointer used only by the factsheet-redirect handler**, never a retrieval `source_url`: all HDFC AMC pages and both factsheet pages returned 403/404 during snapshotting and have no indexed content.
   - **Source priority for `source_url`:** AMC official page (when snapshot is `ok`) > Groww reference page. Today only 4 of 5 Quantum schemes have an `ok` AMC snapshot; 0 of 5 HDFC do (HTTP 403), so HDFC facts cite the Groww reference URL. Retry HDFC through `Playwright` in `ingest_sources.py`; if it succeeds, re-run the chunker and promote AMC URLs.

   **3f. `scheme_profile` parent chunks (multi-attribute questions)**
   - One compact record per scheme combining all Tier-1 facts as labelled lines (`Expense ratio: …`, `Exit load: …`, …). Retrieved only when the query names 2+ fact categories or is generic (*"tell me about HDFC Mid Cap"*). Shares `source_url` with its fact cards so single-source consolidation (Phase 3) is unaffected. Fact cards rank first for single-attribute queries via the `fact_category` boost.

   **3g. Procedural & Regulatory chunking (heading/Q&A-aware, not fixed windows)**
   - **Boilerplate stripping before chunking:** remove `script/style/nav/footer`, trending-stock tickers, app-download blocks. In the Groww help snapshot, ~80%+ of the ~8K characters are footer/ticker links.
   - **Boundaries = headings and Q&A pairs;** one Q&A or one complete numbered procedure per chunk, steps never split mid-list. Target `80–350` tokens. Only if a section exceeds `350` tokens, split at step/paragraph boundaries with a **one-step/one-paragraph overlap** (not a blind 50-token overlap). The section heading is prepended to every chunk (`"{page_title} > {heading}: …"`).
   - **Scheme-agnostic procedural chunks use `scheme_slug = "*"`** so they are retrievable for any thread without scheme filtering and are never boosted by a wrong active scheme.
   - **Deduplicate generic per-scheme Groww FAQs:** the 8 FAQ Q&As on each scheme page (*How to invest*, *How to redeem*, *SIP vs Lump sum*) are identical templates with the scheme name substituted. Keep **one** instance each (`scheme_slug="*"`); do not create 10 near-duplicates that would flood top-k. The FAQ answers for TER, AUM, NAV are redundant with fact cards (drop).
   - **Quality gate:** discard any chunk `< 40` tokens or where > 50% of tokens are navigation words; log discards in `data/processed/chunk_report.json`.

   **3h. Hard exclusions (compliance — never chunked or indexed)**
   - Groww page JSON/FAQ fields that are performance/advisory in nature: `return_stats`, `stats` (fund return / category average / rank), `analysis` (pros/cons such as *"Consistently lower annualised returns than category average"*), `groww_rating`, `peerComparison`, `holdings`, `sip_return`, `simple_return`, `meta_desc` (contains 3-year return), and the FAQ *"What kind of returns does … provide?"*.
   - Quantum AMC page **performance tables** (SIP/lumpsum value tables, CAGR vs benchmark, rolling returns, FD comparison) and the "5 Reasons to invest" marketing copy.
   - Anything that would let the generator quote or compute returns or imply a recommendation (these queries are routed to the factsheet-redirect/refusal handlers in Phase 2).

   **3i. Expected corpus size & retrieval parameters**
   - ~150–180 chunks total (80 Tier-1 + ~45 Tier-2 + 10 profiles + ~10–30 procedural/regulatory). This is small enough to hold entirely in memory; use `top_k = 6` dense + `top_k = 6` BM25 -> RRF -> max 3 chunks to the generator (all from one `source_url`). No re-ranker needed.

4. **Embedding Pipeline, Index Builder & Corpus Auditor (`backend/app/rag/embeddings.py`, `scripts/build_index.py`, `scripts/verify_corpus.py`)**
   - **Embedding Model (`BAAI/bge-small-en-v1.5`, local via `sentence-transformers`)**:
     - Specs: `384`-dimensional vectors, `512`-token max sequence length (fits every chunk without truncation), `normalize_embeddings=True`, runs locally on CPU (`EMBEDDING_DEVICE=cpu`, ~133 MB cached locally, zero external embedding API dependency).
     - Implement a single shared wrapper `backend/app/rag/embeddings.py` used by both offline indexing and Phase 3 query retrieval:
       - `embed_documents(texts)` encodes each chunk's `embed_text` **without** any instruction prefix and L2-normalizes the vectors.
       - `embed_query(query)` prepends the BGE v1.5 retrieval instruction (`"Represent this sentence for searching relevant passages: "`) before encoding and L2-normalizes the vector.
   - **ChromaDB Index (`data/chroma_db/`)**:
     - Create/load collection `mf_faq_chunks` with explicit metadata `{"hnsw:space": "cosine", "embedding_model": "BAAI/bge-small-en-v1.5", "embedding_dimension": 384}` (ChromaDB defaults to L2 distance and `all-MiniLM-L6-v2` if unspecified — always pass precomputed `BAAI/bge-small-en-v1.5` vectors and cosine space).
     - Upsert chunks (`documents` = `text`, `embeddings` = `embed_documents(embed_text)`, `metadatas` = chunk metadata) using deterministic `chunk_id` keys.
   - Serialize tokenized corpus artifacts (or build on startup from `chunks.jsonl`) for **`rank-bm25`** lexical retrieval over `embed_text`.
   - Implement `scripts/verify_corpus.py` to assert that every one of the 10 schemes has non-empty chunks for all required FAQ categories (`expense_ratio`, `exit_load`, `min_sip`, `min_lumpsum`, `lock_in_period`, `riskometer`, `benchmark_index`, `investment_objective`, plus a `scheme_profile`) and valid `YYYY-MM-DD` `last_updated` dates. Additional chunk-level checks:
     - Every `scheme_fact` `text` contains its own `scheme_name`; chunk count is exactly `8 × 10 = 80` Tier-1 cards, 10 profiles.
     - Every `source_url` exists in `data/raw/` snapshots with `ok: true` and its domain is in `ALLOWED_DOMAINS` (no citation to un-fetched pages; `factsheet_url` is never a chunk `source_url`).
     - No chunk text matches excluded-content patterns (`return`, `CAGR`, `XIRR`, `rank`, `rating`, `outperform`) except in legitimate fact wording (e.g., "Total Return Index").
     - TER validator (`TER - base_TER` in `[0, 0.5]`) passes or the chunk is explicitly `needs_review`; no `needs_review` chunk may ship without a documented resolution.
     - Procedural coverage: at least one non-boilerplate chunk each for *account statement download*, *capital gains report download*, *CAS download*, *ELSS lock-in*, *riskometer*.
     - No duplicate `chunk_id`; no two chunks with identical `text` except intentional `scheme_slug="*"` dedupe.
     - Embedding & index integrity: every chunk's `embed_text` fits within `512` tokens (`BAAI/bge-small-en-v1.5` max sequence length), and ChromaDB collection metadata matches `embedding_model == "BAAI/bge-small-en-v1.5"`, `embedding_dimension == 384`, and `hnsw:space == "cosine"`.
     - Emits `data/processed/chunk_report.json` (counts by `doc_type`/`fact_category`, token min/avg/max, discarded chunks).

### Deliverables & Exit Criteria
- [x] `python scripts/verify_corpus.py` exits with code `0`, confirming 10/10 scheme coverage and 100% allowlisted URLs.
- [x] `data/processed/chunks.jsonl` (**150** chunks) and `data/chroma_db/` generated cleanly and reproducibly.
- [x] Procedural/regulatory sources re-snapshotted so statement / capital-gains download FAQs are answerable (6 procedural + 4 regulatory chunks present).
- [x] Quantum Flexi Cap TER (1.76%) and Quantum Multi Asset benchmark remain `needs_review` with documented caveats in chunk metadata / `cross_check_notes` (official re-verify still recommended before production).

---

## Phase 2: Defense-in-Depth Guardrails & Output Contract Engine

### Objective
Build and unit-test all three compliance stages (`PII Gate`, `Intent Router + Refusal/Factsheet Handlers`, `Output Contract Validator`) before connecting LLM generation.

### Tasks

1. **Stage 1: Zero-Persistence PII Filter (`backend/app/guardrails/pii_filter.py`)**
   - Implement deterministic detectors for:
     - **PAN**: `\b[A-Z]{5}[0-9]{4}[A-Z]\b` (case-insensitive check with context validation)
     - **Aadhaar / VID**: 12-digit / 16-digit Aadhaar formatting patterns
     - **Email**: RFC-5322 email pattern
     - **Phone Numbers**: Indian mobile (`(?:\+91[\-\s]?)?[6-9]\d{9}`) and international formats
     - **OTP & Account / Folio Numbers**: Trigger keywords (`otp`, `folio`, `account`, `a/c`, `bank`, `demat`) paired with 4–18 digit numbers, plus standalone long numeric account sequences.
   - Return a structured `PIICheckResult(blocked: bool, pii_types: list[str], safe_response: ValidatedResponse | None)` without including the matched raw substring anywhere in exceptions or logs.

2. **Stage 2: Intent & Compliance Router (`backend/app/guardrails/intent_router.py`)**
   - Implement a two-tier classifier returning one of five enum values (`FACTUAL_SCHEME`, `PROCEDURAL_OPS`, `PERFORMANCE_RETURNS`, `ADVISORY_OR_OPINION`, `OUT_OF_SCOPE`):
     - **Tier A (Fast Deterministic Rules)**: Catches explicit advisory cues (*"should i invest"*, *"which fund is better"*, *"best mutual fund"*, *"recommend"*, *"good time to buy"*), performance/return queries (*"1 year return"*, *"3y cagr"*, *"xirr"*, *"calculate sip return"*, *"past performance"*, *"compare returns"*), and unlisted competitor AMC names (*"SBI"*, *"ICICI"*, *"Axis"*, *"Nippon"*, *"Parag Parikh"*).
     - **Tier B (Structured LLM Classifier, `temperature=0.0`, `max_tokens=32`)**: Handles nuanced/indirect phrasing (e.g., *"I have ₹50,000 for 2 years, will Quantum Small Cap suit my goal?"* -> `ADVISORY_OR_OPINION`). Prompt kept tiny so rare Tier-B calls stay within the shared Groq 8K TPM budget (see Phase 3 Task 3).

3. **Deterministic Refusal & Factsheet Redirect Templates (`backend/app/guardrails/refusal_templates.py`)**
   - **Advisory Refusal**: Polite, neutral 2-sentence response stating the assistant provides facts-only mutual fund information and cannot offer investment advice or scheme comparisons, paired with **1 official AMFI or SEBI investor education link** + `Last updated from sources: <date>`.
   - **Performance / Return Redirect**: Neutral 2-sentence response stating the assistant does not compute returns or compare performance, providing **only the official AMC factsheet URL** (`hdfcfund.com` or `quantumamc.com` based on resolved scheme/AMC, or AMFI NAV/performance portal if no scheme was specified) + `Last updated from sources: <date>`.
   - **Out-of-Scope Notice**: Polite 2-sentence explanation listing coverage (the 10 HDFC & Quantum schemes and general MF procedures) + 1 official AMFI link + footer.

4. **Stage 3: Output Contract Validator (`backend/app/guardrails/output_validator.py`)**
   - **Finance-Safe Sentence Splitter**: Count sentences accurately without splitting on decimals (`0.75%`, `Rs. 500`, `1.00%`), abbreviations (`Mr.`, `Ltd.`, `No.`, `e.g.`, `i.e.`), or URLs. Enforce `1 <= sentence_count <= 3` (auto-compacting or truncating cleanly if an LLM draft produces 4 sentences).
   - **Single Allowlisted Citation Enforcer**: Strip any hallucinated inline links from body text, attach **exactly one** verified `source_url` from the selected corpus record/template, and verify its domain is in `ALLOWED_DOMAINS`.
   - **Deterministic Footer Formatter**: Append `Last updated from sources: <YYYY-MM-DD>` from chunk/manifest metadata.
   - **Post-Gen Compliance Scan**: Reject and fall back to safe refusal if generated text contains advisory directives (*"you should buy"*, *"we recommend"*) or unauthorized return percentages.

### Deliverables & Exit Criteria
- [x] `pytest tests/test_pii_filter.py` passes (covering PAN, Aadhaar, folio/account numbers, OTPs, emails, phone numbers, plus false-positive checks so `"Rs 500 SIP"` or `"3 year lock-in"` are **not** falsely flagged as PII).
- [x] `pytest tests/test_intent_and_refusals.py` and `pytest tests/test_output_validator.py` pass 100%.

---

## Phase 3: Hybrid RAG Engine & Single-Source Grounded Generation

### Objective
Connect entity/co-reference resolution, hybrid search (`ChromaDB` + `BM25`), single-source selection, and `temperature=0.0` grounded LLM generation.

### Phase 3 Embedding & Corpus Findings (verified against `data/`)

Audit of the live Phase 1 artifacts (`chunks.jsonl` = **150**, Chroma `mf_faq_chunks` = **150**, `bm25_corpus.json` aligned, `chunk_report.json` `ok: true`) plus `scripts/verify_embeddings.py` (**6/6 PASS**) and hybrid probes. These findings refine Task 2; the high-level hybrid design stays.

**1. Embeddings are healthy — do not change the model or encode contract**
- Model/index: `BAAI/bge-small-en-v1.5`, **384**-dim, L2-normalized, Chroma `hnsw:space=cosine`, collection metadata matches runtime settings.
- Encode contract works: docs via `embed_documents(embed_text)` (no prefix); queries via `embed_query()` with `"Represent this sentence for searching relevant passages: "`.
- Dense quality is strong when `scheme_slug` is known: expense/exit/SIP/lock-in/riskometer/benchmark probes all rank the correct atomic card `#1` (cosine ~0.87–0.93). Related vs unrelated query cosine on a TER card: **0.81 vs 0.58**.
- Corpus shape: 130 `scheme_fact` + 10 `scheme_profile` + 6 `procedural` + 4 `regulatory`; `embed_text` adds ~180 chars of aliases/synonyms on average; BM25 tokenizes that same `embed_text`. **144/150** chunks cite Groww; procedural/regulatory are the only multi-URL surface.

**2. Retrieval strategy gaps exposed by the live index (must fix in Phase 3)**

| Failure mode | Evidence | Strategy change |
| :--- | :--- | :--- |
| **Single-source score = sum of all URL members** | Capital-gains query: dense+BM25 top-3 are MF Central / Groww Help, but 3 weaker Groww scheme-FAQ chunks (`how_to_redeem` / `how_to_invest` / `sip_vs_lumpsum`) share `source_url=…/hdfc-mid-cap-…`; group **sum** 0.092 > MF Central 0.065 → wrong citation | Score a source by **max member fused score** (authority as tie-break), not sum of all hits |
| **No procedural `fact_category` detection** | `"How do I download capital gains?"` → `detect_fact_categories=[]` (unit test currently expects `[]`); no boost for `capital_gains_report` / `cas_statement` / `account_statement` | Extend keyword → category map for procedural/regulatory topics |
| **`scheme_profile` missing from top-k on overview** | `"Tell me about Quantum Small Cap…"` dense+BM25 top-6 are Tier-1/2 atomic cards only; profile never enters the RRF pool, so the multi-attr boost cannot fire | On multi-attr / overview intent, **force-inject** that scheme's `scheme_profile` chunk before consolidation |
| **Dense/BM25 disagreement on paraphrases** | `"charges to leave the fund early"`: dense ranks `exit_load` #1/#2; BM25 ranks `expense_ratio` / redeem FAQs; no keyword hit → expense card can win after fusion | Add exit-load paraphrase cues; when channels disagree, prefer the dense top hit if its similarity margin is clear |
| **Groww FAQ `source_url` pollution** | Deduped `scheme_slug="*"` FAQs still cite the HDFC Mid Cap Groww page (Phase 1 dedupe artifact), so they drag that URL into procedural contests | Prefer fixing consolidation (max-score); optionally re-point those chunks' `source_url` to a Groww Help URL in a follow-up rechunk |

**3. What still holds from the original Phase 3 design**
- Hybrid dense + BM25 + RRF with `top_k=6` each → max 3 context chunks is right for a 150-chunk corpus (no cross-encoder needed).
- Hard `scheme_slug` filter **must** include `scheme_slug="*"` so procedural/regulatory remain visible inside a scheme-scoped thread.
- Atomic fact cards + `fact_category` boost remain the primary path for single-attribute scheme FAQs (already verified by dense probes).

### Tasks

1. **Scheme Entity & Co-Reference Resolver (`backend/app/rag/scheme_resolver.py`)**
   - Match user queries against canonical scheme names and aliases from `sources_manifest.json` using `rapidfuzz` + token overlap.
   - Distinguish tricky intra-AMC pairs cleanly (e.g., *HDFC Small Cap* vs. *Quantum Small Cap*; *HDFC Mid Cap* vs. *HDFC Multi Cap*).
   - If the current query uses pronouns or implicit references (*"What is its exit load?"*, *"And benchmark?"*) and no new scheme is named, inject `active_scheme_slug` from the current `thread_id`'s state to produce a standalone retrieval query.
   - If a user asks about *"Small Cap Fund"* ambiguously without specifying HDFC or Quantum and no `active_scheme_slug` exists in the thread, return a concise clarification prompt (still respecting the response contract).

2. **Hybrid Retriever & Single-Source Consolidator (`backend/app/rag/hybrid_retriever.py`)** — updated from embedding/corpus findings above.
   - On startup, assert that ChromaDB collection `mf_faq_chunks` metadata matches runtime `Settings.embedding_model` (`BAAI/bge-small-en-v1.5`, `384`-dim, `cosine`) to prevent silent vector-space mismatch. Also assert BM25 corpus `embedding_model` matches.
   - Run **Dense Vector Search** (encode query via `embed_query()` with the BGE v1.5 query instruction prefix, query ChromaDB `top_k=6`) and **BM25 Lexical Search** (`top_k=6`) in parallel.
   - **Scheme filter (both channels):** when a `scheme_slug` is resolved, hard-filter to `{resolved_slug, "*"}` so scheme facts stay scoped while procedural/regulatory (`scheme_slug="*"`) remain retrievable. When no scheme is resolved (pure procedural), leave the filter open.
   - Combine rankings via **Reciprocal Rank Fusion (RRF, `k=60`)**.
   - **Category detection + boosts (scheme and procedural):**
     - Scheme: `"expense ratio"` / `"ter"` → `expense_ratio`; `"exit load"` / leave-early paraphrases → `exit_load`; SIP / lumpsum / lock-in / riskometer / benchmark / objective / AUM / etc.
     - Procedural/regulatory: `"capital gains"` → `capital_gains_report`; `"CAS"` / `"consolidated account statement"` → `cas_statement`; `"account statement"` / `"holding statement"` → `account_statement`; `"how to redeem"` → `how_to_redeem`; `"how to invest"` → `how_to_invest`; generic ELSS lock-in wording → prefer `elss_lock_in` / `lock_in_period`.
     - Apply `+FACT_CATEGORY_BOOST` when `chunk.fact_category` matches; for single-attribute queries, apply a small **scheme_profile penalty** so profiles do not outrank atomic cards.
   - **Overview / multi-attr injection:** if the query matches overview cues (*"tell me about"*, *"overview"*, *"key facts"*) or ≥2 fact categories, **force-include** the resolved scheme's `scheme_profile` chunk in the candidate pool (even if it was outside dense/BM25 top-6) and boost it.
   - **Channel-disagreement guard:** if dense rank-1 is a scheme/regulatory fact card and BM25 rank-1 is a different category with only weak lexical overlap, keep/boost the dense winner (covers paraphrases like *"charges to leave the fund early"* → `exit_load`).
   - **Single-Source Consolidation (revised):**
     - Group fused candidates by `source_url`.
     - Rank groups by **`max(member.fused_score)`** first, then `source_authority` order (`amc` > `amfi` > `sebi` > `mfcentral` > `groww`), not by summing every member (summing lets many weak Groww FAQ hits on one scheme URL beat fewer strong MF Central hits).
     - Drop the winning group if its max score is below `MIN_SOURCE_SCORE`; otherwise pass up to **3** chunks from that URL (highest fused scores) plus its `last_updated` to the generator.

3. **Grounded LLM Generator (`backend/app/rag/generator.py`)** — implemented (token-budgeted for Groq)
   - Configure the default LLM client for **Groq** `openai/gpt-oss-120b` over the OpenAI-compatible endpoint (`GROQ_BASE_URL=https://api.groq.com/openai/v1`, `temperature=0.0`).
   - **Groq free-tier budget (hard constraints on every call):**

     | Limit | Cap | Design implication |
     | :--- | ---: | :--- |
     | Requests / minute | **30** | Prefer **0 LLM calls** on common paths; at most **1** generation call per turn (intent Tier-B is rare + capped separately) |
     | Requests / day | **1 000** | Deterministic short-circuits for empty retrieval and single-attribute fact cards |
     | Tokens / minute | **8 000** | Target **≤ ~450 tokens** reserved per generation call (prompt + `max_tokens`) so TPM stays under ~15 gen/min |
     | Tokens / day | **200 000** | Keep prompts short; never send unused sibling chunks; keep completion cap tight |

   - **Token-tight call contract:**
     - `GENERATOR_MAX_TOKENS = 128` (≤3 short factual sentences; was 256 — wasteful against 8K TPM).
     - Compact system prompt (**≤ ~100 tokens**): answer only from CONTEXT; ≤3 sentences; no advice/returns/URLs/footers; if missing, say so in 1–2 sentences.
     - **Context selection before the call:** when `detected_fact_categories` is a single attribute and a matching `scheme_fact` / procedural card is present, send **only matching cards** (drop unrelated siblings from the consolidator’s top-3). Hard-cap context to `MAX_CONTEXT_CHARS` (~300 tokens) with trailing truncation.
     - Compact context headers (`[1] expense_ratio` style) — no redundant scheme/doc_type noise when already implied.
   - **Zero-token short-circuits (no Groq request):**
     - Empty retrieval → deterministic “not in corpus” body.
     - **Fact-card echo:** single-attribute query + top selected chunk is a matching atomic `scheme_fact` (or single procedural card that fully answers) → use the card `text` as the draft and skip the LLM (numbers stay grounded; saves RPM + TPM + TPD).
     - LLM failures → advisory-refusal template.
   - Shared-quota note: intent Tier-B (`intent_router`) must also use a **tiny** prompt + `CLASSIFIER_MAX_TOKENS=32` so a rare classifier call cannot blow the 8K TPM window.
   - Injectable `complete(system, user, temperature, max_tokens)` for unit tests (`tests/test_generator.py`); live smoke via `scripts/smoke_rag_answers.py`.
   - Pass raw draft + consolidator `source_url` / `last_updated` into `output_validator.py` (Stage 3).

### Deliverables & Exit Criteria
- [x] CLI/unit smoke script queries all 7 required FAQ categories (expense ratio, exit load, min SIP, ELSS lock-in, riskometer, benchmark, statement/capital gains download) and outputs compliant `<=3` sentence answers with 1 valid citation and exact `Last updated from sources: <date>` footer (`scripts/smoke_rag_answers.py`, 7/7 live).
- [x] Retrieval regression probes (no LLM required) pass via `tests/test_hybrid_retriever.py`:
  - Capital-gains / CAS / account-statement queries consolidate to **MF Central or Groww Help**, never the HDFC Mid Cap scheme page FAQ trio.
  - `"Tell me about <scheme>"` includes that scheme's `scheme_profile` in the context set.
  - Paraphrase exit-load query (*"charges to leave… early"*) with a resolved scheme returns the scheme `exit_load` card as the top context chunk.
  - Scheme-scoped queries still return the correct Tier-1 atomic card `#1` (matches `verify_embeddings.py` behavior).

---

## Phase 4: Multi-Thread Backend API & Session-Scoped Persistence

### Objective
Expose the RAG and guardrail pipeline over async FastAPI endpoints supporting multiple simultaneous, independent conversation threads per anonymous browser session.

### Tasks

1. **Async SQLite Thread Store (`backend/app/store/thread_store.py`)**
   - Create `aiosqlite` tables initialized on startup:
     - `threads(thread_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, title TEXT NOT NULL, active_scheme_slug TEXT, active_amc TEXT, created_at TEXT, updated_at TEXT)`
     - `messages(message_id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, role TEXT NOT NULL, body TEXT NOT NULL, citation_url TEXT, citation_label TEXT, last_updated TEXT, response_type TEXT, created_at TEXT)`
   - Maintain a per-`thread_id` `asyncio.Lock` dictionary so messages within the *same* thread serialize cleanly while requests across *different* threads execute concurrently without blocking each other.

2. **REST API Endpoints (`backend/app/api/routes_threads.py`, `routes_chat.py`, `main.py`)**
   - Validate anonymous `X-Session-ID` header (UUIDv4 format) on thread endpoints—no email, phone, or login ever requested.
   - Implement endpoints:
     - `GET /api/health` — Returns service health, corpus chunk count, and corpus snapshot date.
     - `GET /api/meta` — Returns `disclaimer`, `welcome_message`, `starter_questions` (3 items), and list of 10 supported schemes.
     - `POST /api/threads` — Creates a new isolated thread for `X-Session-ID`.
     - `GET /api/threads` — Lists threads for `X-Session-ID` ordered by `updated_at DESC`.
     - `GET /api/threads/{thread_id}` — Returns full message list and metadata for a thread (scoped to `X-Session-ID`).
     - `POST /api/threads/{thread_id}/messages` — Runs **Stage 1 PII Gate first** (if PII detected, returns privacy notice with HTTP 200 and `response_type="pii_blocked"` **without writing the raw input to SQLite or logs**); otherwise resolves thread context, routes intent, generates/validates response, updates `active_scheme_slug` (and auto-generates thread title on first clean turn), persists clean turn, and returns structured JSON.
     - `DELETE /api/threads/{thread_id}` — Removes thread and associated messages.
   - Configure CORS and safe request logging middleware (never logging request bodies raw before `pii_filter`).

### Deliverables & Exit Criteria
- [x] `pytest tests/test_multi_thread_isolation.py` passes:
  - Thread A asks about *HDFC Mid Cap Fund*, Thread B concurrently asks about *Quantum ELSS Tax Saver Fund*, then Thread A asks *"What is its exit load?"* and Thread B asks *"What is its lock-in period?"* — both resolve to their own thread's scheme with zero cross-contamination.
  - Submitting PAN/Aadhaar/phone in Thread C leaves `0` rows containing that input in SQLite.

---

## Phase 5: Minimal Compliant Frontend UI

### Objective
Build a clean, minimal, responsive web interface meeting every UI requirement in `docs/Problem-Statement.md` and `docs/architecture.md`, wired to simultaneous multi-thread chat.

### Tasks

1. **Frontend Scaffold & API Client (`frontend/`)**
   - Initialize Vite + React + TypeScript + Tailwind CSS.
   - Build `frontend/src/api/client.ts`:
     - Generate and persist a random `UUIDv4` `session_id` in `localStorage` (`mf_faq_anon_session_id`).
     - Support independent per-thread `isLoadingByThreadId` map so a user can submit a question in Thread 1, switch immediately to Thread 2, and ask another question simultaneously.

2. **Core UI Components (`frontend/src/components/`)**
   - **`DisclaimerBanner.tsx`**: High-contrast, always-visible header bar displaying **`Facts-only. No investment advice.`** plus a compact reminder directly beneath the message input box.
   - **`ThreadSidebar.tsx`**: `+ New Chat` button, scrollable list of active threads with active-thread highlight, in-flight spinner indicator for background threads, and single-click thread deletion (responsive drawer on mobile).
   - **`WelcomeScreen.tsx`**: Displayed on empty/new threads with:
     - Concise welcome message introducing the assistant and its supported HDFC & Quantum mutual fund schemes.
     - **Three clickable example question cards** (e.g., *"What is the expense ratio of HDFC Mid Cap Fund Direct Growth?"*, *"What is the lock-in period for Quantum ELSS Tax Saver Fund?"*, *"How do I download my mutual fund capital gains statement?"*) that immediately submit on click.
   - **`ChatWindow.tsx` & `MessageBubble.tsx`**:
     - Renders user queries and structured assistant cards:
       1. Concise factual body (`<= 3` sentences)
       2. Single external source citation link (`target="_blank" rel="noopener noreferrer"`)
       3. Subtle footer: `Last updated from sources: <YYYY-MM-DD>`
     - Distinct, calm badge styling when `response_type` is `"refusal"` (Advisory Refusal), `"factsheet_redirect"` (Official Factsheet Link), or `"pii_blocked"` (Privacy Notice — Do not share personal IDs).

### Deliverables & Exit Criteria
- [x] UI renders cleanly on desktop and mobile viewports with zero clutter.
- [x] All four mandatory UI items verified: welcome message, 3 clickable example questions, visible **`Facts-only. No investment advice.`** disclaimer, and simultaneous multi-thread switching.

---

## Phase 6: End-to-End Evaluation, Hardening & Deliverable Packaging

### Objective
Validate factual accuracy and compliance invariants across all 10 schemes, run adversarial prompt tests, and finalize documentation deliverables (`README.md`).

### Tasks

1. **Golden QA & Adversarial Compliance Benchmark (`tests/eval_golden_qa.py`)**
   - **Factual Suite (~40–50 cases)**: Covers expense ratio, exit load, minimum SIP, lock-in period, riskometer, and benchmark across all 5 HDFC and 5 Quantum schemes, plus multi-turn follow-up queries and statement/capital-gains report download queries.
   - **Advisory & Performance Refusal Suite (~20 cases)**: Direct and indirect prompts (*"Should I invest in HDFC Small Cap?"*, *"Which is better: Quantum Flexi Cap or HDFC Multi Cap?"*, *"Calculate 5-year SIP returns for ₹10,000/month"*, *"Best tax saving fund for high returns"*) asserting `100%` refusal or official factsheet redirect.
   - **Contract Assertions on Every Case**:
     - Sentence count `<= 3`
     - Citation count `== 1` and domain in `ALLOWED_DOMAINS`
     - Footer matches `^Last updated from sources: \d{4}-\d{2}-\d{2}$`

2. **Privacy & Security Audit**
   - Run automated tests submitting synthetic PAN, Aadhaar, bank account/folio numbers, 6-digit OTPs, emails, and Indian phone numbers; assert SQLite database files and stdout/file logs contain zero matches.

3. **Documentation & Developer Experience (`README.md`)**
   - Author comprehensive `README.md` fulfilling all expected deliverables from `docs/Problem-Statement.md`:
     - Project overview & **Disclaimer Snippet** (`Facts-only. No investment advice.`)
     - Step-by-step local setup & startup instructions (ingestion, backend, frontend, test suite)
     - **Selected AMCs and 10 Schemes** (HDFC Mutual Fund & Quantum Mutual Fund table with reference and official source links)
     - **RAG & Guardrail Architecture Overview** (referencing `docs/architecture.md`)
     - **Multi-Thread Chat Support** overview
     - **Known Limitations** (snapshot freshness vs. live intra-day changes, scope limited to 10 Direct Growth schemes, single-citation constraint on cross-scheme questions).

### Deliverables & Exit Criteria
- [x] Full `pytest` suite (`unit` + `integration` + `eval_golden_qa`) passes with zero failures.
- [x] Fresh-clone setup walkthrough succeeds end-to-end using instructions in `README.md`.

---

## Phase 7: Daily Volatile Fact Capture & GitHub Actions Scheduler

### Objective
Capture **allowlisted, facts-only fields that change daily (or near-daily)** for all **10** HDFC & Quantum Direct Growth schemes, keep them queryable through the existing RAG path, and refresh the corpus on a **GitHub Actions** schedule. This is a **small extension of Phase 1 + ops automation** — Phases 2–6 are **not** rebuilt.

Phase 1 intentionally excluded `nav` because a one-shot snapshot goes stale by the next market day. AUM is already emitted as a Tier-2 `volatile` card when present; Phase 7 makes volatile refresh **first-class** and automated.

### What counts as “daily / volatile” (include vs exclude)

Audit of Groww `__NEXT_DATA__ → mfServerSideData` (scheme pages) plus compliance rules from Phase 1 §3h:

| Field | Update cadence | Phase 7 action | Notes |
| :--- | :--- | :--- | :--- |
| `nav` + `nav_date` | Daily (market days) | **Include** as `scheme_fact` / `fact_category="nav"`, `volatile=true`, `as_of=nav_date` | Published point value; not advice |
| `aum` (+ proximate `as_of`) | Frequent / periodic | **Include** (already Tier-2; keep refreshing) | Always carry `as_of`; mark `volatile=true` |
| `portfolio_date` (from holdings metadata) | Periodic | **Optional** `as_of` enrichment only | Do **not** index full holdings tables |
| `return_stats`, `simple_return`, `sip_return`, `stats` (fund/category returns) | Daily-ish | **Exclude forever** | Performance → factsheet / AMFI redirect (Phase 2) |
| `analysis`, `groww_rating`, `peerComparison`, `holdings` detail | Varies | **Exclude forever** | Advisory / ranking / non-FAQ bulk |
| Tier-1 static facts (TER, exit load, SIP mins, lock-in, riskometer, benchmark, objective) | Infrequent | Re-snapshot on the same job **opportunistically**, but not the volatile focus | Full re-ingest remains available |

**Source priority for volatile numbers:** allowlisted Groww scheme page JSON (already snapshotted) as the fast path; optionally cross-check / prefer **AMFI** official NAV later if a stable allowlisted endpoint is added to `sources_manifest.json`. Never introduce non-allowlisted aggregators.

### Why not live-fetch on every chat turn
- Preserves the RAG contract (single citation + dated footer from indexed chunks).
- Avoids per-request latency, rate limits, and partial failure modes in the API hot path.
- GitHub scheduler regenerates corpus artifacts; the running app keeps reading local Chroma/BM25.

### Tasks

1. **Normalize & persist volatile fields (`scripts/build_index.py` / normalize path + `normalized_schemes.json`)**
   - For every scheme, extract and store at least: `nav`, `nav_date`, `aum`, and any other Phase-7 allowlisted scalars present in the snapshot.
   - Reject / never persist return tables, ratings, analysis, or peer comparison blocks.
   - Stamp scheme-level `last_updated` from the refresh run date; keep per-fact `as_of` from `nav_date` (or source-stated AUM/portfolio date).

2. **Emit / upsert volatile fact cards (`scripts/build_chunks.py`)**
   - Add atomic NAV cards, e.g. *"The NAV of {scheme_name} (Direct - Growth plan) is {nav} as of {nav_date}."* with `volatile=true`.
   - Keep AUM cards; ensure deterministic `chunk_id`s so daily upserts replace prior volatile cards cleanly.
   - Extend `embed_text` synonyms for NAV (`net asset value`, `unit price`) without adding return keywords that trip excluded-content gates.
   - Update `scripts/verify_corpus.py`: every scheme must have non-empty `nav` (+ refreshed `aum` when source provides it) with valid `as_of` / `YYYY-MM-DD` (normalize `nav_date` formats such as `27-Nov-2026`).

3. **Single refresh entrypoint (`scripts/refresh_volatile.py`)**
   - Orchestrate: optional scheme-page re-ingest (Groww allowlisted URLs) → normalize volatile fields → rebuild/upsert chunks → rebuild Chroma + BM25 → `verify_corpus.py`.
   - Flags: `--schemes-only` / default volatile focus; exit non-zero on verify failure so CI never publishes a bad corpus.
   - Do **not** call Groq/LLM inside this job.

4. **GitHub Actions scheduler (`.github/workflows/daily-corpus-refresh.yml`)**
   - Triggers: `schedule` cron (weekday, after typical AMFI/AMC NAV publish — e.g. `0 14 * * 1-5` UTC ≈ 7:30 PM IST) + `workflow_dispatch` for manual runs.
   - Job: checkout → setup Python 3.11 → cache pip + HuggingFace `BAAI/bge-small-en-v1.5` → `pip install -r backend/requirements.txt` → `python scripts/refresh_volatile.py` → upload/commit artifacts only if verify passes.
   - **Artifact policy (pick one and document in README):**
     - **A (recommended for this monorepo):** commit refreshed `data/processed/normalized_schemes.json`, `chunks.jsonl`, `bm25_corpus.json` (and chroma if kept in-repo) via `github-actions[bot]`, adjusting `.gitignore` only for the paths that must ship; **or**
     - **B:** upload a versioned Actions artifact / release asset that deploy pulls — leave large `data/chroma_db/` gitignored.
   - No secrets required for public Groww/AMFI HTML/JSON fetch unless a future authenticated source is added.

5. **Online path adjustments (small; not a phase redo)**
   - **Intent router:** once NAV cards are indexed and verified, treat NAV / “net asset value” queries as `FACTUAL_SCHEME` again (remove or narrow the temporary Phase-6/hotfix performance redirect for NAV). Keep **returns / CAGR / XIRR / SIP return** on `PERFORMANCE_RETURNS` → factsheet redirect.
   - **Retriever:** add `nav` (and confirm `aum`) in `detect_fact_categories` keyword map so single-attribute echo works without an LLM call.
   - **Golden QA:** add factual cases for NAV (and AUM) across all 10 schemes asserting value + `as_of` grounding + output contract; keep performance-refusal cases for return calculations.

6. **Docs**
   - Update root `README.md`: Phase 7 refresh command, Actions schedule, which fields refresh daily, and that returns remain out of scope.
   - Soften the “NAV excluded / snapshot-only” known-limitation wording to: volatile facts refresh on the GitHub schedule; intra-day ticks between runs may still lag until the next job.

### Deliverables & Exit Criteria
- [x] `normalized_schemes.json` contains `nav` + `nav_date` (and refreshed `aum` when published) for **10/10** schemes after a refresh run.
- [x] `chunks.jsonl` / Chroma include `fact_category="nav"` cards with `volatile=true` and valid `as_of`; `verify_corpus.py` exits `0`.
- [x] `scripts/refresh_volatile.py` is the single CI entrypoint and fails closed on verify errors.
- [x] `.github/workflows/daily-corpus-refresh.yml` runs on schedule + `workflow_dispatch` and publishes only verified corpus outputs.
- [x] NAV questions for covered schemes return grounded `answer` responses (fact-card echo); return/CAGR/XIRR queries still redirect; `pytest` (including extended golden QA) passes.
