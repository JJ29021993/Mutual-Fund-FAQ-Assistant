# Deployment Plan: Mutual Fund FAQ Assistant

Deploy the **FastAPI backend** on [Railway](https://railway.app) and the **Vite/React frontend** on [Vercel](https://vercel.com). This plan matches the current monorepo layout (`backend/`, `frontend/`, `data/`, `scripts/`) and the Phase 7 corpus policy: processed JSON ships in git; `data/chroma_db/` is rebuilt at deploy time.

> **Facts-only. No investment advice.** Production must keep the same guardrails, allowlist, and single-citation contract as local runs.

---

## 1. Target topology

```mermaid
flowchart LR
  User["Browser"] --> Vercel["Vercel<br/>Vite static UI"]
  Vercel -->|"HTTPS + VITE_API_BASE_URL"| Railway["Railway<br/>FastAPI + uvicorn"]
  Railway --> Groq["Groq API<br/>LLM generation"]
  Railway --> Disk["Service volume / filesystem<br/>Chroma + SQLite + HF cache"]
  GH["GitHub Actions<br/>daily-corpus-refresh"] -->|"commit processed JSON"| Repo["Git repo"]
  Repo -->|"redeploy / rebuild index"| Railway
```

| Surface | Platform | Runtime | Public URL role |
| :--- | :--- | :--- | :--- |
| UI | Vercel | Static build from `frontend/` (`npm run build` → `dist/`) | User-facing site |
| API | Railway | Python 3.11 + `uvicorn backend.app.main:app` | `https://<service>.up.railway.app` (or custom domain) |
| LLM | Groq (external) | OpenAI-compatible HTTPS | Not hosted by us |
| Corpus refresh | GitHub Actions | Weekday cron + `workflow_dispatch` | Updates `data/processed/*` in git |

Local Vite `/api` proxy does **not** exist in production. The browser talks to Railway directly via `VITE_API_BASE_URL`.

---

## 2. Prerequisites

- GitHub repo with this monorepo (main branch deployable).
- Railway account + project.
- Vercel account linked to the same GitHub repo.
- Groq API key (`GROQ_API_KEY`) with enough quota for overview / multi-chunk answers.
- Confirmed committed corpus files:
  - `data/processed/chunks.jsonl`
  - `data/processed/bm25_corpus.json`
  - `data/processed/normalized_schemes.json`
  - `data/manifest/sources_manifest.json`
- Local verification before first deploy:

```bash
python scripts/build_index.py --skip-extract --build-index
python scripts/verify_corpus.py
pytest
```

---

## 3. Critical production constraints (read before wiring)

### 3.1 Chroma is not in git

`.gitignore` excludes `data/chroma_db/`. Railway must **rebuild the hybrid index during deploy** (or on first boot) from committed `chunks.jsonl` / `bm25_corpus.json`:

```bash
python scripts/build_index.py --from-chunks
```

`--from-chunks` upserts the committed `data/processed/chunks.jsonl` into Chroma (+ refreshes BM25) and does **not** require gitignored `data/raw/` snapshots. Prefer this over `--skip-extract --build-index` in Docker/Railway.

Without this step, hybrid retrieval fails even though BM25 JSON is present.

### 3.2 Embedding model download

Runtime uses local `BAAI/bge-small-en-v1.5` via `sentence-transformers`. First boot downloads ~130MB+ weights unless cached in the image or a persistent volume (`HF_HOME`). Prefer caching on a Railway volume or baking the model into a Docker image.

### 3.3 SQLite is ephemeral unless you attach a volume

Thread store path defaults to `data/threads.sqlite3`. On Railway’s ephemeral filesystem, threads disappear on every redeploy. Attach a **Railway Volume** and point `SQLITE_DB_PATH` (and ideally `CHROMA_PERSIST_DIR` / `HF_HOME`) at the mounted path.

### 3.4 Memory / plan size

`chromadb` + `sentence-transformers` need more RAM than a tiny API-only service. Target **≥ 2 GB RAM** on the Railway service (4 GB is safer for index rebuild + query concurrency).

### 3.5 Bind address and port

Railway injects `PORT`. The process must listen on `0.0.0.0:$PORT` (not `127.0.0.1:8000`).

---

## 4. Backend on Railway

### 4.1 Service setup

1. Create a Railway project → **New Service** → deploy from the GitHub repo.
2. Set **Root Directory** to the repo root (not `backend/`). Imports are `backend.app.*` and scripts assume project-root paths.
3. Prefer a **Dockerfile** at repo root for reproducible builds (recommended). Nixpacks can work but is harder to pin HF cache + index rebuild.

### 4.2 Recommended Dockerfile (add before first prod deploy)

Create `Dockerfile` at the repo root:

Repo root already ships `Dockerfile`, `.dockerignore`, and `scripts/docker-entrypoint.sh`. Build summary:

- Install `backend/requirements.txt`
- Copy `backend/`, `scripts/`, `data/manifest/`, `data/processed/`
- `python scripts/build_index.py --from-chunks && python scripts/verify_corpus.py`
- Entrypoint serves `uvicorn` on `0.0.0.0:$PORT`, rebuilding Chroma if the persist dir is empty (fresh volume) or when `REBUILD_INDEX_ON_START=1`

Optional later hardening: multi-stage build, non-root user, and a smaller CPU-only torch wheel if image size becomes an issue.

### 4.3 If using Nixpacks instead of Docker

Set Railway service variables / start command:

| Setting | Value |
| :--- | :--- |
| Build command | `pip install -r backend/requirements.txt && python scripts/build_index.py --from-chunks && python scripts/verify_corpus.py` |
| Start command | `sh scripts/docker-entrypoint.sh` (or `uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT`) |
| Watch paths | `/backend/**`, `/data/processed/**`, `/data/manifest/**`, `/scripts/**`, `pyproject.toml` |

Expect longer cold builds while HuggingFace weights download unless a volume-backed cache is mounted.

### 4.4 Railway environment variables

Set these in the Railway service **Variables** panel (never commit secrets).

| Variable | Required | Example / notes |
| :--- | :---: | :--- |
| `GROQ_API_KEY` | Yes (for LLM path) | Secret from Groq console |
| `LLM_PROVIDER` | No | `groq` (default) |
| `LLM_MODEL` | No | `openai/gpt-oss-120b` |
| `GROQ_BASE_URL` | No | `https://api.groq.com/openai/v1` |
| `EMBEDDING_MODEL` | No | `BAAI/bge-small-en-v1.5` |
| `EMBEDDING_DEVICE` | Yes | `cpu` |
| `CHROMA_COLLECTION_NAME` | No | `mf_faq_chunks` |
| `CHROMA_PERSIST_DIR` | Volume recommended | `/data/chroma_db` if volume mounted at `/data` |
| `SQLITE_DB_PATH` | Volume recommended | `/data/threads.sqlite3` |
| `SOURCES_MANIFEST_PATH` | No | `data/manifest/sources_manifest.json` |
| `PROCESSED_CHUNKS_PATH` | No | `data/processed/chunks.jsonl` |
| `CORS_ORIGINS` | **Yes** | Exact Vercel origin(s), comma-separated — see §6 |
| `API_HOST` | Yes | `0.0.0.0` |
| `LOG_LEVEL` | No | `INFO` |
| `HF_HOME` | Recommended | `/data/.hf_cache` (on volume) |
| `REBUILD_INDEX_ON_START` | No | Set `1` if a volume mounts over `CHROMA_PERSIST_DIR` and you need the image’s newer `chunks.jsonl` applied on boot |
| `PORT` | Auto | Injected by Railway — do not hardcode |

Optional providers only if you switch away from Groq: `OPENAI_API_KEY`, `GEMINI_API_KEY`.

### 4.5 Railway volume (recommended)

1. Attach a volume to the service (e.g. mount path `/data`).
2. Point durable paths at the mount:
   - `SQLITE_DB_PATH=/data/threads.sqlite3`
   - `CHROMA_PERSIST_DIR=/data/chroma_db`
   - `HF_HOME=/data/.hf_cache`
3. Keep committed `data/processed/*.json(l)` in the image/checkout; rebuild or refresh Chroma into the volume after corpus updates (see §7).

Without a volume: accept that chat threads reset on every deploy and that each deploy re-downloads the embedding model / rebuilds Chroma.

### 4.6 Healthcheck

- Path: `GET /api/health`
- Expect JSON with `status: "ok"` and a non-zero `corpus_chunk_count`.
- Also smoke `GET /api/meta` for disclaimer + scheme list.

Configure Railway healthcheck against `/api/health` once the public domain is assigned.

### 4.7 Networking

- Generate a Railway public domain (or attach a custom domain).
- Note the final HTTPS origin, e.g. `https://mf-faq-api.up.railway.app` — this becomes `VITE_API_BASE_URL` on Vercel (no trailing slash).

---

## 5. Frontend on Vercel

### 5.1 Project setup

1. Import the same GitHub repo in Vercel.
2. Configure the project:

| Setting | Value |
| :--- | :--- |
| Framework Preset | Vite |
| Root Directory | `frontend` |
| Install Command | `npm install` (default) |
| Build Command | `npm run build` |
| Output Directory | `dist` |
| Node.js Version | **20.x** |

### 5.2 Environment variables

In Vercel → Project → Settings → Environment Variables (Production + Preview as needed):

| Variable | Value |
| :--- | :--- |
| `VITE_API_BASE_URL` | `https://<your-railway-host>` (no trailing slash) |

`frontend/src/api/client.ts` reads `import.meta.env.VITE_API_BASE_URL` and prefixes all `/api/...` calls. If unset, the browser calls same-origin `/api`, which will 404 on static Vercel hosting.

Redeploy after changing `VITE_*` vars — they are bake-time, not runtime.

### 5.3 SPA routing

This UI is a single-page app with client-side state only (no React Router file routes required today). Default Vite static output is enough. If you later add client routes, add a Vercel rewrite of `/(.*)` → `/index.html`.

### 5.4 Preview deployments

For PR previews either:

- Point `VITE_API_BASE_URL` at the shared Railway **staging** service, or
- Skip API-backed preview checks and only typecheck/build.

Do not leave preview builds pointing at an unreachable localhost URL.

---

## 6. Cross-origin wiring (CORS)

Backend CORS is an explicit allowlist from `CORS_ORIGINS` (`backend/app/config.py` → `cors_origin_list`).

After the Vercel production URL is known (e.g. `https://mf-faq-assistant.vercel.app`):

```text
CORS_ORIGINS=https://mf-faq-assistant.vercel.app,https://mf-faq-assistant-git-main-<team>.vercel.app
```

Rules:

- Include the **exact** browser origin (scheme + host, no path).
- Add stable preview origins only if you intentionally allow them.
- Update Railway `CORS_ORIGINS` whenever the Vercel production domain changes.
- Frontend must call Railway over **HTTPS**; mixed content will be blocked by the browser.

Session header used by the UI: `X-Session-ID` (anonymous UUIDv4). CORS already allows all headers via FastAPI middleware; no extra expose config is required beyond keeping `CORS_ORIGINS` correct.

---

## 7. Corpus freshness & redeploy loop

Weekday GitHub Action [`.github/workflows/daily-corpus-refresh.yml`](../.github/workflows/daily-corpus-refresh.yml) runs `scripts/refresh_volatile.py --schemes-only` and commits verified:

- `data/processed/normalized_schemes.json`
- `data/processed/chunks.jsonl`
- `data/processed/bm25_corpus.json`
- `data/processed/chunk_report.json`

`data/chroma_db/` stays out of git.

### Recommended production sync

| Step | Action |
| :--- | :--- |
| 1 | Actions commits refreshed processed JSON to `main` |
| 2 | Railway auto-deploys from `main` |
| 3 | Image/build command rebuilds Chroma from the new JSON |
| 4 | Optional: after deploy, hit `/api/health` and confirm `corpus_snapshot_date` / chunk count |

If Railway is set to deploy only on manual trigger, add a post-refresh workflow step (or Railway’s GitHub integration) so corpus commits always rebuild the API service.

**Do not** run the full scrape/ingest on the Railway web dyno as the primary refresh path — keep volatile refresh in GitHub Actions (fail-closed verify) and treat Railway as a read-mostly serving tier.

---

## 8. Deployment sequence (first go-live)

Execute in order:

1. **Backend first**
   - Connect the GitHub repo; Railway should pick up root `Dockerfile` / `railway.toml`.
   - Set Railway env vars **except** final `CORS_ORIGINS` (temporary: leave localhost or a placeholder you will replace).
   - Deploy; wait until `/api/health` returns `ok` with `corpus_chunk_count > 0`.
   - Copy the public Railway HTTPS URL.
2. **Frontend second**
   - Create Vercel project with Root Directory `frontend`.
   - Set `VITE_API_BASE_URL` to the Railway URL.
   - Deploy; open the Vercel URL.
3. **Lock CORS**
   - Set Railway `CORS_ORIGINS` to the exact Vercel production origin(s).
   - Redeploy or restart the Railway service so settings reload.
4. **End-to-end smoke**
   - Welcome screen + 3 starters load via `/api/meta`.
   - Create a thread; ask a Tier-1 fact (expense ratio / lock-in).
   - Confirm answer ≤3 sentences, one allowlisted link, `Last updated from sources:` footer.
   - Confirm advisory / return-calc refusal and PII block still work.
   - Open two threads; confirm active-scheme isolation on follow-ups.
5. **Ops hooks**
   - Enable Railway healthcheck on `/api/health`.
   - Confirm GitHub Actions weekday refresh is enabled on `main`.
   - Confirm Railway auto-deploys on `main` pushes (including Actions corpus commits).

---

## 9. Post-deploy verification checklist

- [ ] `GET https://<railway>/api/health` → `status=ok`, non-zero chunks
- [ ] `GET https://<railway>/api/meta` → disclaimer, starters, 10 schemes
- [ ] Vercel site loads disclaimer banner and can create/switch/delete threads
- [ ] Browser network tab shows API calls to Railway (not relative `/api` 404s)
- [ ] No CORS errors in the console
- [ ] Groq-backed overview question returns a grounded answer (or fact-card echo for single attributes)
- [ ] Redeploy after a corpus commit rebuilds Chroma (spot-check NAV `as_of` after a refresh day)
- [ ] Volume present (if used): SQLite threads survive a redeploy
- [ ] Secrets only in Railway/Vercel dashboards — not in git

---

## 10. Rollback & incident notes

| Issue | Likely cause | Mitigation |
| :--- | :--- | :--- |
| UI loads, all API calls fail CORS | `CORS_ORIGINS` missing Vercel origin | Update Railway var; restart |
| UI calls `/api/...` on vercel.app and 404s | `VITE_API_BASE_URL` unset at build time | Set var; **redeploy** frontend |
| Health ok but answers empty / errors | Chroma not built or collection mismatch | Re-run `build_index.py --skip-extract --build-index`; verify embedding contract |
| Slow first request after idle | Cold start + model load | Keep HF cache on volume; consider min instances / larger plan |
| Stale NAV after refresh commit | Railway didn’t redeploy or Chroma not rebuilt | Ensure auto-deploy + build step; hit health for snapshot date |
| Threads wiped after deploy | No volume / ephemeral disk | Attach Railway volume; set `SQLITE_DB_PATH` |
| LLM timeouts / refusals spike | Groq rate limits (RPM/TPM) | Back off, upgrade Groq plan, or switch `LLM_PROVIDER` |

Rollback: pin Railway and Vercel to the previous successful Git deployment. Corpus-only bad commits can be reverted with `git revert` on the Actions commit, then redeploy.

---

## 11. Security & compliance reminders

- Never log raw user messages (PII gate + safe request middleware already avoid bodies).
- Do not persist PAN / Aadhaar / folio / OTP / email / phone — production config must not weaken this.
- Keep `ALLOWED_DOMAINS` and output-validator contract unchanged in deploy overlays.
- Restrict Railway/Vercel env access to operators; rotate `GROQ_API_KEY` if leaked.
- Public demo: expect anonymous `X-Session-ID` abuse; rate-limit at the edge (Vercel WAF / Railway / reverse proxy) if traffic grows.

---

## 12. Optional follow-ups (not required for first ship)

- Staging stack: second Railway service + Vercel Preview env pointing at staging API.
- Custom domains on both platforms with matching `CORS_ORIGINS` / `VITE_API_BASE_URL`.
- Move thread store to a managed Postgres later if multi-instance horizontal scale is needed (SQLite + local Chroma are single-instance friendly).
- Slim CPU torch / embedding image to cut Railway build time and memory.

---

## 13. Quick reference commands

```bash
# Local parity with Railway index build (from committed chunks; no data/raw)
python scripts/build_index.py --from-chunks
python scripts/verify_corpus.py

# Local API as production-like bind
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000

# Frontend production build (set VITE_API_BASE_URL first)
cd frontend && npm ci && npm run build && npm run preview
```

| Doc | Purpose |
| :--- | :--- |
| [`architecture.md`](./architecture.md) | System design & guardrails |
| [`implementation-plan.md`](./implementation-plan.md) | Phase 0–7 build status |
| [`.env.example`](../.env.example) | Backend env template |
| [`frontend/.env.example`](../frontend/.env.example) | Frontend API base URL |
| [`.github/workflows/daily-corpus-refresh.yml`](../.github/workflows/daily-corpus-refresh.yml) | Weekday NAV/AUM refresh |

---

## 14. Definition of done

Production is considered live when:

1. Vercel serves the UI over HTTPS.
2. Railway serves FastAPI over HTTPS with a rebuilt Chroma index.
3. `CORS_ORIGINS` and `VITE_API_BASE_URL` match the live pair of origins.
4. `/api/health` is green and end-to-end factual + refusal + multi-thread smoke tests pass on the live URLs.
5. Weekday corpus refresh can reach production via git commit → Railway rebuild without manual SSH.
