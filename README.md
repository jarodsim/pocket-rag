# Pocket RAG

English | [Português (BR)](README.pt-BR.md)

A local-first Markdown RAG (Retrieval-Augmented Generation) system built with LangChain, FastAPI, FAISS, Okapi BM25, NVIDIA AI Endpoints (embeddings and reranking), Cloudflare Workers AI (chat generation), and FastMCP.

Markdown files in `docs/` are indexed incrementally into versioned FAISS snapshots. Both the HTTP API and the MCP server reload the active index generation automatically on subsequent requests, with no restart required. An optional read-only worker (`trilium-sync`) mirrors labeled Trilium Notes into `docs/trilium/` and triggers incremental indexing.

## Architecture

All services run inside containers built from the same image and share four Docker-managed named volumes (`rag_docs`, `rag_faiss_index`, `rag_metrics`, `rag_runtime`) by default—no host directories are bind-mounted unless you explicitly override them in `.env`. Writes are coordinated through cooperative file locks. Neither `mcp-server` nor `trilium-sync` calls `rag-api` over HTTP; each container runs directly against the shared Python `app/` core and volumes.

```mermaid
flowchart LR
    subgraph Sources["Document Sources"]
        Manual["Web UI / API / MCP Uploads<br/>(or optional host bind mount)"]
        Trilium["Trilium Notes<br/>(ETAPI read-only)"]
    end

    subgraph Workers["Ingestion & Sync Containers"]
        TSync["trilium-sync<br/>(profile: trilium)"]
        Ingest["app.ingest<br/>(Container CLI / API / MCP / Sync)"]
    end

    subgraph Storage["Shared Docker Named Volumes (or Host Overrides)"]
        Docs["rag_docs → /app/docs<br/>(incl. docs/trilium/)"]
        Index["rag_faiss_index → /app/faiss_index<br/>CURRENT + generations/"]
        Runtime["rag_runtime → /app/rag_runtime<br/>faiss_cache/, locks, trilium.json"]
        Metrics["rag_metrics → /app/metrics<br/>metrics.db (SQLite WAL)"]
    end

    subgraph Serving["Query & Management Interfaces"]
        API["rag-api (FastAPI :5100)<br/>REST API, Chat UI (/), Dashboard (/dashboard)"]
        MCP["mcp-server (FastMCP)<br/>stdio or HTTP :8000/mcp (profile: mcp)"]
    end

    subgraph Providers["External AI Providers"]
        Nvidia["NVIDIA AI Endpoints<br/>Embeddings + Reranker"]
        CF["Cloudflare Workers AI<br/>Chat LLM"]
    end

    Trilium -->|"GET /etapi (ragSource)"| TSync
    TSync -->|"write mirror"| Docs
    TSync -->|"trigger"| Ingest
    Manual --> Docs
    Docs --> Ingest
    Ingest -->|"embed batches"| Nvidia
    Ingest -->|"atomic snapshot + CURRENT"| Index
    Ingest -->|"invalidate cache + locks"| Runtime

    API -->|"read CURRENT + BM25"| Index
    API -->|"read/write semantic cache"| Runtime
    API -->|"record async metrics"| Metrics
    API -->|"import / delete / ingest"| Ingest

    MCP -->|"read CURRENT + BM25"| Index
    MCP -->|"read/write semantic cache"| Runtime
    MCP -->|"read metrics"| Metrics
    MCP -->|"import / delete / ingest"| Ingest

    API -->|"query embed + rerank"| Nvidia
    API -->|"chat completion"| CF
    MCP -->|"query embed + rerank"| Nvidia
    MCP -->|"chat completion"| CF
```

### Runtime Services

| Service | Compose Profile | Default Interface | Purpose |
| :--- | :--- | :--- | :--- |
| `rag-api` | *(default)* | `http://localhost:5100` | FastAPI server, chat and document Web UI (`/`), and metrics dashboard (`/dashboard`). |
| `mcp-server` | `mcp` | `http://localhost:8000/mcp` (or local `stdio`) | FastMCP server exposing RAG search, document management, config, cache, and metrics tools. |
| `trilium-sync` | `trilium` | *(none)* | Read-only Trilium ETAPI poller that mirrors labeled notes to `docs/trilium/` and runs incremental ingestion. |

## Core Components

### 1. Incremental Ingestion & Versioned Storage (`app/ingest.py`, `app/storage.py`)

- **Change detection**: Scans `docs/**/*.md` and compares each file's SHA-256 hash and chunker version (`md-header-v1` plus `CHUNK_SIZE` and `CHUNK_OVERLAP`) against `registry.json` in the active generation. Only added, changed, or broken files are re-embedded.
- **Markdown chunking**: Splits documents by headers (`#` through `####`) using `MarkdownHeaderTextSplitter`, then applies `RecursiveCharacterTextSplitter` (default: `800` chars, `100` overlap). Each chunk carries its section path (`[H1 > H2 > ...]`) in both content and metadata.
- **Resilient batch embeddings**: Generates embeddings in batches (default `50` chunks) with retry, exponential backoff, jitter, and `Retry-After` handling for transient failures and HTTP `429` rate limits.
- **Atomic generations**: Writes each update to a new `faiss_index/generations/<uuid>/` directory, validates the FAISS index and `registry.json`, records `pending_cache.json`, updates `PREVIOUS`, and atomically switches `CURRENT`. If `CURRENT` fails to load on a subsequent run, ingestion rolls back to `PREVIOUS`. Older generations beyond `CURRENT` and `PREVIOUS` are pruned automatically.
- **Bulk imports**: Supports `.md`, `.markdown`, and `.zip` uploads (limits: `25 MB` per file, `100 MB` total, `500` files per ZIP) with path-traversal protection.

### 2. Hybrid Retrieval, Reranking & Generation (`app/retriever.py`, `app/rag.py`)

- **Lazy generation reload**: `VersionedRetriever` reads `faiss_index/CURRENT` on each request and reloads the FAISS store plus an in-memory Okapi BM25 index whenever the active generation changes.
- **Hybrid search (RRF)**: Combines FAISS vector search and BM25 lexical search (with accent normalization, `snake_case` splitting, and Portuguese stopwords) via Reciprocal Rank Fusion (`HYBRID_SEARCH_K=10`, `RRF_K=60`).
- **Reranking**: Reorders candidate chunks via NVIDIA Retrieval Reranker using `RERANK_MODEL` from `.env` (default `RERANK_TOP_N=5`, `RERANK_SCORE_THRESHOLD=-1.0`). Falls back to RRF order if `RERANK_MODEL` is empty or the reranker is unreachable.
- **Grounded generation**: Orders final chunks using a lost-in-the-middle layout (`[1st, 3rd, 5th, ..., 4th, 2nd]`) and answers strictly from retrieved context through Cloudflare Workers AI using `CHAT_MODEL` from `.env` (default `CHAT_TEMPERATURE=0.1`, `CHAT_MAX_TOKENS=2048`). If the index generation changes mid-query, the query retries once against the new snapshot.

### 3. Generation-Aware Semantic Cache (`app/cache.py`)

- Stores past question embeddings, answers, cited source files, and chunk `sources_ids` in a dedicated FAISS index under `rag_runtime/faiss_cache/`.
- Cache hits require a matching index `generation`, an unexpired TTL (`CACHE_TTL_SECONDS=3600`), and L2 distance within `CACHE_DISTANCE_THRESHOLD` (`0.70`).
- Serves reads from memory and batches disk writes (`CACHE_FLUSH_BATCH_SIZE=10` or `CACHE_FLUSH_INTERVAL=30` s) using atomic directory swaps protected by `rag_runtime/cache.lock`.
- After every index commit, `pending_cache.json` selectively invalidates cached answers referencing modified or removed chunks, or clears the full cache on a full rebuild.

### 4. HTTP API, Web UI & Metrics (`app/main.py`, `app/api_auth.py`, `app/metrics.py`, `app/static/`)

- **Safe default bind**: Docker Compose publishes port `5100` on `127.0.0.1` only (`${API_BIND_HOST:-127.0.0.1}:5100:5100`). Set `API_BIND_HOST=0.0.0.0` in `.env` only when exposing over a trusted network or behind TLS/reverse proxy with authentication enabled.
- **Optional Bearer authentication (`.env.api`)**: Copy `.env.api.example` to `.env.api` (loaded only by `rag-api`) and set `API_TOKEN` (*admin*, full read/write including destructive endpoints) and/or `API_READONLY_TOKEN` (*read-only*, allows `GET /config`, `GET /documents*`, `GET /metrics/*`, `POST /query`; blocks mutations with `403`). Set `API_REQUIRE_AUTH=true` to fail closed at startup if no token is configured. When auth is enabled, `GET /`, `GET /dashboard`, and `GET /health` stay accessible so the Web UI can load and prompt for a Bearer token stored in `sessionStorage`.
- **Web UI**: Interactive chat, per-query diagnostics, runtime settings, and document manager at `http://localhost:5100/`.
- **Metrics Dashboard**: Latency percentiles (`p50`, `p95`, `max`), cache hit rate, slowest queries, and configuration history at `http://localhost:5100/dashboard`.
- **SQLite WAL metrics**: Events are written asynchronously in batches to `metrics/metrics.db` (outside `faiss_index/` and `faiss_cache/`, so index rebuilds preserve history). Raw question text is never stored—only a 16-char normalized SHA-256 hash (`q_hash`). Default retention is `90` days.

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/`, `/dashboard` | `GET` | Chat/document Web UI and metrics dashboard. |
| `/query` | `POST` | Run a RAG query (`{"question": "...", "config": {...}}`). |
| `/health` | `GET` | Active generation, vector count, cache entries, and document count. |
| `/documents` | `GET`, `DELETE` | List indexed Markdown files or delete a file/folder and re-ingest. |
| `/documents/content` | `GET` | Read raw Markdown content (`?path=...`). |
| `/documents/import` | `POST` | Upload `.md`/`.markdown`/`.zip` files with optional `auto_ingest`. |
| `/ingest` | `POST` | Trigger incremental ingestion (with optional runtime config updates). |
| `/config`, `/config/reset`, `/config/save-env` | `GET`, `PUT`, `POST` | Inspect, update, reset, or persist runtime parameters. |
| `/cache/clear` | `POST` | Clear the semantic cache. |
| `/metrics/summary`, `/metrics/timeseries` | `GET` | Query metrics (`?range=1h\|6h\|24h\|7d\|30d\|90d\|all`). |

### 5. MCP Server (`mcp_server.py`, `app/mcp_auth.py`)

The MCP server (`pocket-rag`, built with FastMCP) exposes the RAG system directly to AI agents and MCP clients over `stdio` or Streamable HTTP.

#### Authentication & Authorization (HTTP Transport)

HTTP transports (`http`, `streamable-http`, `sse`) are **fail-closed by default** and require an RFC 6750 `Authorization: Bearer <token>` header verified in constant time (`hmac.compare_digest`):

- **`MCP_API_TOKEN`** (*admin*): full read and write access (including document import/delete, ingestion, config updates, and cache invalidation).
- **`MCP_READONLY_TOKEN`** (*read-only*, optional): access to search, QA, document listing/reading, health, metrics, config inspection, resources, and prompts; write/admin tools return `PermissionError`.
- **Fail-closed startup**: the server refuses to start in HTTP mode unless at least one token is configured (you may explicitly opt out for isolated local testing with `MCP_ALLOW_UNAUTHENTICATED=true`).
- **Safe default bind & secret isolation**: Docker Compose binds port `8000` to `127.0.0.1` by default (`${MCP_BIND_HOST:-127.0.0.1}:8000:8000`) and loads `.env.mcp` exclusively into `mcp-server` (so `rag-api` and `trilium-sync` never receive MCP tokens). Set `MCP_BIND_HOST=0.0.0.0` in `.env` only when exposing over a trusted network or behind TLS/reverse proxy with strong tokens.
- **`stdio` transport**: runs locally without HTTP tokens.

#### Running the MCP Server

- **Containerized HTTP (recommended, profile `mcp`)** — listens at `http://127.0.0.1:8000/mcp`:

  1. Copy `.env.mcp.example` to `.env.mcp` and set `MCP_API_TOKEN` (and optionally `MCP_READONLY_TOKEN`) — for example, generate one with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Keep MCP tokens out of `.env` and Git.
  2. Start the container:

     ```bash
     docker compose --profile mcp up -d --build mcp-server
     ```

  Shares the same Docker volumes and runtime locks as `rag-api` and `trilium-sync`. You can combine profiles (`docker compose --profile trilium --profile mcp up -d --build`).

- **Containerized `stdio`** (when an MCP client requires `stdio` while keeping data in Docker volumes):

  ```bash
  docker compose --profile mcp run --rm -i -e MCP_TRANSPORT=stdio mcp-server python mcp_server.py
  ```

- **Local host `stdio` (optional)** — when `MCP_TRANSPORT` is unset, `python mcp_server.py` runs directly on the host. Only use this alongside Compose if all volumes are bound to host directories via `.env` and the shared runtime paths are configured (see [Storage, Volumes & Host Overrides](#storage-volumes--host-overrides)).

> [!NOTE]
> Runtime configuration changes (`set_config`, `reset_config`, `save_config`, `PUT /config`, `POST /config/reset`, `POST /config/save-env`) persist overrides atomically in the shared `rag_runtime/runtime_config.json` file (`RUNTIME_CONFIG_PATH`) inside the `rag_runtime` volume, so `rag-api`, `mcp-server`, and `trilium-sync` reload them automatically by file mtime/inode and keep them across container rebuilds.

#### Example MCP Client Configuration

**HTTP transport (Docker Compose `mcp` profile with Bearer token):**

```json
{
  "mcpServers": {
    "pocket-rag": {
      "url": "http://127.0.0.1:8000/mcp",
      "headers": {
        "Authorization": "Bearer <MCP_API_TOKEN or MCP_READONLY_TOKEN>"
      }
    }
  }
}
```

**Containerized `stdio` transport:**

```json
{
  "mcpServers": {
    "pocket-rag": {
      "command": "docker",
      "args": [
        "compose",
        "--profile", "mcp",
        "run", "--rm", "-i",
        "-e", "MCP_TRANSPORT=stdio",
        "mcp-server",
        "python", "mcp_server.py"
      ],
      "cwd": "/absolute/path/to/pocket-rag"
    }
  }
}
```

#### Available MCP Tools, Resources & Prompts

Every tool declares MCP Tool Annotations (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`) so MCP clients can distinguish safe reads from mutating or destructive operations.

| Category | Name | Role Required | Description |
| :--- | :--- | :--- | :--- |
| **Search & QA** | `query_rag` | `readonly` / `admin` | Full RAG pipeline (cache → hybrid search → rerank → LLM answer + sources). Supports `config_overrides` and `debug`. |
| **Search & QA** | `search_chunks` | `readonly` / `admin` | Direct FAISS/BM25 chunk search **without** calling the answer LLM. Faster and cheaper for agent-driven research. |
| **Documents** | `list_documents`, `get_document_content` | `readonly` / `admin` | List Markdown files/status or read the full raw Markdown content for a relative `path` under `docs/`. |
| **Documents** | `import_documents`, `delete_document`, `trigger_ingest` | `admin` | Import base64 `.md`/`.zip` files, delete files/folders and re-ingest, or trigger incremental ingestion. |
| **Config** | `get_config`, `get_valid_config_keys` | `readonly` / `admin` | Inspect current runtime configuration, defaults, valid keys, and system status. |
| **Config** | `set_config`, `reset_config`, `save_config` | `admin` | Update, reset, or save runtime configuration keys. |
| **Cache & Health** | `health_check`, `get_metrics_summary` | `readonly` / `admin` | Check index/cache status and query performance metrics. |
| **Cache & Health** | `clear_semantic_cache`, `invalidate_cache_sources` | `admin` | Clear the entire semantic cache or selectively invalidate entries by chunk source IDs. |
| **Resources** | `pocket-rag://config`, `pocket-rag://documents`, `pocket-rag://health` | `readonly` / `admin` | Read-only discoverable MCP resources for configuration, document inventory, and health. |
| **Prompt** | `rag_query_prompt` | `readonly` / `admin` | Prompt template for querying the RAG system with citations. |

#### Direct Index Search (`search_chunks`)

Use `search_chunks` when an agent wants the raw indexed passages without paying for an answer LLM call (use `query_rag` when you want a synthesized answer, or `get_document_content` to read an entire file).

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `query` | *(required)* | Search text. |
| `k` | `8` | Number of chunks to return (`1`–`50`). |
| `mode` | `"hybrid"` | `"hybrid"` (FAISS + BM25 via RRF), `"vector"` (FAISS only), or `"keyword"` (BM25 only; skips embedding API calls). |
| `rerank` | `false` | Apply NVIDIA reranking to the retrieved chunks (adds latency). |
| `source` | `null` | Optional case-insensitive substring filter on the source file path. |
| `max_chars` | `1500` | Truncate each chunk's text to this length (`0` returns the full chunk). |

### 6. Optional Trilium Notes Synchronization (`app/trilium_client.py`, `app/trilium_sync.py`)

**Disabled by default.** The `trilium-sync` service runs only under the `trilium` Compose profile, publishes no ports, and has no HTTP dependency on `rag-api`.

#### How It Works

1. **Read-only ETAPI snapshot**: Queries Trilium with `GET` requests only (redirects disabled; strict MIME, UTF-8, and payload-size checks).
2. **Label selection**: Selects notes carrying the configured label (`ragSource` by default), either **owned** (`OWNED`) on the note or **inherited** (`INHERITED`) from a parent note with an inheritable label. Each eligible child note is mirrored under its own `noteId`.
3. **Content filtering & conversion**:
   - **Included**: `text` notes (`text/html`, `text/markdown`, `text/plain`) and `code` notes (`text/markdown`, `text/plain`). HTML notes have `<script>`, `<style>`, and `<img>` elements removed and are converted to Markdown.
   - **Excluded**: Protected notes, archived notes, unsupported note types, attachments, PDFs, images, and external links.
4. **Consistency check**: Re-queries ETAPI search metadata after fetching all note bodies. If any metadata changed during the snapshot or the result limit (`TRILIUM_MAX_NOTES`, default `10000`) was reached, the cycle aborts without writing.
5. **Mirror & incremental ingest**: Writes each selected note to `docs/trilium/<noteId>.md` under `rag_runtime/trilium-sync.lock` and `rag_runtime/ingest.lock`, updates the journal/manifest (`rag_runtime/trilium.json`), and invokes incremental ingestion.
   - Note titles and tree positions can change without changing identity (`noteId`).
   - Removing the label removes the mirrored file and deletes its chunks from the active index; it **never** modifies or deletes the original note in Trilium.
   - `rag-api` and `mcp-server` see the new index generation on the next query without restarting.

#### Reliability & Security Guarantees

- **Fail-closed behavior**: ETAPI failures, incomplete responses, corrupt manifests, symlinks under managed paths, collisions with manual files in `docs/trilium/`, or a change of `TRILIUM_URL`/`TRILIUM_LABEL` abort the cycle instead of treating the remote source as empty and deleting documents.
- **Journal recovery**: Interruptions mid-cycle can leave `docs/trilium/` ahead of the index (`pending: true`); the next cycle retries ingestion automatically. **Do not delete `rag_runtime/trilium.json`** to work around errors—doing so loses file ownership tracking.
- **Eventual consistency**: Remote failures keep the last valid index available, though freshness is not guaranteed. Polling is eventually consistent, not transactional.
- **Data exposure & secret hygiene**:
  - Before any write cycle, confirm the Trilium URL, ETAPI version/limits, Docker network reachability, and authorized notes.
  - An inheritable label on a parent note can match many descendants at once—review every note ID reported by `--dry-run` before running a live sync.
  - External embedding and chat providers receive the selected note text. Removing a note from the active index does not guarantee purging previous snapshots, semantic cache entries, or external backups.
  - Keep `TRILIUM_TOKEN` **only** in `.env.trilium` (never in `.env` or Git). Even a read-only client may hold a token with broader permissions in Trilium.

#### Step-by-Step Trilium Setup

1. Copy `.env.trilium.example` to `.env.trilium` and set `TRILIUM_URL` (base URL reachable from the container, without `/etapi`) and `TRILIUM_TOKEN`. Default settings: label `ragSource`, interval `300` s after the previous cycle, timeout `30` s, limit `10000` notes, state at `rag_runtime/trilium.json`, lock at `rag_runtime/trilium-sync.lock`.
2. Validate the Compose configuration without printing secrets:

   ```bash
   docker compose --profile trilium config --quiet
   ```

3. Run a **read-only dry run** before writing anything:

   ```bash
   docker compose --profile trilium run --rm trilium-sync \
     python -m app.trilium_sync --once --dry-run
   ```

4. Review every note ID in the dry-run output. After confirming your test note, execute a single live cycle:

   ```bash
   docker compose --profile trilium run --rm trilium-sync \
     python -m app.trilium_sync --once
   ```

   Re-run once with no changes (confirming no re-ingestion), then test editing the note and removing its label.
5. Enable background polling only after verifying the single-cycle workflow:

   ```bash
   docker compose --profile trilium up -d --build
   docker compose --profile trilium ps
   docker compose logs trilium-sync
   ```

   *(These commands are activation instructions, not an indication that this repository is already syncing a live Trilium instance.)*
6. To disable syncing without stopping the API or removing already-mirrored notes:

   ```bash
   docker compose --profile trilium stop trilium-sync
   ```

### Operations Audit Log (Append-Only & Tamper-Evident)

All operations performed via **MCP** (tools, resources, and denied auth attempts), **HTTP API** (queries, documents, config, cache, ingest, and `401`/`403` denials), **Trilium Sync** (`trilium-sync`), and **Ingest CLI** (`python -m app.ingest`) are recorded to `audit_logs/operations.jsonl` (`AUDIT_LOG_PATH`, dedicated `rag_audit_logs` volume shared across services).

- **Strictly append-only:** `app/audit_log.py` opens the log file exclusively with `O_APPEND` (+ `O_NOFOLLOW`) and `fsync` under a cross-process `FileLock`. There is no delete, clear, truncate, prune, or edit operation in the module, API, or MCP server.
- **Not exposed to MCP:** no MCP tool or resource reads or touches the audit log, preventing AI agents from inspecting or tampering with the audit trail.
- **Startup-only configuration:** `AUDIT_LOG_ENABLED` and `AUDIT_LOG_PATH` are fixed at process startup and cannot be disabled or modified through `/config` or MCP `set_config`.
- **SHA-256 hash chain:** every entry stores a monotonic sequence number (`seq`), the previous hash (`prev_hash`), and its own canonical SHA-256 digest (`entry_hash`). Any deletion, truncation, reordering, or 1-byte modification is caught during verification.
- **Privacy-preserving:** Bearer tokens, secrets, and raw file/base64 payloads are never logged; queries and searches record only a normalized short hash (`q_hash`) and character length (`q_len`).
- **Read-only inspection & verification:**
  - HTTP endpoints (require admin `API_TOKEN` when API auth is enabled): `GET /audit` (filterable by `source`, `status`, `action`, `actor_role`, `range`, `search`, `limit`, `offset`) and `GET /audit/verify`.
  - Web UI: **Log de operações (append-only)** panel integrated into `/dashboard`.
  - CLI:
    ```bash
    python -m app.audit_log verify
    python -m app.audit_log list --source mcp --limit 50
    ```
- **Optional Linux kernel-level hardening (`chattr +a`):** when using a host bind mount (`AUDIT_LOG_VOLUME=./audit_logs`), you can enforce kernel append-only protection on `operations.jsonl` (the companion `.operations.lock` file remains separate and writable):
  ```bash
  sudo chattr +a ./audit_logs/operations.jsonl
  ```

## Quick Start (Without Trilium)

1. Copy `.env.example` to `.env`, fill in the provider credentials (`NVIDIA_API_KEY`, `CF_ACCOUNT_ID`, `CF_AI_API_TOKEN`), and review or adjust the initial models (`EMBEDDING_MODEL`, `CHAT_MODEL`, `RERANK_MODEL`). Do **not** place `TRILIUM_TOKEN` in `.env`.
2. Build and start the API (`http://localhost:5100`):

   ```bash
   docker compose up -d --build
   ```

   *(To also start the MCP server in Docker, run `docker compose --profile mcp up -d --build`.)*
3. Add Markdown documents using any of these options:
   - **Web UI**: open `http://localhost:5100/` and upload `.md` or `.zip` files (auto-ingested into the Docker volume `rag_docs`).
   - **HTTP API / MCP**: call `POST /documents/import` or the MCP `import_documents` tool.
   - **Optional host folder**: set `DOCS_VOLUME=./docs` (or an absolute path) in `.env`, place `.md` files there, recreate the containers, and run:

     ```bash
     docker compose run --rm rag-api python -m app.ingest
     ```

4. Query the API:

   ```bash
   curl -X POST http://localhost:5100/query \
     -H 'Content-Type: application/json' \
     -d '{"question":"What is the refund policy?"}'
   ```

5. Open the Web UI at `http://localhost:5100/` or the metrics dashboard at `http://localhost:5100/dashboard`.

## Storage, Volumes & Host Overrides

By default, all services (`rag-api`, `trilium-sync`, `mcp-server`) run entirely from the built container image and share four Docker-managed named volumes:

| Env Override | Default Named Volume | Container Mount | Contents |
| :--- | :--- | :--- | :--- |
| `DOCS_VOLUME` | `rag_docs` | `/app/docs` | Markdown documents (including `docs/trilium/`). |
| `FAISS_INDEX_VOLUME` | `rag_faiss_index` | `/app/faiss_index` | Versioned FAISS snapshots (`generations/`, `CURRENT`, `PREVIOUS`). |
| `METRICS_VOLUME` | `rag_metrics` | `/app/metrics` | SQLite WAL performance metrics (`metrics.db`). |
| `RUNTIME_VOLUME` | `rag_runtime` | `/app/rag_runtime` | Semantic cache (`faiss_cache/`), locks (`ingest.lock`, `cache.lock`, `trilium-sync.lock`), and `trilium.json`. |

### Mounting Directories from the Host (Optional)

To read or store any of these directories on the host instead of a Docker volume, set the corresponding variable in `.env` using a relative path starting with `./` or an absolute path starting with `/` (this applies automatically to all three services so they never diverge):

```dotenv
DOCS_VOLUME=./docs
# Or an absolute path:
# DOCS_VOLUME=/path/on/host/docs
```

Then recreate the containers (`docker compose up -d`).

### Operational & Locking Rules

- Keep **`/app/rag_runtime`** mounted as a single parent volume. Do **not** mount `/app/rag_runtime/faiss_cache` or individual lock files as separate volumes: the semantic cache directory is swapped atomically by rename.
- Legacy standalone `faiss_cache/` directories can be discarded (never copy a cache while in use). Preserve `faiss_index/` and its snapshots.
- Do **not** use symlinks inside `docs/trilium/` or its files.
- File locks coordinate processes on a single host/Docker daemon filesystem only; they do not coordinate independent hosts.
- **Running CLI/MCP directly on the host**: if you run Python processes outside Docker against the same index managed by Compose, you must bind-mount all four volumes to the host (`DOCS_VOLUME=./docs`, `FAISS_INDEX_VOLUME=./faiss_index`, `METRICS_VOLUME=./metrics`, `RUNTIME_VOLUME=./rag_runtime`), create `rag_runtime/` first, and set these overrides in `.env`:

  ```dotenv
  CACHE_PATH=rag_runtime/faiss_cache
  CACHE_LOCK_PATH=rag_runtime/cache.lock
  LOCK_PATH=rag_runtime/ingest.lock
  METRICS_PATH=metrics
  ```

  Without overrides, local processes fall back to legacy defaults (`faiss_cache/`, `.faiss_cache.lock`, `.ingest.lock`). Never run two writers against the same index with different lock file paths. To run `python -m app.trilium_sync` locally outside Docker, export the variables from `.env.trilium` into your shell environment first (the CLI does not auto-load `.env.trilium`).

## Key Environment Variables

### Provider Credentials & Initial Models (`.env`)

| Variable | Required | Description |
| :--- | :--- | :--- |
| `NVIDIA_API_KEY` | Yes | NVIDIA AI Endpoints API key (embeddings and reranking). |
| `CF_ACCOUNT_ID` | Yes | Cloudflare account ID for Workers AI. |
| `CF_AI_API_TOKEN` | Yes | Cloudflare Workers AI API token. |
| `EMBEDDING_MODEL` | Yes | Initial NVIDIA embedding model identifier (e.g. `nvidia/nemotron-3-embed-1b` in `.env.example`). |
| `CHAT_MODEL` | Yes | Initial Cloudflare Workers AI chat model (e.g. `@cf/mistralai/mistral-small-3.1-24b-instruct` in `.env.example`). |
| `RERANK_MODEL` | No | Initial NVIDIA reranking model (e.g. `nvidia/nemotron-3.5-rerank-8b` in `.env.example`; empty disables reranking). |
| `RERANK_BASE_URL` | When reranking | Base URL for the NVIDIA retrieval reranker endpoint (`https://ai.api.nvidia.com/v1/retrieval` in `.env.example`). |

### Runtime & Tuning Defaults (`.env` — loaded from `.env`, overridable via Runtime Config API/MCP)

All runtime, retrieval, chunking, cache, and metrics defaults are defined in `.env` (starting from `.env.example`) rather than hardcoded in code.

| Variable | `.env.example` Default | Description |
| :--- | :--- | :--- |
| `CHAT_TEMPERATURE` | `0.1` | LLM generation temperature (`0.0`–`2.0`). |
| `CHAT_MAX_TOKENS` | `2048` | Maximum output tokens generated by Cloudflare Workers AI (`1`–`32768`, e.g. `1024` or `2048`). |
| `RAG_LANGUAGE` | `pt` | Prompt and fallback language: `pt`, `en`, or `auto` (answer in the question's language). |
| `RAG_PROMPT_TEMPLATE` | *(empty)* | Optional custom prompt template override (must include `{context}` and `{question}`). |
| `BM25_STOPWORDS` | `auto` | BM25 stopword set: `auto` (follows `RAG_LANGUAGE`, using `pt+en` for `auto`), `pt`, `en`, `pt,en`, or `none`. |
| `RERANK_TOP_N` | `5` | Maximum chunks kept after reranking. |
| `RERANK_SCORE_THRESHOLD` | `-1.0` | Minimum reranker logit score. |
| `HYBRID_SEARCH_K` | `10` | Candidates fetched from FAISS and BM25 before RRF fusion. |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `100` | Markdown chunk size and overlap in characters. |
| `CACHE_ENABLED` | `true` | Enable or disable semantic caching. |
| `CACHE_DISTANCE_THRESHOLD` | `0.70` | Maximum L2 distance for a semantic cache hit. |
| `CACHE_TTL_SECONDS` | `3600` | Semantic cache entry lifetime in seconds. |
| `CACHE_CLEANUP_INTERVAL` | `30` | Interval in seconds between cache expiration checks. |
| `CACHE_FLUSH_BATCH_SIZE` / `CACHE_FLUSH_INTERVAL` | `10` / `30` | Dirty operations / max seconds before flushing cache changes to disk. |
| `METRICS_ENABLED` / `METRICS_RETENTION_DAYS` | `true` / `90` | Toggle SQLite metrics and set retention window. |
| `API_BIND_HOST` / `MCP_BIND_HOST` | `127.0.0.1` / `127.0.0.1` | Host interfaces for Compose ports `5100` (`rag-api`) and `8000` (`mcp-server`). |
| `MCP_TRANSPORT` / `MCP_HOST` / `MCP_PORT` | `stdio` / `127.0.0.1` / `8000` | MCP transport mode (`stdio`, `http`, `streamable-http`, `sse`) and container bind address. |
| `DOCS_VOLUME` / `FAISS_INDEX_VOLUME` / `METRICS_VOLUME` / `RUNTIME_VOLUME` | `rag_docs` / `rag_faiss_index` / `rag_metrics` / `rag_runtime` | Docker Compose volumes; override with `./...` or `/...` to bind-mount from the host. |

### API Authentication (`.env.api`, optional — `rag-api` only)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `API_TOKEN` | *(unset)* | Full read/write (`admin`) Bearer token for `rag-api` (keep exclusively in `.env.api`). |
| `API_READONLY_TOKEN` | *(unset)* | Read-only Bearer token for `rag-api` (`GET /config`, `GET /documents*`, `GET /metrics/*`, `POST /query`). |
| `API_REQUIRE_AUTH` | `false` | When `true`, `rag-api` fails closed at startup if neither token is configured. |

### MCP Authentication (`.env.mcp` — `mcp-server` only)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MCP_API_TOKEN` | *(unset)* | Full read/write (`admin`) Bearer token for HTTP MCP (keep exclusively in `.env.mcp`). |
| `MCP_READONLY_TOKEN` | *(unset)* | Read-only Bearer token for HTTP MCP search/retrieval. |
| `MCP_ALLOW_UNAUTHENTICATED` | `false` | Explicit opt-out for isolated unauthenticated HTTP testing. |

### Trilium Sync (`.env.trilium`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `TRILIUM_URL` | *(required)* | Base Trilium URL without `/etapi`, reachable from the sync container. |
| `TRILIUM_TOKEN` | *(required)* | ETAPI token (keep exclusively in `.env.trilium`). |
| `TRILIUM_LABEL` | `ragSource` | Label name selecting notes (owned or inherited). |
| `TRILIUM_SYNC_INTERVAL_SECONDS` | `300` | Delay between sync cycles in seconds. |
| `TRILIUM_TIMEOUT_SECONDS` | `30` | HTTP connect/read timeout for ETAPI requests. |
| `TRILIUM_MAX_NOTES` | `10000` | Upper bound on returned search results before failing closed. |
| `TRILIUM_STATE_PATH` | `rag_runtime/trilium.json` | Path to the sync manifest and journal file. |

## Project Structure

```text
.
├── app/
│   ├── config.py          # Environment loading, validation, provider factories
│   ├── ingest.py          # Incremental Markdown chunking, batched embeddings, doc import/delete
│   ├── storage.py         # Atomic FAISS snapshots, CURRENT/PREVIOUS pointers, rollback
│   ├── retriever.py       # VersionedRetriever, in-memory Okapi BM25, RRF hybrid search
│   ├── rag.py             # Reranking, prompt assembly, LLM chain, query orchestration
│   ├── cache.py           # Generation-aware FAISS semantic cache with batched disk flushes
│   ├── metrics.py         # Async SQLite WAL metrics writer and aggregation queries
│   ├── main.py            # FastAPI app, REST endpoints, static UI routes
│   ├── api_auth.py        # Optional Bearer auth middleware and admin/readonly RBAC for rag-api
│   ├── mcp_auth.py        # Fail-closed Bearer auth middleware and admin/readonly RBAC for MCP
│   ├── trilium_client.py  # Fail-closed, read-only Trilium ETAPI client + HTML-to-MD conversion
│   ├── trilium_sync.py    # Journaled Trilium mirror loop and CLI (--once, --dry-run)
│   └── static/            # Web chat UI (index.html) and metrics dashboard (metrics.html)
├── mcp_server.py          # FastMCP server (stdio / HTTP) sharing app/ directly
├── docker-compose.yml     # rag-api (default), trilium-sync (profile: trilium), mcp-server (profile: mcp)
├── Dockerfile             # Python 3.14-slim image shared by all services
└── tests/                 # Offline pytest suite (Compose, MCP, runtime paths, Trilium sync)
```

## Offline Tests

Install development dependencies and run the test suite:

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

Compose tests run against temporary directories with empty variables and make no network calls to Trilium or AI providers. `docker compose config --quiet` does not require a running Docker daemon. Container builds, live ETAPI smoke tests, and deployment require separate configuration and authorization.
