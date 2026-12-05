from __future__ import annotations

import base64
import binascii
import logging
import os
import sys
from pathlib import Path
from typing import Any

# Ensure the app module is importable
sys.path.insert(0, str(Path(__file__).parent))

from fastmcp import FastMCP

from app import metrics
from app.audit_log import audit_operation, query_fingerprint
from app.cache import clear_cache, invalidate_cache
from app.config import (
    CONFIG_KEYS,
    get_default_config,
    get_runtime_config,
    reset_runtime_config,
    save_runtime_config,
    update_runtime_config,
)
from app.ingest import (
    _MAX_IMPORT_FILE_BYTES,
    _MAX_IMPORT_TOTAL_BYTES,
    _run as run_ingest,
    count_documents,
    delete_document_target,
    list_documents as ingest_list_documents,
    read_document_content,
    save_imported_documents,
)
from app.mcp_auth import (
    BearerAuthMiddleware,
    MCPAuthPolicy,
    get_current_actor,
    load_auth_policy,
    require_admin,
)
import app.rag as rag_module
from app.rag import (
    answer_with_sources,
    embeddings,
    rerank_documents,
    retriever_manager,
    semantic_cache,
    sync_runtime_components,
    sync_runtime_components_if_changed,
)

log = logging.getLogger(__name__)

mcp = FastMCP("pocket-rag")
_ACTIVE_MCP_TRANSPORT = "stdio"


def _audit_mcp(
    action: str,
    *,
    kind: str = "tool",
    details: dict[str, Any] | None = None,
):
    merged = {"kind": kind}
    if details:
        merged.update(details)
    return audit_operation(
        "mcp",
        action,
        actor=get_current_actor(default_transport=_ACTIVE_MCP_TRANSPORT),
        details=merged,
    )


def _summarize_config_updates(updates: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(updates, dict) or not updates:
        return {}
    safe: dict[str, Any] = {}
    for key, val in updates.items():
        if key == "RAG_PROMPT_TEMPLATE" and isinstance(val, str):
            safe[key] = {"len": len(val)}
        else:
            safe[key] = val
    return {"updated_keys": sorted(str(k) for k in updates), "updates": safe}

_READ_ONLY_LOCAL = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}
_READ_ONLY_EXTERNAL = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": False,
    "openWorldHint": True,
}
_WRITE_IDEMPOTENT = {
    "readOnlyHint": False,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}
_DESTRUCTIVE_IDEMPOTENT = {
    "readOnlyHint": False,
    "destructiveHint": True,
    "idempotentHint": True,
    "openWorldHint": False,
}
_DESTRUCTIVE_NON_IDEMPOTENT = {
    "readOnlyHint": False,
    "destructiveHint": True,
    "idempotentHint": False,
    "openWorldHint": False,
}


def _health_payload() -> dict[str, Any]:
    version, store = retriever_manager.snapshot()
    return {
        "status": "ok",
        "generation": version,
        "vectors": 0 if store is None else store.index.ntotal,
        "cache_entries": semantic_cache.entry_count(),
        "docs_count": count_documents(),
    }


def _sync_runtime_components() -> dict[str, Any]:
    global embeddings
    before = rag_module.embeddings
    cfg = sync_runtime_components()
    if rag_module.embeddings is not before:
        embeddings = rag_module.embeddings
    return cfg


def _sync_runtime_components_if_changed() -> dict[str, Any]:
    global embeddings
    before = rag_module.embeddings
    cfg = sync_runtime_components_if_changed()
    if rag_module.embeddings is not before:
        embeddings = rag_module.embeddings
    return cfg


def _config_payload() -> dict[str, Any]:
    current = _sync_runtime_components_if_changed()
    version, store = retriever_manager.snapshot()
    return {
        "current": current,
        "defaults": get_default_config(),
        "status": {
            "generation": version,
            "vectors": 0 if store is None else store.index.ntotal,
            "cache_entries": semantic_cache.entry_count(),
            "docs_count": count_documents(),
        },
    }


def _documents_payload() -> dict[str, Any]:
    version, store = retriever_manager.snapshot()
    info = ingest_list_documents()
    return {
        **info,
        "status": {
            "generation": version,
            "vectors": 0 if store is None else store.index.ntotal,
            "cache_entries": semantic_cache.entry_count(),
            "docs_count": info["total_files"],
        },
    }


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def health_check() -> dict[str, Any]:
    """Check the RAG system health: index status, cache, and document counts."""
    with _audit_mcp("health_check") as audit:
        payload = _health_payload()
        audit["details"].update(
            generation=payload["generation"],
            vectors=payload["vectors"],
            docs_count=payload["docs_count"],
        )
        return payload


@mcp.tool(annotations=_READ_ONLY_EXTERNAL)
def query_rag(
    question: str,
    config_overrides: dict[str, Any] | None = None,
    debug: bool = False,
) -> dict[str, Any]:
    """Query the RAG system with a natural language question.

    Args:
        question: The question to ask the RAG system.
        config_overrides: Optional runtime config overrides (e.g., chat_model, temperature, rerank_top_n).
        debug: Whether to include diagnostic information in the response.

    Returns:
        Answer with sources, cache status, and optional diagnostics.
    """
    init_details = {
        **query_fingerprint(question),
        "debug": bool(debug),
        "override_keys": (
            sorted(str(k) for k in config_overrides)
            if isinstance(config_overrides, dict)
            else []
        ),
    }
    with _audit_mcp("query_rag", details=init_details) as audit:
        result = answer_with_sources(
            question, debug=debug, config_overrides=config_overrides
        )
        audit["details"].update(
            cached=bool(result.get("cached")),
            sources_count=len(result.get("sources") or []),
            answer_len=len(result.get("answer") or ""),
        )
        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "cached": result["cached"],
            "diagnostics": result.get("diagnostics"),
        }


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def search_chunks(
    query: str,
    k: int = 8,
    mode: str = "hybrid",
    rerank: bool = False,
    source: str | None = None,
    max_chars: int = 1500,
) -> dict[str, Any]:
    """Direct index search (FAISS/BM25): returns raw chunks WITHOUT calling the answer LLM.

    Use this to research on your own and read the original text; faster and
    cheaper than query_rag. Use get_document_content to read a whole file.

    Args:
        query: Search text.
        k: Number of chunks to return (1-50).
        mode: "hybrid" (FAISS + BM25 via RRF), "vector" (FAISS only) or "keyword" (BM25 only).
        rerank: Also apply the reranker (extra latency; hybrid/vector/keyword results are reordered).
        source: Optional substring filter on the source file path.
        max_chars: Truncate each chunk's text to this size (0 = full chunk).
    """
    init_details = {
        **query_fingerprint(query),
        "k": k,
        "mode": mode,
        "rerank": bool(rerank),
        "source_filter": source,
        "max_chars": max_chars,
    }
    with _audit_mcp("search_chunks", details=init_details) as audit:
        if mode not in ("hybrid", "vector", "keyword"):
            raise ValueError("mode must be 'hybrid', 'vector' or 'keyword'")
        k = max(1, min(int(k), 50))
        fetch_k = k * 4 if source else k
        version, store, bm25 = retriever_manager.snapshot_with_bm25()
        if store is None or store.index.ntotal == 0:
            audit["details"].update(generation=version, count=0)
            return {"generation": version, "count": 0, "chunks": []}

        cfg = _sync_runtime_components_if_changed()
        if mode == "hybrid":
            pairs = retriever_manager.hybrid_search(
                query, k=fetch_k, rrf_k=int(cfg["RRF_K"]), store=store, bm25=bm25
            )
            docs = [d for d, _ in pairs]
        elif mode == "vector":
            docs = []
            for d, dist in store.similarity_search_with_score_by_vector(
                embeddings.embed_query(query), k=fetch_k
            ):
                docs.append(
                    d.model_copy(
                        update={"metadata": {**d.metadata, "vector_distance": round(float(dist), 4)}}
                    )
                )
        else:
            docs = []
            for d, score in (bm25.search(query, k=fetch_k) if bm25 is not None else []):
                docs.append(
                    d.model_copy(
                        update={"metadata": {**d.metadata, "bm25_score": round(float(score), 4)}}
                    )
                )

        if source:
            needle = source.lower()
            docs = [
                d for d in docs
                if needle in str(d.metadata.get("source_file") or d.metadata.get("source") or "").lower()
            ]
        if rerank and docs:
            docs = rerank_documents(
                query, docs, top_n=k, score_threshold=0.0,
                rerank_model=str(cfg["RERANK_MODEL"]),
            )
        docs = docs[:k]

        chunks = []
        for rank, d in enumerate(docs, start=1):
            m = d.metadata or {}
            text = d.page_content
            truncated = bool(max_chars) and len(text) > max_chars
            chunks.append(
                {
                    "rank": rank,
                    "chunk_id": m.get("chunk_id") or getattr(d, "id", None),
                    "source": m.get("source_file") or m.get("source"),
                    "section": m.get("section"),
                    "scores": {
                        key: m.get(key)
                        for key in ("relevance_score", "rrf_score", "vector_distance", "bm25_score")
                        if m.get(key) is not None
                    },
                    "text": text[:max_chars] if truncated else text,
                    "truncated": truncated,
                }
            )
        audit["details"].update(generation=version, count=len(chunks))
        return {"generation": version, "mode": mode, "count": len(chunks), "chunks": chunks}


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def get_config() -> dict[str, Any]:
    """Get the current runtime configuration, defaults, and system status."""
    with _audit_mcp("get_config") as audit:
        payload = _config_payload()
        audit["details"].update(
            generation=payload["status"]["generation"],
            docs_count=payload["status"]["docs_count"],
        )
        return payload


@mcp.tool(annotations=_WRITE_IDEMPOTENT)
def set_config(updates: dict[str, Any]) -> dict[str, Any]:
    """Update runtime configuration and sync components.

    Args:
        updates: Configuration keys to update (e.g., {"CHAT_TEMPERATURE": 0.5, "RERANK_TOP_N": 10}).
                 Valid keys: CACHE_ENABLED, CACHE_DISTANCE_THRESHOLD, CACHE_TTL_SECONDS,
                 CACHE_CLEANUP_INTERVAL, CACHE_FLUSH_BATCH_SIZE, CACHE_FLUSH_INTERVAL,
                 RERANK_TOP_N, RERANK_SCORE_THRESHOLD, RERANK_MODEL, HYBRID_SEARCH_K,
                 RRF_K, CHAT_TEMPERATURE, CHAT_MAX_TOKENS, CHAT_MODEL, RAG_LANGUAGE,
                 RAG_PROMPT_TEMPLATE, BM25_STOPWORDS, CHUNK_SIZE, CHUNK_OVERLAP,
                 EMBEDDING_MODEL

    Returns:
        Updated configuration and defaults.
    """
    with _audit_mcp("set_config", details=_summarize_config_updates(updates)):
        require_admin("set_config")
        try:
            update_runtime_config(updates)
            current = _sync_runtime_components()
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return {"current": current, "defaults": get_default_config()}


@mcp.tool(annotations=_DESTRUCTIVE_IDEMPOTENT)
def reset_config() -> dict[str, Any]:
    """Reset runtime configuration to defaults and sync components."""
    with _audit_mcp("reset_config", details={"reset_to_defaults": True}):
        require_admin("reset_config")
        reset_runtime_config()
        current = _sync_runtime_components()
        return {"current": current, "defaults": get_default_config()}


@mcp.tool(annotations=_WRITE_IDEMPOTENT)
def save_config(updates: dict[str, Any] | None = None) -> dict[str, Any]:
    """Persist runtime configuration overrides to the shared runtime_config.json file.

    Args:
        updates: Optional configuration updates to apply before saving.
    """
    with _audit_mcp("save_config", details=_summarize_config_updates(updates)) as audit:
        require_admin("save_config")
        try:
            if updates:
                update_runtime_config(updates)
                _sync_runtime_components()
            saved_path = save_runtime_config()
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        except OSError as exc:
            raise OSError(f"Failed to write runtime config: {exc}") from exc
        audit["details"]["saved_path"] = str(saved_path)
        return {"status": "saved", "path": str(saved_path), "current": get_runtime_config()}


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def get_metrics_summary(range: str = "24h") -> dict[str, Any]:
    """Performance metrics (latency per stage, cache hit rate, errors).

    Args:
        range: One of 1h, 6h, 24h, 7d, 30d, 90d, all.
    """
    with _audit_mcp("get_metrics_summary", details={"range": range}):
        return metrics.summary(range)


@mcp.tool(annotations=_DESTRUCTIVE_IDEMPOTENT)
def clear_semantic_cache() -> dict[str, Any]:
    """Clear the semantic cache completely."""
    with _audit_mcp("clear_semantic_cache") as audit:
        require_admin("clear_semantic_cache")
        clear_cache()
        entries = semantic_cache.entry_count()
        audit["details"]["cache_entries_after"] = entries
        return {"status": "cleared", "cache_entries": entries}


@mcp.tool(annotations=_DESTRUCTIVE_IDEMPOTENT)
def invalidate_cache_sources(
    source_ids: list[str], clear_all: bool = False
) -> dict[str, Any]:
    """Invalidate cached entries matching specific source IDs.

    Args:
        source_ids: List of source chunk IDs to invalidate.
        clear_all: If True, clears the entire cache instead of selective invalidation.
    """
    init_details = {
        "source_ids_count": len(source_ids) if isinstance(source_ids, list) else 0,
        "clear_all": bool(clear_all),
    }
    with _audit_mcp("invalidate_cache_sources", details=init_details) as audit:
        require_admin("invalidate_cache_sources")
        invalidate_cache(set(source_ids), clear_all)
        entries = semantic_cache.entry_count()
        audit["details"]["cache_entries_after"] = entries
        return {"status": "invalidated", "cache_entries": entries}


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def list_documents() -> dict[str, Any]:
    """List all indexed documents with metadata and system status."""
    with _audit_mcp("list_documents") as audit:
        payload = _documents_payload()
        audit["details"].update(
            total_files=payload["total_files"],
            indexed_files=payload["indexed_files"],
        )
        return payload


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def get_document_content(path: str) -> dict[str, Any]:
    """Get the content of a specific document by path.

    Args:
        path: Relative path to the document within the docs folder.
    """
    with _audit_mcp("get_document_content", details={"path": path}) as audit:
        try:
            doc = read_document_content(path)
            audit["details"]["size_bytes"] = doc.get("size_bytes")
            return doc
        except FileNotFoundError as exc:
            raise FileNotFoundError(str(exc)) from exc
        except ValueError as exc:
            raise ValueError(str(exc)) from exc


def _max_base64_length(max_bytes: int) -> int:
    return ((max_bytes + 2) // 3) * 4


def _decode_base64_uploads(
    files: list[dict[str, Any]],
    *,
    max_file_bytes: int = _MAX_IMPORT_FILE_BYTES,
    max_total_bytes: int = _MAX_IMPORT_TOTAL_BYTES,
) -> list[tuple[str, bytes]]:
    if not isinstance(files, list) or not files:
        raise ValueError("files must be a non-empty list")

    max_file_b64 = _max_base64_length(max_file_bytes)
    total_estimated_bytes = 0
    total_decoded_bytes = 0
    uploads: list[tuple[str, bytes]] = []

    for f in files:
        if not isinstance(f, dict):
            raise ValueError(
                "Each file must have 'filename' and 'content' (base64)"
            )
        filename = f.get("filename", "")
        content_b64 = f.get("content", "")
        if (
            not isinstance(filename, str)
            or not filename.strip()
            or not isinstance(content_b64, str)
            or not content_b64
        ):
            raise ValueError(
                "Each file must have 'filename' and 'content' (base64)"
            )

        if len(content_b64) > max_file_b64:
            raise ValueError(
                f"Base64 payload for '{filename}' exceeds the {max_file_bytes} byte limit"
            )
        padding = (
            2
            if content_b64.endswith("==")
            else (1 if content_b64.endswith("=") else 0)
        )
        estimated_bytes = max(0, (len(content_b64) * 3) // 4 - padding)
        if estimated_bytes > max_file_bytes:
            raise ValueError(
                f"Base64 payload for '{filename}' exceeds the {max_file_bytes} byte limit"
            )
        total_estimated_bytes += estimated_bytes
        if total_estimated_bytes > max_total_bytes:
            raise ValueError(
                f"Total base64 payload exceeds the {max_total_bytes} byte limit"
            )

        try:
            decoded = base64.b64decode(content_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(
                f"Invalid base64 content for '{filename}': {exc}"
            ) from exc

        if len(decoded) > max_file_bytes:
            raise ValueError(
                f"Decoded payload for '{filename}' exceeds the {max_file_bytes} byte limit"
            )
        total_decoded_bytes += len(decoded)
        if total_decoded_bytes > max_total_bytes:
            raise ValueError(
                f"Total decoded payload exceeds the {max_total_bytes} byte limit"
            )
        uploads.append((filename, decoded))

    return uploads


@mcp.tool(annotations=_DESTRUCTIVE_NON_IDEMPOTENT)
def import_documents(
    files: list[dict[str, Any]],
    subpath: str = "",
    overwrite: bool = True,
    auto_ingest: bool = True,
) -> dict[str, Any]:
    """Import documents into the RAG system.

    Args:
        files: List of dicts with "filename" and "content" (base64 encoded).
        subpath: Optional subdirectory within docs folder.
        overwrite: Whether to overwrite existing files.
        auto_ingest: Whether to trigger ingestion after import.

    Returns:
        Import results with ingestion status and system info.
    """
    filenames = [
        str(f.get("filename", ""))
        for f in (files if isinstance(files, list) else [])
        if isinstance(f, dict)
    ]
    init_details = {
        "file_count": len(files) if isinstance(files, list) else 0,
        "filenames": filenames,
        "subpath": subpath,
        "overwrite": bool(overwrite),
        "auto_ingest": bool(auto_ingest),
    }
    with _audit_mcp("import_documents", details=init_details) as audit:
        require_admin("import_documents")
        from filelock import FileLock, Timeout

        from app.config import LOCK_PATH

        try:
            uploads = _decode_base64_uploads(files)
            audit["details"]["decoded_bytes"] = sum(len(raw) for _, raw in uploads)

            with FileLock(str(LOCK_PATH), timeout=10):
                saved_paths = save_imported_documents(
                    uploads, subpath=subpath, overwrite=overwrite
                )
                if auto_ingest:
                    run_ingest()

            version, store, _ = retriever_manager.snapshot_with_bm25()
            docs_info = ingest_list_documents()
            audit["details"].update(
                imported_count=len(saved_paths),
                imported_files=saved_paths,
                generation=version,
                vectors=0 if store is None else store.index.ntotal,
            )
            return {
                "status": "ok",
                "imported_count": len(saved_paths),
                "imported_files": saved_paths,
                "ingested": auto_ingest,
                "generation": version,
                "vectors": 0 if store is None else store.index.ntotal,
                "cache_entries": semantic_cache.entry_count(),
                "docs_count": docs_info["total_files"],
                "documents": docs_info,
            }
        except Timeout as exc:
            raise TimeoutError("Another ingestion is in progress. Wait and retry.") from exc
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        except Exception as exc:
            raise RuntimeError(f"Failed to import documents: {exc}") from exc


@mcp.tool(annotations=_DESTRUCTIVE_NON_IDEMPOTENT)
def delete_document(path: str) -> dict[str, Any]:
    """Delete a document and re-ingest the index.

    Args:
        path: Relative path to the document within the docs folder.
    """
    with _audit_mcp("delete_document", details={"path": path}) as audit:
        require_admin("delete_document")
        from filelock import FileLock, Timeout

        from app.config import LOCK_PATH

        try:
            with FileLock(str(LOCK_PATH), timeout=10):
                deleted_path, deleted_count = delete_document_target(path)
                run_ingest()

            version, store, _ = retriever_manager.snapshot_with_bm25()
            docs_info = ingest_list_documents()
            audit["details"].update(
                deleted=deleted_path,
                deleted_count=deleted_count,
                generation=version,
                vectors=0 if store is None else store.index.ntotal,
            )
            return {
                "status": "ok",
                "deleted": deleted_path,
                "deleted_count": deleted_count,
                "generation": version,
                "vectors": 0 if store is None else store.index.ntotal,
                "cache_entries": semantic_cache.entry_count(),
                "docs_count": docs_info["total_files"],
                "documents": docs_info,
            }
        except Timeout as exc:
            raise TimeoutError("Another ingestion is in progress. Wait and retry.") from exc
        except FileNotFoundError as exc:
            raise FileNotFoundError(str(exc)) from exc
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        except Exception as exc:
            raise RuntimeError(f"Failed to delete document: {exc}") from exc


@mcp.tool(annotations=_WRITE_IDEMPOTENT)
def trigger_ingest(config_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Trigger a full re-ingestion of all documents.

    Args:
        config_overrides: Optional runtime config updates before ingestion.
    """
    with _audit_mcp(
        "trigger_ingest", details=_summarize_config_updates(config_overrides)
    ) as audit:
        require_admin("trigger_ingest")
        from filelock import FileLock, Timeout

        from app.config import LOCK_PATH

        try:
            if config_overrides:
                update_runtime_config(config_overrides)
                _sync_runtime_components()

            with FileLock(str(LOCK_PATH), timeout=0):
                run_ingest()

            version, store, _ = retriever_manager.snapshot_with_bm25()
            docs_count = count_documents()
            audit["details"].update(
                generation=version,
                vectors=0 if store is None else store.index.ntotal,
                docs_count=docs_count,
            )
            return {
                "status": "ok",
                "generation": version,
                "vectors": 0 if store is None else store.index.ntotal,
                "cache_entries": semantic_cache.entry_count(),
                "docs_count": docs_count,
            }
        except Timeout as exc:
            raise TimeoutError("Another ingestion is already running.") from exc
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        except Exception as exc:
            raise RuntimeError(f"Failed to run ingestion: {exc}") from exc


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def get_valid_config_keys() -> dict[str, Any]:
    """Get the list of valid configuration keys with their current values."""
    with _audit_mcp("get_valid_config_keys", details={"key_count": len(CONFIG_KEYS)}):
        return {"valid_keys": list(CONFIG_KEYS), "current": get_runtime_config()}


@mcp.resource("pocket-rag://config")
def config_resource() -> dict[str, Any]:
    """Current RAG configuration as a discoverable resource."""
    with _audit_mcp("resource:pocket-rag://config", kind="resource"):
        return _config_payload()


@mcp.resource("pocket-rag://documents")
def documents_resource() -> dict[str, Any]:
    """List of indexed documents as a discoverable resource."""
    with _audit_mcp("resource:pocket-rag://documents", kind="resource") as audit:
        payload = _documents_payload()
        audit["details"]["total_files"] = payload["total_files"]
        return payload


@mcp.resource("pocket-rag://health")
def health_resource() -> dict[str, Any]:
    """System health as a discoverable resource."""
    with _audit_mcp("resource:pocket-rag://health", kind="resource") as audit:
        payload = _health_payload()
        audit["details"]["generation"] = payload["generation"]
        return payload


@mcp.prompt
def rag_query_prompt(question: str) -> str:
    """Prompt template for asking the RAG system a question with context."""
    return f"""Use the pocket-rag system to answer this question:

{question}

The system will retrieve relevant documents, rerank them, and generate a cited answer."""


def build_http_app(transport: str, policy: MCPAuthPolicy) -> Any:
    """Create the ASGI application for HTTP MCP transports with optional Bearer auth."""
    http_transport = "streamable-http" if transport == "http" else transport
    app = mcp.http_app(transport=http_transport)
    return BearerAuthMiddleware(app, policy, transport=http_transport)


def main() -> int:
    global _ACTIVE_MCP_TRANSPORT
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    transport = os.getenv("MCP_TRANSPORT", "stdio").strip().lower()
    try:
        policy = load_auth_policy(transport)
    except ValueError as exc:
        log.error("Invalid MCP server configuration: %s", exc)
        return 2

    _ACTIVE_MCP_TRANSPORT = transport
    if transport == "stdio":
        mcp.run()
        return 0

    import uvicorn

    host = os.getenv("MCP_HOST", "127.0.0.1")
    port = int(os.getenv("MCP_PORT", "8000"))
    if policy.enforced:
        roles = [
            name
            for name, present in (
                ("admin", policy.admin_token is not None),
                ("readonly", policy.readonly_token is not None),
            )
            if present
        ]
        log.info(
            "Starting MCP HTTP server with Bearer authentication (roles: %s)",
            ", ".join(roles),
        )
    else:
        log.warning(
            "Starting MCP HTTP server WITHOUT authentication "
            "(MCP_ALLOW_UNAUTHENTICATED=true)"
        )
    app = build_http_app(transport, policy)
    uvicorn.run(app, host=host, port=port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
