from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from filelock import FileLock, Timeout
from pydantic import BaseModel

from app import audit_log, metrics
from app.api_auth import (
    APIBearerAuthMiddleware,
    get_current_api_actor,
    load_api_auth_policy,
)
from app.audit_log import audit_operation, query_fingerprint
from app.cache import clear_cache
from app.config import (
    LOCK_PATH,
    get_default_config,
    get_runtime_config,
    reset_runtime_config,
    save_runtime_config,
    update_runtime_config,
)
from app.ingest import (
    _run as run_ingest,
    count_documents,
    delete_document_target,
    list_documents,
    read_document_content,
    save_imported_documents,
)
from app.rag import (
    answer_with_sources,
    retriever_manager,
    semantic_cache,
    sync_runtime_components,
    sync_runtime_components_if_changed,
)

log = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if api_auth_policy.enforced:
        roles = [
            name
            for name, present in (
                ("admin", api_auth_policy.admin_token is not None),
                ("readonly", api_auth_policy.readonly_token is not None),
            )
            if present
        ]
        log.info(
            "Startup: API Bearer authentication enabled (roles: %s)",
            ", ".join(roles),
        )
    else:
        log.info(
            "Startup: API authentication disabled "
            "(no API_TOKEN/API_READONLY_TOKEN configured; bind to localhost or protect via reverse proxy)"
        )
    try:
        version, store, _ = retriever_manager.snapshot_with_bm25()
        vectors = 0 if store is None else store.index.ntotal
        log.info("Startup: snapshot=%s (%s vetores)", version, vectors)
    except Exception:
        log.warning("Startup: falha ao pré-carregar índice RAG", exc_info=True)
    try:
        cached_count = semantic_cache.preload()
        log.info("Startup: cache semântico pré-carregado (%s entradas)", cached_count)
    except Exception:
        log.warning("Startup: falha ao pré-carregar cache semântico", exc_info=True)
    try:
        yield
    finally:
        try:
            semantic_cache.flush()
        except Exception:
            log.exception("Shutdown: falha ao persistir cache semântico")
        metrics.flush()


api_auth_policy = load_api_auth_policy()
app = FastAPI(title="Pocket RAG", lifespan=lifespan)
app.add_middleware(APIBearerAuthMiddleware, policy=api_auth_policy)


class Query(BaseModel):
    question: str
    config: dict[str, Any] | None = None


def _audit_api(action: str, details: dict[str, Any] | None = None):
    return audit_operation(
        "api",
        action,
        actor=get_current_api_actor(),
        details=details,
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


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC_DIR / "metrics.html")


@app.get("/metrics/summary")
def metrics_summary(range: str = "24h"):
    try:
        return metrics.summary(range)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/metrics/timeseries")
def metrics_timeseries(range: str = "24h"):
    try:
        return metrics.timeseries(range)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/audit")
def get_audit_log(
    source: str | None = None,
    action: str | None = None,
    status: str | None = None,
    actor_role: str | None = None,
    range: str = "24h",
    search: str | None = None,
    limit: int = 100,
    offset: int = 0,
    order: str = "desc",
):
    try:
        return audit_log.query_operations(
            source=source,
            action=action,
            status=status,
            actor_role=actor_role,
            range_name=range,
            search=search,
            limit=limit,
            offset=offset,
            order=order,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/audit/verify")
def verify_audit_log():
    with _audit_api("GET /audit/verify") as audit:
        report = audit_log.verify_chain()
        audit["details"].update(
            valid=report["valid"],
            total_entries=report["total_entries"],
            error_count=report["error_count"],
        )
        return report


@app.get("/health")
def health():
    version, store = retriever_manager.snapshot()
    return {
        "status": "ok",
        "generation": version,
        "vectors": 0 if store is None else store.index.ntotal,
        "cache_entries": semantic_cache.entry_count(),
        "docs_count": count_documents(),
    }


@app.get("/config")
def get_config():
    with _audit_api("GET /config") as audit:
        current = sync_runtime_components_if_changed()
        version, store = retriever_manager.snapshot()
        docs_count = count_documents()
        audit["details"].update(generation=version, docs_count=docs_count)
        return {
            "current": current,
            "defaults": get_default_config(),
            "status": {
                "generation": version,
                "vectors": 0 if store is None else store.index.ntotal,
                "cache_entries": semantic_cache.entry_count(),
                "docs_count": docs_count,
            },
        }


@app.put("/config")
@app.post("/config")
def set_config(updates: dict[str, Any], request: Request):
    method = request.method.upper()
    with _audit_api(f"{method} /config", details=_summarize_config_updates(updates)):
        try:
            update_runtime_config(updates)
            current = sync_runtime_components()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "current": current,
            "defaults": get_default_config(),
        }


@app.post("/config/reset")
def reset_config():
    with _audit_api("POST /config/reset", details={"reset_to_defaults": True}):
        reset_runtime_config()
        current = sync_runtime_components()
        return {
            "current": current,
            "defaults": get_default_config(),
        }


@app.post("/config/save-env")
def save_config_env(updates: dict[str, Any] | None = None):
    with _audit_api(
        "POST /config/save-env", details=_summarize_config_updates(updates)
    ) as audit:
        try:
            if updates:
                update_runtime_config(updates)
                sync_runtime_components()
            saved_path = save_runtime_config()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(
                status_code=500, detail=f"Falha ao gravar configuração de runtime: {exc}"
            ) from exc
        audit["details"]["saved_path"] = str(saved_path)
        return {
            "status": "saved",
            "path": str(saved_path),
            "current": get_runtime_config(),
        }


@app.post("/cache/clear")
def clear_semantic_cache():
    with _audit_api("POST /cache/clear") as audit:
        try:
            clear_cache()
        except Timeout as exc:
            raise HTTPException(
                status_code=409,
                detail="Outra operação no cache está em andamento. Tente novamente em instantes.",
            ) from exc
        entries = semantic_cache.entry_count()
        audit["details"]["cache_entries_after"] = entries
        return {
            "status": "cleared",
            "cache_entries": entries,
        }


@app.post("/ingest")
def trigger_ingest(updates: dict[str, Any] | None = None):
    with _audit_api(
        "POST /ingest", details=_summarize_config_updates(updates)
    ) as audit:
        try:
            if updates:
                update_runtime_config(updates)
                sync_runtime_components()
            with FileLock(str(LOCK_PATH), timeout=0):
                run_ingest()
            version, store, _ = retriever_manager.snapshot_with_bm25()
            docs_count = count_documents()
            vectors = 0 if store is None else store.index.ntotal
            audit["details"].update(
                generation=version, vectors=vectors, docs_count=docs_count
            )
            return {
                "status": "ok",
                "generation": version,
                "vectors": vectors,
                "cache_entries": semantic_cache.entry_count(),
                "docs_count": docs_count,
            }
        except Timeout as exc:
            raise HTTPException(
                status_code=409, detail="Outra ingestão já está em execução."
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            log.exception("Erro ao executar ingestão via API")
            raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/documents")
def get_documents():
    with _audit_api("GET /documents") as audit:
        version, store = retriever_manager.snapshot()
        info = list_documents()
        audit["details"].update(
            total_files=info["total_files"],
            indexed_files=info["indexed_files"],
            generation=version,
        )
        return {
            **info,
            "status": {
                "generation": version,
                "vectors": 0 if store is None else store.index.ntotal,
                "cache_entries": semantic_cache.entry_count(),
                "docs_count": info["total_files"],
            },
        }


@app.get("/documents/content")
def get_document_content(path: str):
    with _audit_api("GET /documents/content", details={"path": path}) as audit:
        try:
            doc = read_document_content(path)
            audit["details"]["size_bytes"] = doc.get("size_bytes")
            return doc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/documents/import")
def import_documents(
    files: list[UploadFile] = File(...),
    subpath: str = Form(""),
    overwrite: bool = Form(True),
    auto_ingest: bool = Form(True),
):
    init_details = {
        "file_count": len(files),
        "filenames": [f.filename or "" for f in files],
        "subpath": subpath,
        "overwrite": bool(overwrite),
        "auto_ingest": bool(auto_ingest),
    }
    with _audit_api("POST /documents/import", details=init_details) as audit:
        try:
            uploads: list[tuple[str, bytes]] = []
            for f in files:
                uploads.append((f.filename or "", f.file.read()))
            audit["details"]["total_bytes"] = sum(len(raw) for _, raw in uploads)

            with FileLock(str(LOCK_PATH), timeout=10):
                saved_paths = save_imported_documents(
                    uploads,
                    subpath=subpath,
                    overwrite=overwrite,
                )
                if auto_ingest:
                    run_ingest()

            version, store, _ = retriever_manager.snapshot_with_bm25()
            docs_info = list_documents()
            vectors = 0 if store is None else store.index.ntotal
            audit["details"].update(
                imported_count=len(saved_paths),
                imported_files=saved_paths,
                generation=version,
                vectors=vectors,
            )
            return {
                "status": "ok",
                "imported_count": len(saved_paths),
                "imported_files": saved_paths,
                "ingested": auto_ingest,
                "generation": version,
                "vectors": vectors,
                "cache_entries": semantic_cache.entry_count(),
                "docs_count": docs_info["total_files"],
                "documents": docs_info,
            }
        except Timeout as exc:
            raise HTTPException(
                status_code=409,
                detail="Outra ingestão está em andamento. Aguarde alguns instantes e tente novamente.",
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            log.exception("Erro ao importar documentos")
            raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/documents")
def remove_document(path: str):
    with _audit_api("DELETE /documents", details={"path": path}) as audit:
        try:
            with FileLock(str(LOCK_PATH), timeout=10):
                deleted_path, deleted_count = delete_document_target(path)
                run_ingest()

            version, store, _ = retriever_manager.snapshot_with_bm25()
            docs_info = list_documents()
            vectors = 0 if store is None else store.index.ntotal
            audit["details"].update(
                deleted=deleted_path,
                deleted_count=deleted_count,
                generation=version,
                vectors=vectors,
            )
            return {
                "status": "ok",
                "deleted": deleted_path,
                "deleted_count": deleted_count,
                "generation": version,
                "vectors": vectors,
                "cache_entries": semantic_cache.entry_count(),
                "docs_count": docs_info["total_files"],
                "documents": docs_info,
            }
        except Timeout as exc:
            raise HTTPException(
                status_code=409,
                detail="Outra ingestão está em andamento. Aguarde alguns instantes e tente novamente.",
            ) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            log.exception("Erro ao remover documento")
            raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/query")
def query_rag(query: Query):
    init_details = {
        **query_fingerprint(query.question),
        "override_keys": (
            sorted(str(k) for k in query.config)
            if isinstance(query.config, dict)
            else []
        ),
    }
    with _audit_api("POST /query", details=init_details) as audit:
        try:
            result = answer_with_sources(
                query.question,
                debug=True,
                config_overrides=query.config,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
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
