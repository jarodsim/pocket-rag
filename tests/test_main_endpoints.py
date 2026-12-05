"""Offline unit tests for app/main.py HTTP endpoints."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import io
import sys
import types

from filelock import FileLock
import pytest


@dataclass
class _StubDocument:
    page_content: str
    metadata: dict = field(default_factory=dict)


def _load_main(monkeypatch):
    """Import app.main with optional LangChain stubs if not installed; requires fastapi."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")

    optional_stubs = {
        "langchain_community": {},
        "langchain_community.vectorstores": {"FAISS": type("FAISS", (), {})},
        "langchain_core": {},
        "langchain_core.documents": {"Document": _StubDocument},
        "langchain_core.prompts": {
            "ChatPromptTemplate": type(
                "ChatPromptTemplate",
                (),
                {
                    "from_template": classmethod(lambda cls, t: cls()),
                    "__or__": lambda self, other: (self, other),
                },
            )
        },
        "langchain_core.output_parsers": {
            "StrOutputParser": type(
                "StrOutputParser",
                (),
                {"__ror__": lambda self, other: (other, self)},
            )
        },
        "langchain_text_splitters": {
            "MarkdownHeaderTextSplitter": type(
                "MarkdownHeaderTextSplitter",
                (),
                {"__init__": lambda self, *a, **kw: None},
            ),
            "RecursiveCharacterTextSplitter": type(
                "RecursiveCharacterTextSplitter",
                (),
                {"__init__": lambda self, *a, **kw: None},
            ),
        },
        "langchain_cloudflare": {
            "ChatCloudflareWorkersAI": type(
                "ChatCloudflareWorkersAI",
                (),
                {"__init__": lambda self, **kw: self.__dict__.update(kw)},
            )
        },
        "langchain_nvidia_ai_endpoints": {
            "NVIDIAEmbeddings": type(
                "NVIDIAEmbeddings",
                (),
                {"__init__": lambda self, **kw: self.__dict__.update(kw)},
            )
        },
        "dotenv": {"load_dotenv": lambda *a, **kw: False},
    }
    for name, attrs in optional_stubs.items():
        if name in sys.modules:
            continue
        try:
            importlib.import_module(name)
        except ModuleNotFoundError:
            mod = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(mod, k, v)
            monkeypatch.setitem(sys.modules, name, mod)

    import app.main as main_mod

    return main_mod


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    main_mod = _load_main(monkeypatch)
    from fastapi.testclient import TestClient

    import app.config as config_mod
    import app.ingest as ingest_mod
    import app.metrics as metrics_mod

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    lock_path = tmp_path / "ingest.lock"
    cfg_path = tmp_path / "runtime_config.json"

    monkeypatch.setattr(config_mod, "RUNTIME_CONFIG_PATH", cfg_path)
    monkeypatch.setattr(ingest_mod, "DOCS_FOLDER", docs_dir)
    monkeypatch.setattr(ingest_mod, "CURRENT", tmp_path / "faiss_index" / "CURRENT")
    monkeypatch.setattr(ingest_mod, "GENERATIONS", tmp_path / "faiss_index" / "generations")
    monkeypatch.setattr(main_mod, "LOCK_PATH", lock_path)
    monkeypatch.setattr(metrics_mod, "METRICS_ENABLED", False)

    fake_store = types.SimpleNamespace(index=types.SimpleNamespace(ntotal=7))
    monkeypatch.setattr(main_mod.retriever_manager, "snapshot", lambda: ("gen-42", fake_store))
    monkeypatch.setattr(
        main_mod.retriever_manager,
        "snapshot_with_bm25",
        lambda: ("gen-42", fake_store, None),
    )
    monkeypatch.setattr(main_mod.semantic_cache, "entry_count", lambda: 3)
    monkeypatch.setattr(main_mod.semantic_cache, "preload", lambda: 3)
    monkeypatch.setattr(main_mod.semantic_cache, "flush", lambda: False)
    monkeypatch.setattr(main_mod, "sync_runtime_components", lambda: config_mod.get_runtime_config())
    monkeypatch.setattr(
        main_mod,
        "sync_runtime_components_if_changed",
        lambda: config_mod.get_runtime_config(),
    )

    config_mod.reset_runtime_config(persist=True, config_path=cfg_path)
    with TestClient(main_mod.app) as client:
        yield client, main_mod, docs_dir, lock_path, cfg_path
    config_mod.reset_runtime_config(persist=False)


def test_health_and_static_ui_endpoints(api_client):
    client, _, docs_dir, _, _ = api_client
    (docs_dir / "a.md").write_text("# Hello", encoding="utf-8")

    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "generation": "gen-42",
        "vectors": 7,
        "cache_entries": 3,
        "docs_count": 1,
    }

    assert client.get("/").status_code == 200
    assert client.get("/dashboard").status_code == 200


def test_config_endpoints_get_update_reset_save_and_validation(api_client):
    client, _, _, _, cfg_path = api_client

    r = client.get("/config")
    assert r.status_code == 200
    body = r.json()
    assert "current" in body and "defaults" in body
    assert body["status"]["generation"] == "gen-42"

    # Valid PUT /config
    r = client.put("/config", json={"CHAT_TEMPERATURE": 0.4, "CHAT_MAX_TOKENS": 1024, "RERANK_TOP_N": 8})
    assert r.status_code == 200
    assert r.json()["current"]["CHAT_TEMPERATURE"] == 0.4
    assert r.json()["current"]["CHAT_MAX_TOKENS"] == 1024
    assert r.json()["current"]["RERANK_TOP_N"] == 8

    # Invalid update returns 400
    r = client.post("/config", json={"CHAT_TEMPERATURE": 99.0})
    assert r.status_code == 400
    r = client.post("/config", json={"CHAT_MAX_TOKENS": 0})
    assert r.status_code == 400

    # Save runtime config
    r = client.post("/config/save-env", json={"HYBRID_SEARCH_K": 15})
    assert r.status_code == 200
    assert r.json()["status"] == "saved"
    assert r.json()["current"]["HYBRID_SEARCH_K"] == 15
    assert cfg_path.is_file()

    # Reset restores defaults
    r = client.post("/config/reset")
    assert r.status_code == 200
    assert r.json()["current"] == r.json()["defaults"]


def test_query_endpoint_success_and_validation_error(api_client, monkeypatch):
    client, main_mod, _, _, _ = api_client
    seen = {}

    def fake_answer(question, debug=True, config_overrides=None):
        seen["question"] = question
        seen["debug"] = debug
        seen["overrides"] = config_overrides
        if question == "bad-config":
            raise ValueError("Invalid override")
        return {
            "answer": "42 is the answer.",
            "sources": ["guide.md"],
            "cached": False,
            "diagnostics": {"mode": "hybrid"},
        }

    monkeypatch.setattr(main_mod, "answer_with_sources", fake_answer)

    r = client.post("/query", json={"question": "What is the answer?", "config": {"RRF_K": 50}})
    assert r.status_code == 200
    assert r.json() == {
        "answer": "42 is the answer.",
        "sources": ["guide.md"],
        "cached": False,
        "diagnostics": {"mode": "hybrid"},
    }
    assert seen == {
        "question": "What is the answer?",
        "debug": True,
        "overrides": {"RRF_K": 50},
    }

    r_err = client.post("/query", json={"question": "bad-config"})
    assert r_err.status_code == 400
    assert "Invalid override" in r_err.json()["detail"]


def test_documents_crud_import_and_delete_endpoints(api_client, monkeypatch):
    client, main_mod, docs_dir, _, _ = api_client
    ingest_calls = []
    monkeypatch.setattr(main_mod, "run_ingest", lambda: ingest_calls.append(1))

    # Import a markdown file via multipart form
    r = client.post(
        "/documents/import",
        files=[("files", ("hello.md", io.BytesIO(b"# Hello\nWorld"), "text/markdown"))],
        data={"subpath": "notes", "overwrite": "true", "auto_ingest": "true"},
    )
    assert r.status_code == 200
    payload = r.json()
    assert payload["status"] == "ok"
    assert payload["imported_count"] == 1
    assert payload["imported_files"] == ["notes/hello.md"]
    assert payload["ingested"] is True
    assert len(ingest_calls) == 1

    # List documents
    r = client.get("/documents")
    assert r.status_code == 200
    assert r.json()["total_files"] == 1
    assert r.json()["documents"][0]["path"] == "notes/hello.md"

    # Read document content (found, not found, invalid path)
    r = client.get("/documents/content", params={"path": "notes/hello.md"})
    assert r.status_code == 200
    assert r.json()["content"] == "# Hello\nWorld"

    assert client.get("/documents/content", params={"path": "missing.md"}).status_code == 404
    assert client.get("/documents/content", params={"path": "../secret.md"}).status_code == 400

    # Unsupported upload format returns 400
    r_bad = client.post(
        "/documents/import",
        files=[("files", ("script.sh", io.BytesIO(b"echo hi"), "text/plain"))],
        data={"auto_ingest": "false"},
    )
    assert r_bad.status_code == 400

    # Delete document triggers re-ingest
    r_del = client.delete("/documents", params={"path": "notes/hello.md"})
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] == "notes/hello.md"
    assert r_del.json()["deleted_count"] == 1
    assert len(ingest_calls) == 2

    # Deleting missing document returns 404
    assert client.delete("/documents", params={"path": "notes/hello.md"}).status_code == 404


def test_ingest_and_cache_clear_endpoints_and_lock_conflict(api_client, monkeypatch):
    client, main_mod, _, lock_path, _ = api_client
    ingested = []
    cleared = []
    monkeypatch.setattr(main_mod, "run_ingest", lambda: ingested.append(1))
    monkeypatch.setattr(main_mod, "clear_cache", lambda: cleared.append(1))

    r = client.post("/ingest", json={"CHUNK_SIZE": 900})
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert len(ingested) == 1

    # Invalid config override on /ingest -> 400
    assert client.post("/ingest", json={"CHUNK_SIZE": 5}).status_code == 400

    # Lock held by another worker -> 409 Conflict
    from filelock import Timeout

    class _AlwaysLocked:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            raise Timeout(str(lock_path))

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(main_mod, "FileLock", _AlwaysLocked)
    assert client.post("/ingest").status_code == 409

    # Cache clear success and lock conflict -> 409
    r_clr = client.post("/cache/clear")
    assert r_clr.status_code == 200
    assert r_clr.json()["status"] == "cleared"
    assert len(cleared) == 1

    def _raise_timeout():
        raise Timeout("cache.lock")

    monkeypatch.setattr(main_mod, "clear_cache", _raise_timeout)
    assert client.post("/cache/clear").status_code == 409


def test_metrics_endpoints_return_data_and_validate_range(api_client, monkeypatch):
    client, main_mod, _, _, _ = api_client
    monkeypatch.setattr(main_mod.metrics, "summary", lambda rng: {"range": rng, "queries": 0})
    monkeypatch.setattr(main_mod.metrics, "timeseries", lambda rng: {"range": rng, "points": []})

    assert client.get("/metrics/summary", params={"range": "24h"}).json() == {
        "range": "24h",
        "queries": 0,
    }
    assert client.get("/metrics/timeseries", params={"range": "7d"}).json() == {
        "range": "7d",
        "points": [],
    }

    def _bad_range(rng):
        raise ValueError(f"Intervalo inválido: {rng}")

    monkeypatch.setattr(main_mod.metrics, "summary", _bad_range)
    monkeypatch.setattr(main_mod.metrics, "timeseries", _bad_range)
    assert client.get("/metrics/summary", params={"range": "bad"}).status_code == 400
    assert client.get("/metrics/timeseries", params={"range": "bad"}).status_code == 400


def test_audit_endpoints_are_readonly_and_record_api_operations(api_client, tmp_path, monkeypatch):
    client, main_mod, _, _, _ = api_client
    import app.audit_log as audit_mod

    audit_dir = tmp_path / "audit_logs"
    monkeypatch.setattr(audit_mod, "AUDIT_LOG_PATH", audit_dir)
    monkeypatch.setattr(audit_mod, "AUDIT_LOG_ENABLED", True)
    monkeypatch.setattr(audit_mod, "_TAIL_CACHE", None)

    assert client.put("/config", json={"CHAT_TEMPERATURE": 0.3}).status_code == 200
    assert client.get("/documents").status_code == 200
    # DELETE /audit must not exist (405 Method Not Allowed)
    assert client.delete("/audit").status_code == 405

    r_list = client.get("/audit", params={"source": "api", "order": "asc"})
    assert r_list.status_code == 200
    body = r_list.json()
    assert [e["action"] for e in body["entries"]] == ["PUT /config", "GET /documents"]

    r_verify = client.get("/audit/verify")
    assert r_verify.status_code == 200
    assert r_verify.json()["valid"] is True
    assert r_verify.json()["total_entries"] >= 2

    # Invalid filter returns 400
    assert client.get("/audit", params={"source": "bogus"}).status_code == 400
