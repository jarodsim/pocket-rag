"""Offline unit & integration tests for the append-only, hash-chained operations audit log."""

from __future__ import annotations

import ast
import asyncio
import base64
from dataclasses import dataclass, field
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import types

import pytest

from app import audit_log
from app.api_auth import APIBearerAuthMiddleware, load_api_auth_policy
from app.mcp_auth import (
    BearerAuthMiddleware,
    load_auth_policy,
    reset_auth_enforced,
    reset_current_role,
    set_auth_enforced,
    set_current_role,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def isolated_audit(tmp_path, monkeypatch):
    log_dir = tmp_path / "audit_logs"
    monkeypatch.setattr(audit_log, "AUDIT_LOG_PATH", log_dir)
    monkeypatch.setattr(audit_log, "AUDIT_LOG_ENABLED", True)
    monkeypatch.setattr(audit_log, "_TAIL_CACHE", None)
    return log_dir


# ---------------------------------------------------------------------------
# Architectural & immutability contract tests (static AST checks)
# ---------------------------------------------------------------------------


def test_audit_module_contains_no_delete_truncate_or_overwrite_calls():
    """app/audit_log.py must be strictly append-only at the source level."""
    source = (ROOT / "app" / "audit_log.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    forbidden_attrs = {"unlink", "rmtree", "truncate", "rename", "write_text", "write_bytes"}
    forbidden_os_calls = {"replace", "remove", "unlink", "rename", "truncate", "ftruncate"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            pytest.fail(f"Forbidden destructive attribute in app/audit_log.py: .{node.attr}")
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "os"
            and node.attr in forbidden_os_calls
        ):
            pytest.fail(f"Forbidden destructive os call in app/audit_log.py: os.{node.attr}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "open":
                for arg in node.args[1:2]:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        assert not any(m in arg.value for m in ("w", "+", "a")), (
                            f"open() mode {arg.value!r} disallowed; use os.open with O_APPEND"
                        )
            if isinstance(node.func, ast.Attribute) and node.func.attr == "open":
                for arg in node.args[:1]:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        assert arg.value in ("r", "rb"), (
                            f"Path.open() mode {arg.value!r} disallowed; use read-only or os.open(O_APPEND)"
                        )
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "O_TRUNC"
            ):
                pytest.fail("O_TRUNC must never appear in app/audit_log.py")

    # No delete/clear/reset/prune/truncate functions exported
    for name in dir(audit_log):
        low = name.lower()
        assert not any(
            bad in low for bad in ("delete", "clear", "prune", "truncate", "purge", "wipe")
        ), f"Unexpected destructive symbol exported by app.audit_log: {name}"


def test_mcp_server_exposes_zero_audit_tools_or_resources():
    """AI agents via MCP must not have any tool or resource touching the audit log."""
    source = (ROOT / "mcp_server.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        is_mcp_exposed = any(
            isinstance(dec, ast.Call)
            and isinstance(dec.func, ast.Attribute)
            and isinstance(dec.func.value, ast.Name)
            and dec.func.value.id == "mcp"
            and dec.func.attr in ("tool", "resource", "prompt")
            for dec in node.decorator_list
        )
        if is_mcp_exposed:
            assert "audit" not in node.name.lower(), (
                f"MCP must not expose audit tool/resource: {node.name}"
            )


def test_main_exposes_only_readonly_audit_routes():
    """app/main.py must only expose GET routes for /audit* (never DELETE/PUT/POST/PATCH)."""
    source = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    audit_routes: list[tuple[str, str]] = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and isinstance(dec.func.value, ast.Name)
                and dec.func.value.id == "app"
                and dec.func.attr in {"get", "post", "put", "delete", "patch"}
                and dec.args
                and isinstance(dec.args[0], ast.Constant)
                and isinstance(dec.args[0].value, str)
                and dec.args[0].value.startswith("/audit")
            ):
                audit_routes.append((dec.func.attr.upper(), dec.args[0].value))

    assert sorted(audit_routes) == [("GET", "/audit"), ("GET", "/audit/verify")]


def test_audit_config_keys_are_not_mutable_at_runtime():
    """AUDIT_LOG_ENABLED and AUDIT_LOG_PATH must not be in runtime CONFIG_KEYS."""
    source = (ROOT / "app" / "config.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    config_keys: tuple[str, ...] = ()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id == "CONFIG_KEYS":
                config_keys = ast.literal_eval(node.value)
                break
    assert config_keys
    assert "AUDIT_LOG_ENABLED" not in config_keys
    assert "AUDIT_LOG_PATH" not in config_keys


# ---------------------------------------------------------------------------
# Hash chain, tamper detection, sanitization, concurrency & CLI
# ---------------------------------------------------------------------------


def test_append_and_verify_valid_hash_chain(isolated_audit):
    e1 = audit_log.record_operation(
        "mcp",
        "search_chunks",
        actor={"role": "readonly", "transport": "http", "client": "10.0.0.5"},
        duration_ms=12.3456,
        details={"mode": "hybrid", "count": 4},
    )
    e2 = audit_log.record_operation(
        "api",
        "DELETE /documents",
        actor={"role": "admin", "transport": "http", "client": "127.0.0.1"},
        duration_ms=45.1,
        details={"deleted": "notes/old.md", "deleted_count": 1},
    )
    e3 = audit_log.record_operation(
        "sync",
        "trilium.sync",
        actor={"role": "system", "transport": "worker"},
        details={"added": 1, "updated": 0, "removed": 0, "ingested": True},
    )

    assert e1 is not None and e2 is not None and e3 is not None
    assert e1["seq"] == 1 and e1["prev_hash"] == audit_log.GENESIS_HASH
    assert e2["seq"] == 2 and e2["prev_hash"] == e1["entry_hash"]
    assert e3["seq"] == 3 and e3["prev_hash"] == e2["entry_hash"]
    assert e1["duration_ms"] == 12.346

    report = audit_log.verify_chain()
    assert report["valid"] is True
    assert report["exists"] is True
    assert report["total_entries"] == 3
    assert report["first_seq"] == 1
    assert report["last_seq"] == 3
    assert report["last_hash"] == e3["entry_hash"]
    assert report["error_count"] == 0
    assert report["errors"] == []


def test_verify_detects_single_byte_tampering(isolated_audit):
    for idx in range(4):
        audit_log.record_operation("mcp", f"op_{idx}", details={"idx": idx})

    log_file = isolated_audit / audit_log.LOG_FILE
    lines = log_file.read_text(encoding="utf-8").splitlines()
    # Tamper with entry #2 (change status or action)
    tampered = json.loads(lines[1])
    tampered["action"] = "innocent_op"
    lines[1] = json.dumps(tampered, sort_keys=True, separators=(",", ":"))
    log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = audit_log.verify_chain()
    assert report["valid"] is False
    assert report["error_count"] >= 1
    assert any(err["line"] == 2 and "entry_hash" in err["reason"] for err in report["errors"])


def test_verify_detects_line_deletion_from_middle_and_beginning(isolated_audit):
    for idx in range(4):
        audit_log.record_operation("mcp", f"op_{idx}")

    log_file = isolated_audit / audit_log.LOG_FILE
    original_lines = log_file.read_text(encoding="utf-8").splitlines()

    # Case 1: Delete line 2 (middle)
    log_file.write_text(
        "\n".join([original_lines[0], original_lines[2], original_lines[3]]) + "\n",
        encoding="utf-8",
    )
    report_mid = audit_log.verify_chain()
    assert report_mid["valid"] is False
    assert any("sequence gap" in e["reason"] for e in report_mid["errors"])
    assert any("prev_hash mismatch" in e["reason"] for e in report_mid["errors"])

    # Case 2: Delete line 1 (beginning)
    log_file.write_text("\n".join(original_lines[1:]) + "\n", encoding="utf-8")
    report_head = audit_log.verify_chain()
    assert report_head["valid"] is False
    assert any(e["line"] == 1 and "sequence gap" in e["reason"] for e in report_head["errors"])
    assert any(e["line"] == 1 and "prev_hash mismatch" in e["reason"] for e in report_head["errors"])


def test_verify_detects_reordered_entries(isolated_audit):
    for idx in range(3):
        audit_log.record_operation("api", f"op_{idx}")

    log_file = isolated_audit / audit_log.LOG_FILE
    lines = log_file.read_text(encoding="utf-8").splitlines()
    log_file.write_text("\n".join([lines[0], lines[2], lines[1]]) + "\n", encoding="utf-8")

    report = audit_log.verify_chain()
    assert report["valid"] is False
    assert report["error_count"] >= 2


def test_corrupted_tail_is_preserved_and_chained_never_overwritten(isolated_audit):
    audit_log.record_operation("mcp", "first_op")
    log_file = isolated_audit / audit_log.LOG_FILE
    with log_file.open("ab") as f:
        f.write(b"{truncated-partial-crash")

    # Subsequent write must NOT overwrite corrupted bytes, must insert newline and chain from it.
    audit_log._TAIL_CACHE = None
    next_entry = audit_log.record_operation("mcp", "after_crash")
    assert next_entry is not None
    assert next_entry["prev_hash"].startswith("corrupted:")

    raw_text = log_file.read_text(encoding="utf-8")
    assert "{truncated-partial-crash" in raw_text
    report = audit_log.verify_chain()
    assert report["valid"] is False
    assert any(err["line"] == 2 and "invalid JSON" in err["reason"] for err in report["errors"])


def test_symlink_target_is_rejected(tmp_path, monkeypatch):
    real_target = tmp_path / "real.jsonl"
    real_target.write_text("", encoding="utf-8")
    log_dir = tmp_path / "audit_logs"
    log_dir.mkdir()
    (log_dir / audit_log.LOG_FILE).symlink_to(real_target)

    monkeypatch.setattr(audit_log, "AUDIT_LOG_PATH", log_dir)
    monkeypatch.setattr(audit_log, "AUDIT_LOG_ENABLED", True)
    monkeypatch.setattr(audit_log, "_TAIL_CACHE", None)

    result = audit_log.record_operation("mcp", "should_fail")
    assert result is None
    assert real_target.read_text(encoding="utf-8") == ""


def test_sanitization_redacts_secrets_and_hashes_queries(isolated_audit):
    secret_question = "Qual é a senha secreta do cofre?"
    fp = audit_log.query_fingerprint(secret_question)
    assert "q_hash" in fp and len(fp["q_hash"]) == 16
    assert fp["q_len"] == len(secret_question)
    assert secret_question not in json.dumps(fp)

    entry = audit_log.record_operation(
        "mcp",
        "query_rag",
        actor={"role": "admin", "transport": "http"},
        details={
            **fp,
            "api_token": "super-secret-token-123",
            "authorization": "Bearer abcdef123456",
            "nested": {"password": "hunter2", "safe": "ok"},
            "note": "Bearer leaked-inline-token",
            "many_files": [f"doc_{i}.md" for i in range(80)],
            "long_text": "x" * 1000,
        },
    )
    assert entry is not None
    raw_log = (isolated_audit / audit_log.LOG_FILE).read_text(encoding="utf-8")
    assert "super-secret-token-123" not in raw_log
    assert "abcdef123456" not in raw_log
    assert "hunter2" not in raw_log
    assert "leaked-inline-token" not in raw_log
    assert secret_question not in raw_log
    assert entry["details"]["api_token"] == "[REDACTED]"
    assert entry["details"]["authorization"] == "[REDACTED]"
    assert entry["details"]["nested"]["password"] == "[REDACTED]"
    assert entry["details"]["nested"]["safe"] == "ok"
    assert entry["details"]["note"] == "[REDACTED]"
    assert len(entry["details"]["many_files"]) == 51  # 50 items + truncation marker
    assert len(entry["details"]["long_text"]) <= 400


def test_concurrent_multithread_and_multiprocess_writes_keep_valid_chain(isolated_audit):
    # 1) Multi-threaded burst
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []

    def thread_worker(tid: int) -> None:
        try:
            barrier.wait(timeout=5)
            for i in range(10):
                res = audit_log.record_operation(
                    "mcp", f"thread_{tid}_{i}", details={"tid": tid, "i": i}
                )
                assert res is not None
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=thread_worker, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert not errors

    # 2) Multi-process burst against the same file
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["AUDIT_LOG_PATH"] = str(isolated_audit)
    env["AUDIT_LOG_ENABLED"] = "true"
    worker_code = (
        "import sys; from app.audit_log import record_operation; "
        "wid = sys.argv[1]; "
        "[record_operation('api', f'proc_{wid}_{i}', details={'wid': wid, 'i': i}) for i in range(8)]"
    )
    procs = [
        subprocess.Popen([sys.executable, "-c", worker_code, str(p)], cwd=ROOT, env=env)
        for p in range(3)
    ]
    for p in procs:
        assert p.wait(timeout=15) == 0

    report = audit_log.verify_chain()
    assert report["valid"] is True
    assert report["total_entries"] == 4 * 10 + 3 * 8
    assert report["last_seq"] == 64


def test_query_operations_filters_pagination_and_cli(isolated_audit, capsys):
    audit_log.record_operation("mcp", "delete_document", status="denied", actor={"role": "readonly"}, details={"path": "secret.md"})
    audit_log.record_operation("mcp", "search_chunks", status="ok", actor={"role": "readonly"}, details={"count": 3})
    audit_log.record_operation("api", "POST /documents/import", status="ok", actor={"role": "admin"}, details={"imported_count": 2})
    audit_log.record_operation("sync", "trilium.sync", status="error", actor={"role": "system"}, details={"error_type": "TimeoutError"})

    all_res = audit_log.query_operations(range_name="24h")
    assert all_res["total_entries"] == 4
    assert all_res["total_matched"] == 4
    assert [e["seq"] for e in all_res["entries"]] == [4, 3, 2, 1]
    assert all_res["summary"]["by_source"] == {"api": 1, "mcp": 2, "sync": 1}
    assert all_res["summary"]["by_status"] == {"denied": 1, "error": 1, "ok": 2}

    mcp_denied = audit_log.query_operations(source="mcp", status="denied")
    assert mcp_denied["total_matched"] == 1
    assert mcp_denied["entries"][0]["action"] == "delete_document"

    search_res = audit_log.query_operations(search="secret.md")
    assert search_res["total_matched"] == 1
    assert search_res["entries"][0]["seq"] == 1

    paged = audit_log.query_operations(limit=2, offset=1, order="asc")
    assert [e["seq"] for e in paged["entries"]] == [2, 3]

    with pytest.raises(ValueError, match="source inválido"):
        audit_log.query_operations(source="invalid")
    with pytest.raises(ValueError, match="status inválido"):
        audit_log.query_operations(status="invalid")
    with pytest.raises(ValueError, match="range inválido"):
        audit_log.query_operations(range_name="99y")

    # CLI verify (exit 0) and list
    assert audit_log.main(["verify", "--path", str(isolated_audit), "--json"]) == 0
    verify_out = json.loads(capsys.readouterr().out)
    assert verify_out["valid"] is True and verify_out["total_entries"] == 4

    assert audit_log.main(["list", "--path", str(isolated_audit), "--source", "mcp", "--json"]) == 0
    list_out = json.loads(capsys.readouterr().out)
    assert list_out["total_matched"] == 2

    # Tamper and confirm CLI verify exits with 1
    log_file = isolated_audit / audit_log.LOG_FILE
    log_file.write_text(log_file.read_text(encoding="utf-8").replace("secret.md", "edited.md"), encoding="utf-8")
    assert audit_log.main(["verify", "--path", str(isolated_audit)]) == 1


# ---------------------------------------------------------------------------
# Auth middleware audit instrumentation (API & MCP)
# ---------------------------------------------------------------------------


def _run_asgi(app, scope):
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    return sent


def test_api_middleware_logs_401_and_403_denials_without_leaking_tokens(isolated_audit):
    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    policy = load_api_auth_policy(
        {"API_TOKEN": "top-secret-admin", "API_READONLY_TOKEN": "top-secret-ro"}
    )
    mw = APIBearerAuthMiddleware(inner, policy)

    # 401 unauthorized
    sent_401 = _run_asgi(
        mw,
        {
            "type": "http",
            "method": "DELETE",
            "path": "/documents",
            "client": ("10.1.2.3", 54321),
            "headers": [(b"authorization", b"Bearer wrong-tok")],
        },
    )
    assert sent_401[0]["status"] == 401

    # 403 forbidden (readonly trying to read /audit)
    sent_403 = _run_asgi(
        mw,
        {
            "type": "http",
            "method": "GET",
            "path": "/audit",
            "client": ("10.1.2.4", 54322),
            "headers": [(b"authorization", b"Bearer top-secret-ro")],
        },
    )
    assert sent_403[0]["status"] == 403

    res = audit_log.query_operations(source="api", status="denied", order="asc")
    assert res["total_matched"] == 2
    e1, e2 = res["entries"]
    assert e1["action"] == "DELETE /documents"
    assert e1["actor"]["role"] == "anonymous"
    assert e1["actor"]["client"] == "10.1.2.3"
    assert e1["details"]["http_status"] == 401

    assert e2["action"] == "GET /audit"
    assert e2["actor"]["role"] == "readonly"
    assert e2["actor"]["client"] == "10.1.2.4"
    assert e2["details"]["http_status"] == 403

    raw = (isolated_audit / audit_log.LOG_FILE).read_text(encoding="utf-8")
    assert "top-secret-admin" not in raw
    assert "top-secret-ro" not in raw
    assert "wrong-tok" not in raw
    assert audit_log.verify_chain()["valid"] is True


def test_mcp_middleware_logs_failed_bearer_auth(isolated_audit):
    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    policy = load_auth_policy("http", {"MCP_API_TOKEN": "mcp-secret"})
    mw = BearerAuthMiddleware(inner, policy, transport="streamable-http")

    sent = _run_asgi(
        mw,
        {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "client": ("192.168.1.9", 40000),
            "headers": [(b"authorization", b"Bearer bad-agent-token")],
        },
    )
    assert sent[0]["status"] == 401

    res = audit_log.query_operations(source="mcp", status="denied")
    assert res["total_matched"] == 1
    ev = res["entries"][0]
    assert ev["action"] == "auth.bearer"
    assert ev["actor"]["transport"] == "streamable-http"
    assert ev["actor"]["client"] == "192.168.1.9"
    raw = (isolated_audit / audit_log.LOG_FILE).read_text(encoding="utf-8")
    assert "mcp-secret" not in raw
    assert "bad-agent-token" not in raw


# ---------------------------------------------------------------------------
# End-to-end instrumentation: MCP tools & Trilium sync
# ---------------------------------------------------------------------------


@dataclass
class _StubDocument:
    page_content: str
    metadata: dict = field(default_factory=dict)


def _load_mcp_server_stubbed(monkeypatch):
    optional_stubs = {
        "fastmcp": {
            "FastMCP": type(
                "FastMCP",
                (),
                {
                    "__init__": lambda self, name: None,
                    "tool": lambda self, *a, **kw: (lambda fn: fn),
                    "resource": lambda self, *a, **kw: (lambda fn: fn),
                    "prompt": lambda self, fn: fn,
                    "http_app": lambda self, **kw: (lambda s, r, se: None),
                },
            )
        },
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

    import mcp_server

    return mcp_server


def test_mcp_tools_log_success_denial_and_never_leak_payloads(isolated_audit, tmp_path, monkeypatch):
    mcp_mod = _load_mcp_server_stubbed(monkeypatch)

    fake_store = types.SimpleNamespace(index=types.SimpleNamespace(ntotal=5))
    monkeypatch.setattr(mcp_mod.retriever_manager, "snapshot", lambda: ("gen-1", fake_store))
    monkeypatch.setattr(
        mcp_mod.retriever_manager,
        "snapshot_with_bm25",
        lambda: ("gen-1", fake_store, None),
    )
    monkeypatch.setattr(mcp_mod.semantic_cache, "entry_count", lambda: 2)
    monkeypatch.setattr(
        mcp_mod,
        "answer_with_sources",
        lambda q, debug=False, config_overrides=None: {
            "answer": "Secret answer",
            "sources": ["doc.md"],
            "cached": False,
            "diagnostics": None,
        },
    )

    import app.ingest as ingest_mod
    import app.config as config_mod

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    monkeypatch.setattr(ingest_mod, "DOCS_FOLDER", docs_dir)
    monkeypatch.setattr(ingest_mod, "CURRENT", tmp_path / "faiss_index" / "CURRENT")
    monkeypatch.setattr(ingest_mod, "GENERATIONS", tmp_path / "faiss_index" / "generations")
    monkeypatch.setattr(config_mod, "LOCK_PATH", tmp_path / "ingest.lock")
    monkeypatch.setattr(mcp_mod, "run_ingest", lambda: None)

    # 1) Query via MCP (must hash question, not store raw text)
    raw_question = "Qual é o plano secreto de aquisição da empresa?"
    mcp_mod.query_rag(raw_question)

    # 2) Import via MCP (must not store base64 or markdown content)
    secret_md = "# Confidencial\nConteúdo privado ultra secreto"
    b64 = base64.b64encode(secret_md.encode("utf-8")).decode("ascii")
    mcp_mod.import_documents(
        [{"filename": "plan.md", "content": b64}],
        auto_ingest=False,
    )

    # 3) Readonly role attempting delete_document -> PermissionError logged as denied
    rt = set_current_role("readonly")
    et = set_auth_enforced(True)
    try:
        with pytest.raises(PermissionError):
            mcp_mod.delete_document("plan.md")
    finally:
        reset_auth_enforced(et)
        reset_current_role(rt)

    # 4) Admin role deleting document -> logged as ok
    rt = set_current_role("admin")
    et = set_auth_enforced(True)
    try:
        mcp_mod.delete_document("plan.md")
    finally:
        reset_auth_enforced(et)
        reset_current_role(rt)

    res = audit_log.query_operations(source="mcp", order="asc")
    assert [e["action"] for e in res["entries"]] == [
        "query_rag",
        "import_documents",
        "delete_document",
        "delete_document",
    ]
    assert [e["status"] for e in res["entries"]] == ["ok", "ok", "denied", "ok"]
    assert res["entries"][2]["actor"]["role"] == "readonly"
    assert res["entries"][3]["actor"]["role"] == "admin"
    assert res["entries"][3]["details"]["deleted"] == "plan.md"

    raw_log = (isolated_audit / audit_log.LOG_FILE).read_text(encoding="utf-8")
    assert raw_question not in raw_log
    assert secret_md not in raw_log
    assert b64 not in raw_log
    assert audit_log.verify_chain()["valid"] is True


def test_trilium_sync_logs_cycles_and_errors(isolated_audit, tmp_path, monkeypatch):
    _load_mcp_server_stubbed(monkeypatch)
    from app.trilium_sync import sync_once

    class _FakeSource:
        url = "https://trilium.example.test"
        label = "ragSource"

        def __init__(self, payload):
            self._payload = payload

        def snapshot(self):
            if isinstance(self._payload, Exception):
                raise self._payload
            return self._payload

    docs = tmp_path / "docs"
    docs.mkdir()
    state = tmp_path / "trilium.json"
    ingest_lock = tmp_path / "ingest.lock"
    sync_lock = tmp_path / "sync.lock"

    # Dry run
    sync_once(
        _FakeSource({"note001": "# Nota secreta"}),
        docs=docs,
        state=state,
        ingest_lock=ingest_lock,
        sync_lock=sync_lock,
        dry_run=True,
    )
    # Real sync with addition
    sync_once(
        _FakeSource({"note001": "# Nota secreta"}),
        docs=docs,
        state=state,
        ingest_lock=ingest_lock,
        sync_lock=sync_lock,
        ingest_fn=lambda: None,
    )
    # Noop cycle
    sync_once(
        _FakeSource({"note001": "# Nota secreta"}),
        docs=docs,
        state=state,
        ingest_lock=ingest_lock,
        sync_lock=sync_lock,
        ingest_fn=lambda: None,
    )
    # Failing cycle
    with pytest.raises(RuntimeError):
        sync_once(
            _FakeSource(RuntimeError("network down")),
            docs=docs,
            state=state,
            ingest_lock=ingest_lock,
            sync_lock=sync_lock,
            ingest_fn=lambda: None,
        )

    res = audit_log.query_operations(source="sync", order="asc")
    assert [e["action"] for e in res["entries"]] == [
        "trilium.sync_dry_run",
        "trilium.sync",
        "trilium.sync",
        "trilium.sync",
    ]
    assert [e["status"] for e in res["entries"]] == ["ok", "ok", "ok", "error"]
    assert res["entries"][1]["details"]["added"] == 1
    assert res["entries"][1]["details"]["added_ids"] == ["note001"]
    assert res["entries"][2]["details"]["noop"] is True
    assert res["entries"][3]["details"]["error_type"] == "RuntimeError"

    raw_log = (isolated_audit / audit_log.LOG_FILE).read_text(encoding="utf-8")
    assert "Nota secreta" not in raw_log
    assert audit_log.verify_chain()["valid"] is True


def test_query_operations_default_limit_is_10(isolated_audit):
    for i in range(15):
        audit_log.record_operation("mcp", f"op_{i}")

    res = audit_log.query_operations()
    assert res["limit"] == 10
    assert res["total_matched"] == 15
    assert len(res["entries"]) == 10
    assert [e["seq"] for e in res["entries"]] == list(range(15, 5, -1))


def test_dashboard_html_includes_readonly_audit_section_without_delete_controls():
    html = (ROOT / "app" / "static" / "metrics.html").read_text(encoding="utf-8")
    assert 'id="audit-section"' in html
    assert 'id="audit-limit"' in html
    assert '<option value="10" selected>' in html
    assert 'class="audit-scroll"' in html
    assert "/audit?" in html
    assert "/audit/verify" in html
    assert "audit-verify-btn" in html
    assert "DELETE" not in html


def test_chat_html_copy_has_non_secure_http_fallback():
    html = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert "async function copyTextToClipboard(text)" in html
    assert 'document.execCommand("copy")' in html
    assert "await copyTextToClipboard(rawAnswer)" in html
    assert "await copyTextToClipboard(codeText)" in html
    assert 'await copyTextToClipboard(lines.join("\\n"))' in html
