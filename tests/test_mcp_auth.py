"""Offline tests for MCP Bearer authentication, role authorization, and tool metadata."""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path

import pytest

from app.mcp_auth import (
    BearerAuthMiddleware,
    get_current_role,
    load_auth_policy,
    require_admin,
)

ROOT = Path(__file__).resolve().parents[1]


def test_stdio_does_not_require_tokens():
    policy = load_auth_policy("stdio", {})
    assert policy.enforced is False
    assert policy.admin_token is None
    assert policy.readonly_token is None


@pytest.mark.parametrize("transport", ["http", "streamable-http", "sse"])
def test_http_transports_fail_closed_without_tokens(transport):
    with pytest.raises(ValueError, match="MCP_API_TOKEN"):
        load_auth_policy(transport, {})


def test_http_explicit_unauthenticated_opt_in():
    policy = load_auth_policy("http", {"MCP_ALLOW_UNAUTHENTICATED": "true"})
    assert policy.enforced is False


def test_rejects_invalid_transport():
    with pytest.raises(ValueError, match="Unsupported MCP_TRANSPORT"):
        load_auth_policy("grpc", {"MCP_API_TOKEN": "secret"})


def test_rejects_identical_admin_and_readonly_tokens():
    with pytest.raises(ValueError, match="must be different"):
        load_auth_policy(
            "http",
            {"MCP_API_TOKEN": "same-token", "MCP_READONLY_TOKEN": "same-token"},
        )


@pytest.mark.parametrize("bad_token", [" leading", "trailing ", "line\nbreak", "cr\r"])
def test_rejects_malformed_tokens(bad_token):
    with pytest.raises(ValueError, match="whitespace or line breaks"):
        load_auth_policy("http", {"MCP_API_TOKEN": bad_token})


def test_two_tier_token_authentication():
    policy = load_auth_policy(
        "http",
        {"MCP_API_TOKEN": "admin-secret", "MCP_READONLY_TOKEN": "reader-secret"},
    )
    assert policy.enforced is True
    assert policy.authenticate("Bearer admin-secret") == "admin"
    assert policy.authenticate("bearer reader-secret") == "readonly"
    assert policy.authenticate("Bearer wrong-secret") is None
    assert policy.authenticate("Basic admin-secret") is None
    assert policy.authenticate("Bearer ") is None
    assert policy.authenticate("Bearer a b") is None
    assert policy.authenticate(None) is None


def test_readonly_only_deployment_is_valid():
    policy = load_auth_policy("http", {"MCP_READONLY_TOKEN": "reader-only"})
    assert policy.enforced is True
    assert policy.authenticate("Bearer reader-only") == "readonly"
    assert policy.authenticate("Bearer anything-else") is None


def _run_asgi(app, scope):
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    return sent


def test_middleware_rejects_missing_or_invalid_bearer_with_401():
    called = False

    async def inner(scope, receive, send):
        nonlocal called
        called = True

    policy = load_auth_policy("http", {"MCP_API_TOKEN": "admin-secret"})
    mw = BearerAuthMiddleware(inner, policy)

    for headers in ([], [(b"authorization", b"Bearer nope")]):
        sent = _run_asgi(mw, {"type": "http", "headers": headers})
        assert not called
        assert sent[0]["status"] == 401
        hdrs = dict(sent[0]["headers"])
        assert hdrs[b"www-authenticate"] == b'Bearer realm="pocket-rag"'
        assert hdrs[b"cache-control"] == b"no-store"
        payload = json.loads(sent[1]["body"])
        assert payload["error"] == "unauthorized"


def test_middleware_passes_lifespan_without_auth():
    events = []

    async def inner(scope, receive, send):
        events.append(scope["type"])

    policy = load_auth_policy("http", {"MCP_API_TOKEN": "admin-secret"})
    mw = BearerAuthMiddleware(inner, policy)
    _run_asgi(mw, {"type": "lifespan"})
    assert events == ["lifespan"]


def test_middleware_enforces_admin_vs_readonly_role_and_resets_context():
    observed = {}

    async def inner(scope, receive, send):
        observed["role"] = get_current_role()
        try:
            require_admin("delete_document")
            observed["write_allowed"] = True
        except PermissionError as exc:
            observed["write_allowed"] = False
            observed["error"] = str(exc)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    policy = load_auth_policy(
        "http",
        {"MCP_API_TOKEN": "admin-secret", "MCP_READONLY_TOKEN": "reader-secret"},
    )
    mw = BearerAuthMiddleware(inner, policy)

    sent = _run_asgi(
        mw,
        {"type": "http", "headers": [(b"authorization", b"Bearer reader-secret")]},
    )
    assert sent[0]["status"] == 200
    assert observed["role"] == "readonly"
    assert observed["write_allowed"] is False
    assert "delete_document" in observed["error"]
    assert get_current_role() is None

    observed.clear()
    sent = _run_asgi(
        mw,
        {"type": "http", "headers": [(b"authorization", b"Bearer admin-secret")]},
    )
    assert sent[0]["status"] == 200
    assert observed["role"] == "admin"
    assert observed["write_allowed"] is True
    assert get_current_role() is None


def test_mcp_server_tools_have_annotations_admin_guards_and_no_tool_self_calls():
    """Verify mcp_server.py structure statically without requiring runtime deps."""
    source = (ROOT / "mcp_server.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and isinstance(node.value, ast.Dict):
                constants[target.id] = ast.literal_eval(node.value)

    tools: dict[str, tuple[ast.FunctionDef, dict]] = {}
    resources: dict[str, ast.FunctionDef] = {}

    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for dec in node.decorator_list:
            if (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and isinstance(dec.func.value, ast.Name)
                and dec.func.value.id == "mcp"
            ):
                if dec.func.attr == "tool":
                    ann_kw = next(
                        (kw for kw in dec.keywords if kw.arg == "annotations"), None
                    )
                    assert ann_kw is not None, f"@mcp.tool {node.name} missing annotations"
                    if isinstance(ann_kw.value, ast.Name):
                        ann = constants[ann_kw.value.id]
                    else:
                        ann = ast.literal_eval(ann_kw.value)
                    assert "readOnlyHint" in ann and "destructiveHint" in ann
                    tools[node.name] = (node, ann)
                elif dec.func.attr == "resource":
                    resources[node.name] = node

    assert len(tools) == 16
    assert len(resources) == 3

    # Every write tool must call require_admin("<tool_name>"), and no read-only tool should.
    for name, (fn_node, ann) in tools.items():
        admin_calls = [
            call
            for call in ast.walk(fn_node)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "require_admin"
        ]
        if ann["readOnlyHint"]:
            assert not admin_calls, f"Read-only tool {name} must not call require_admin"
        else:
            assert admin_calls, f"Write tool {name} must call require_admin"

    # Neither tools nor resources may invoke another @mcp.tool directly.
    tool_names = set(tools)
    for fn_name, fn_node in [
        *[(n, f) for n, (f, _) in tools.items()],
        *resources.items(),
    ]:
        for call in ast.walk(fn_node):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
                assert call.func.id not in tool_names, (
                    f"{fn_name} directly invokes @mcp.tool {call.func.id}"
                )
